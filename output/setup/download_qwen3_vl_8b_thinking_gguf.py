"""Download the pinned BF16 weights by resumable HTTP byte ranges and check SHA-256."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
from pathlib import Path
import json
import os
import random
import threading
import time

import requests

MODEL = "Qwen/Qwen3-VL-8B-Thinking-GGUF"
REVISION = "bca5838231f8cc1303cf8810afffcfbdc41bc75a"
ROOT = Path(__file__).resolve().parent / "models" / "Qwen3-VL-8B-Thinking-GGUF"
RANGE_SIZE = 8 * 1024 * 1024
WORKERS = 36
LOCAL = threading.local()
LOCK = threading.Lock()
CDN = {}


def session():
    if not hasattr(LOCAL, "session"):
        s = requests.Session()
        s.trust_env = False
        LOCAL.session = s
    return LOCAL.session


def origin(name):
    return f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"


def fetch(job):
    name, size, fd, progress, start, end = job
    base = origin(name)
    mirror = f"https://modelscope.cn/api/v1/models/{MODEL}/repo?Revision=master&FilePath={name}"
    offset = start
    failed_without_progress = 0
    attempt = 0
    while offset < end:
        before = offset
        try:
            url = (base, mirror, CDN[name])[(start // RANGE_SIZE + attempt) % 3]
            requested = f"bytes={offset}-{end - 1}"
            with session().get(url, headers={"Range": requested, "Accept-Encoding": "identity"}, timeout=(10, 24), stream=True) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end - 1}/{size}":
                    raise RuntimeError(f"unexpected range response {response.status_code}")
                for block in response.iter_content(131072):
                    if offset + len(block) > end or os.pwrite(fd, block, offset) != len(block):
                        raise RuntimeError("invalid response size or short local write")
                    offset += len(block)
            if offset != end:
                raise RuntimeError(f"short byte range at offset {offset}")
        except (requests.RequestException, RuntimeError) as exc:
            attempt += 1
            if offset == before:
                failed_without_progress += 1
            else:
                failed_without_progress = 0
            if failed_without_progress >= 9:
                raise RuntimeError(f"{name} range {start}-{end} stalled at {offset}: {exc}") from exc
            time.sleep(min(4, 0.35 * 2**failed_without_progress))
    with LOCK:
        progress.write(str(start) + "\n")
        progress.flush()
    return end - start


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    files, jobs = [], []
    try:
        for name in ("Qwen3VL-8B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Thinking-Q8_0.gguf"):
            response = session().head(origin(name), timeout=20, allow_redirects=False)
            response.raise_for_status()
            digest = response.headers["x-linked-etag"].strip('"')
            size = int(response.headers["x-linked-size"])
            CDN[name] = response.headers.get("Location", origin(name))
            path = ROOT / name
            partial = ROOT / (name + ".ranges")
            resume = ROOT / (name + ".ranges-complete")
            if path.is_file():
                continue
            have = {int(line) for line in resume.read_text().splitlines()} if resume.is_file() and partial.is_file() else set()
            fd = os.open(partial, os.O_CREAT | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
            progress = resume.open("a")
            files.append((fd, progress, path, partial, digest))
            # Hugging Face's standard resumer stores a contiguous prefix of this same revision.
            prefix_candidates = list((ROOT / ".cache/huggingface/download").glob(f"*.{digest}*.incomplete"))
            if prefix_candidates:
                prefix = max(prefix_candidates, key=lambda item: item.stat().st_size)
                end = min(size, prefix.stat().st_size) // RANGE_SIZE * RANGE_SIZE
                with prefix.open("rb") as cached:
                    for offset in range(0, end, RANGE_SIZE):
                        if offset in have:
                            continue
                        cached.seek(offset)
                        data = cached.read(RANGE_SIZE)
                        if len(data) != RANGE_SIZE or os.pwrite(fd, data, offset) != RANGE_SIZE:
                            raise RuntimeError("short write while resuming the Hugging Face prefix")
                        have.add(offset)
                        progress.write(str(offset) + "\n")
                progress.flush()
            print(name, size, len(have), "cached ranges", flush=True)
            jobs.extend((name, size, fd, progress, offset, min(offset + RANGE_SIZE, size)) for offset in range(0, size, RANGE_SIZE) if offset not in have)

        random.Random(42).shuffle(jobs)
        start_time = time.monotonic()
        complete = 0
        byte_count = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            pending = [pool.submit(fetch, job) for job in jobs]
            for future in as_completed(pending):
                byte_count += future.result()
                complete += 1
                if complete % 32 == 0 or complete == len(jobs):
                    elapsed = time.monotonic() - start_time
                    print(f"{complete}/{len(jobs)} ranges, {byte_count / 2**20:.0f} MiB transferred, {byte_count / 2**20 / elapsed:.1f} MiB/s", flush=True)

        for fd, progress, path, partial, digest in files:
            os.fsync(fd)
            with partial.open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise RuntimeError(f"SHA-256 mismatch for {path.name}: {actual}")
            os.replace(partial, path)
            print(path.name, actual, "verified", flush=True)
    finally:
        for fd, progress, *_ in files:
            progress.close()
            os.close(fd)


if __name__ == "__main__":
    main()
