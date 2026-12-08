"""Pack rollout artifacts and verify every packed file byte-for-byte against the manifest."""
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
from tempfile import NamedTemporaryFile
from build_tables import HERE, RUNS

BASE=HERE.parent
ARCHIVE=BASE/"easg_qwen35_08b_before_libero_spatial_20261204.tar.zst"


def digest(file):
    h=hashlib.sha256()
    for chunk in iter(lambda:file.read(1024*1024),b""):
        h.update(chunk)
    return h.hexdigest()


def main():
    dirs=[HERE.name,*RUNS.values()]
    manifest=HERE/"files.sha256"
    recorded={}
    for name in dirs:
        for p in sorted((BASE/name).rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p==manifest:
                continue
            with p.open("rb") as f:
                recorded[str(p.relative_to(BASE))]=digest(f)
    manifest.write_text("".join(f"{h}  {name}\n" for name,h in recorded.items()))
    with manifest.open("rb") as f:
        recorded[str(manifest.relative_to(BASE))]=digest(f)
    with NamedTemporaryFile(dir=BASE,delete=False,prefix=".easg-before-libero-",suffix=".tar.zst") as tmp:
        temporary=Path(tmp.name)
    try:
        subprocess.run(["tar","--exclude=__pycache__","-I","zstd -T2 -3","-cf",str(temporary),*dirs],cwd=BASE,check=True)
        seen=set()
        dec=subprocess.Popen(["zstd","-dc",temporary],stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=dec.stdout,mode="r|") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    data=tar.extractfile(member)
                    with data:
                        if digest(data)!=recorded[member.name]:
                            raise ValueError(f"Packed file mismatch: {member.name}")
                    seen.add(member.name)
            # Consume the rest of tar's end padding before closing the decoder pipe.
            for _ in iter(lambda:dec.stdout.read(65536),b""):
                pass
        finally:
            dec.stdout.close()
            rc=dec.wait()
        if rc or seen!=set(recorded):
            raise RuntimeError(f"Archive verification failed, status {rc}, {len(seen)}/{len(recorded)} files")
        with temporary.open("rb") as f:
            archive_sha=digest(f)
        os.chmod(temporary,0o664)
        os.replace(temporary,ARCHIVE)
        ARCHIVE.with_suffix(ARCHIVE.suffix+".sha256").write_text(f"{archive_sha}  {ARCHIVE.name}\n")
        print(f"{len(seen)} files verified, {ARCHIVE.stat().st_size} bytes, SHA256 {archive_sha}",flush=True)
    finally:
        temporary.unlink(missing_ok=True)


if __name__=="__main__":
    main()
