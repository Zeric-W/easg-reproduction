"""Check first sensor frames and decode every scored EASG video end to end."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

run = Path(sys.argv[1])
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

def verify(timing):
    case = timing.parent
    frame = case / "step_001"
    stats = {}
    for name in ("external", "wrist", "wrist_tcp"):
        with Image.open(frame / (name + ".png")) as image:
            rgb = np.asarray(image.convert("RGB"))
            stats[name] = dict(height=rgb.shape[0], width=rgb.shape[1], std=float(rgb.std()))
            assert min(rgb.shape[:2]) >= 128 and rgb.std() > 1, frame / name
    depth = np.load(frame / "depth_m.npy")
    valid = int(np.count_nonzero(np.isfinite(depth) & (depth > 0)))
    assert valid > 0
    video = case / "execution.mp4"
    out = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                          "-threads", "1", "-i", str(video), "-f", "null", "-"],
                         check=True, capture_output=True, timeout=240)
    return dict(case=str(case.relative_to(run)), first_images=stats, depth_valid_pixels=valid,
                decoded_video=str(video.relative_to(run)), bytes=video.stat().st_size)

timings = sorted(run.glob("easg*/*/trial_timing.json"))
assert len(timings) == 16, len(timings)
with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(verify,timings))
(run / "verification/artifacts.json").write_text(json.dumps(results,indent=2) + "\n")
print("Verified", len(results), "video streams and their initial RGB-D observations.")
