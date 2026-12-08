"""Rebuild the playable ordinary-banana video from the intact H.264 slices."""
import collections
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import imageio_ffmpeg

r = Path(sys.argv[1])
d = r / "easg_native/pick_place_banana"
original = d / "execution.mp4"
reference = r / "easg_native/occluded_banana_place/execution.mp4"
meta = r / "verification"
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
bad = original.read_bytes()
ref = reference.read_bytes()
assert bad[44:48] == b"mdat" and int.from_bytes(bad[40:44], "big") == 0
# All scenes share the same 1280x960 external camera and libx264 recorder.
p = ref.rindex(b"avcC") + 4
length_size = 1 + (ref[p+4] & 3)
sps_count = ref[p+5] & 31
p += 6
params = []
for count in [sps_count, None]:
    if count is None:
        count = ref[p]
        p += 1
    for _ in range(count):
        size = int.from_bytes(ref[p:p+2], "big")
        p += 2
        params.append(ref[p:p+size])
        p += size
assert [unit[0]&31 for unit in params] == [7,8]
pos = 48
units = collections.Counter()
with tempfile.TemporaryDirectory(dir=meta) as tmp:
    path = Path(tmp) / "intact.h264"
    with path.open("wb") as out:
        for nal in params:
            out.write(b"\x00\x00\x00\x01"+nal)
        while pos+length_size <= len(bad):
            n = int.from_bytes(bad[pos:pos+length_size], "big")
            if n < 1 or pos+length_size+n > len(bad):
                break
            pos += length_size
            nal = bad[pos:pos+n]
            units[nal[0]&31] += 1
            out.write(b"\x00\x00\x00\x01"+nal)
            pos += n
    video = Path(tmp) / "repaired.mp4"
    proc = subprocess.run([ffmpeg,"-nostdin","-hide_banner","-loglevel","error","-xerror",
            "-r","15","-f","h264","-i",str(path),"-map","0:v:0","-c:v","libx264","-threads","3",
            "-preset","veryfast","-crf","16","-movflags","+faststart","-progress","pipe:1",str(video)],check=True,capture_output=True)
    frames = int([line for line in proc.stdout.decode().splitlines() if line.startswith("frame=")][-1].split("=")[1])
    assert frames > 50
    subprocess.run([ffmpeg,"-nostdin","-xerror","-v","error","-i",str(video),"-f","null","-"],check=True)
    retained = meta / "native_plain_banana_original_unfinalized.mp4"
    assert not retained.exists()
    original.rename(retained)
    video.rename(original)
summary=dict(case="easg_native/pick_place_banana",problem="MP4 recording stopped without a moov atom at the wall deadline",
             original=str(retained.relative_to(r)),original_sha256=hashlib.sha256(bad).hexdigest(),
             camera_parameters_from=str(reference.relative_to(r)),recovered_video=str(original.relative_to(r)),
             recovered_intact_frames=frames,fps=15,trailing_incomplete_bytes=len(bad)-pos,
             full_nal_units=units,method="decoded all complete original H.264 NAL units and re-encoded at 15 fps; last partial NAL discarded")
(meta/"video_recovery.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)
