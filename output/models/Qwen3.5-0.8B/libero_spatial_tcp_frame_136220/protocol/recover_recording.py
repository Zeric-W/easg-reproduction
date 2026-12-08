"""Recover complete H.264 frames from the truncated TCP pick-and-place recording."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from common import RUN, save, sha

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
root = RUN / 'tcp/easg_native'
trial = root / 'pick_place_banana'
original = trial / 'execution_original_truncated.mp4'
video = trial / 'execution.mp4'
audit = RUN / 'tcp/verification/video_recovery.json'

def parameters(path):
    data = path.read_bytes()
    pos = data.rindex(b'avcC')
    size = int.from_bytes(data[pos-4:pos], 'big')
    record = data[pos+4:pos+size-4]
    assert record[0] == 1 and record[4] & 3 == 3 and record[5] & 31 == 1
    sps_size = int.from_bytes(record[6:8], 'big')
    sps = record[8:8+sps_size]
    pos = 8+sps_size
    assert record[pos] == 1
    pps_size = int.from_bytes(record[pos+1:pos+3], 'big')
    pps = record[pos+3:pos+3+pps_size]
    assert sps[0] & 31 == 7 and pps[0] & 31 == 8
    return sps, pps

def ffmpeg(*args):
    return subprocess.check_output([FFMPEG, '-nostdin', '-v', 'error', '-xerror', '-threads', '2', *map(str,args)])

def pixel_signature(source):
    raw = ffmpeg('-i',source,'-map','0:v:0','-fps_mode','passthrough','-threads','1','-f','framehash','-')
    rows = [line.split(b',')[-1].strip() for line in raw.splitlines() if not line.startswith(b'#')]
    return len(rows), hashlib.sha256(b'\n'.join(rows)).hexdigest()

def recover():
    if audit.is_file():
        assert sha(video) == json.loads(audit.read_text())['recovered_sha256']
        return
    if not original.exists():
        shutil.copy2(video, original)
    data = original.read_bytes()
    assert data[40:48] == b'\x00\x00\x00\x00mdat'
    references = ['occluded_banana_place', 'close_drawer']
    sps,pps = parameters(root / references[0] / 'execution.mp4')
    assert (sps,pps) == parameters(root / references[1] / 'execution.mp4')
    with TemporaryDirectory(dir=trial) as temp:
        raw = Path(temp)/'frames.h264'
        dest = Path(temp)/'recovered.mp4'
        start = b'\x00\x00\x00\x01'
        index = 48
        with raw.open('wb') as out:
            out.write(start+sps+start+pps)
            while index+4<len(data):
                size = int.from_bytes(data[index:index+4], 'big')
                if size==0 or index+4+size>len(data):
                    break
                out.write(start+data[index+4:index+4+size])
                index += 4+size
        before = pixel_signature(raw)
        assert before[0] > 0 and index < len(data)
        method = 'lossless pixel-preserving H.264 encoding at the source frame rate'
        ffmpeg('-r','15','-i',raw,'-map','0:v:0','-c:v','libx264','-threads','4','-preset','ultrafast','-qp','0','-movflags','+faststart',dest)
        assert pixel_signature(dest) == before
        os.replace(dest, video)
    observations = json.loads((trial/'telemetry.json').read_text())
    save(audit,dict(case=str(trial.relative_to(RUN)),original=original.name,original_sha256=sha(original),
        issue='missing moov; mdat ends during an incomplete NAL unit',original_bytes=len(data),
        incomplete_tail_bytes=len(data)-index,parameter_sets_from=references,method=method,
        decoded_frames=before[0],ordered_pixel_hash_sha256=before[1],fps=15,
        recovered_duration_s=before[0]/15,telemetry_samples=len(observations),
        total_active_sim_s=json.loads((trial/'trial_timing.json').read_text())['elapsed_sim_s'],
        recovered_sha256=sha(video),physics_and_actions_reused=True))
    print(audit.read_text())

if __name__ == '__main__':
    recover()
