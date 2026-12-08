"""Check paired demonstrations, raw actions, robot state and decoded RGB inputs."""
import itertools
import shutil
from collections import Counter
import hashlib
from pathlib import Path
from PIL import Image
from common import *
roots=[project(b)/'data/training_data/libero_spatial' for b in ('frame','tcp')]
keys='source_hdf5 task_slug instruction demo observation_frame_index supervised_action_index alignment terminal_observation task_state current_gripper_openness current_ee_position_m current_ee_axis_angle_rad raw_libero_action source_image_convention exported_vertical_flip'.split()
stats=Counter()
digest=hashlib.sha256()
tasks=set();demos=set()
with (roots[0]/'samples.jsonl').open() as af,(roots[1]/'samples.jsonl').open() as bf:
    for left,right in itertools.zip_longest(af,bf):
        assert left and right
        a=json.loads(left); b=json.loads(right)
        assert a['id']==b['id']
        tasks.add(a['metadata']['task_slug']);demos.add((a['metadata']['task_slug'],a['metadata']['demo']))
        for key in keys:
            assert a['metadata'][key]==b['metadata'][key], (a['id'],key)
        digest.update((a['id']+'\n').encode())
        assert len(a['images'])==len(b['images'])==2
        for fa,fb in zip(a['images'],b['images']):
            pa=roots[0]/fa;pb=roots[1]/fb
            ba=pa.read_bytes();bb=pb.read_bytes()
            if ba==bb:stats['byte_equal_pngs']+=1
            else:
                with Image.open(pa) as ia, Image.open(pb) as ib:
                    assert ia.size==ib.size and ia.convert('RGB').tobytes()==ib.convert('RGB').tobytes(),a['id']
            digest.update(hashlib.sha256(ba).digest())
            stats['matching_rgb_images']+=1
        stats['paired_rows']+=1
assert (len(tasks),len(demos),stats['paired_rows'])==(10,500,62250)
out=RUN/'training'
for branch,root in zip(('frame','tcp'),roots):
    shutil.copy2(root/'dataset.json',out/f'{branch}_dataset.json')
    cfg=out/branch;cfg.mkdir(exist_ok=True)
    for name in ['prompt.txt','recipes/libero_spatial.sh','scripts/convert_libero_hdf5.py','scripts/train.sh','scripts/finetune.py','requirements-model.txt']:
        src=project(branch)/name;dest=cfg/name;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(src,dest)
    if branch=='tcp':
        for name in ('tcp_action.py','action_grammar.py','wrist_view.py'):
            shutil.copy2(project(branch)/'scripts'/name,cfg/'scripts'/name)
save(out/'data_audit.json',dict(**stats,tasks=len(tasks),demonstrations=len(demos),metadata_fields=keys,ordered_id_and_image_digest=digest.hexdigest(),manifests={b:sha(root/'samples.jsonl') for b,root in zip(('frame','tcp'),roots)}))
print(dict(stats),flush=True)
