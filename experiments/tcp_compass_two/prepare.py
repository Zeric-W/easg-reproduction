"""Freeze the matched-batch two-view protocol in a fresh experiment folder."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
SHARED=HERE.parent/"tcp_compass_three"

def prepare(run):
    spec=importlib.util.spec_from_file_location("compass_three_prepare",SHARED/"prepare.py")
    common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
    common.freeze(run)
    p=run/"protocol"
    for name in ("paired_compass.py","audit_drawer.py","policy_pair_audit.py"):
        shutil.copy2(HERE/name,p)
    cfg=dict(target_step=34090,ranks=8,epochs=70,global_batch=128,engines=4,
             expected_dataset_rows=62250,wrist_view="tcp-compass-two",libero_video_seed=7,libero_video_state=0)
    (p/"eval_contract.json").write_text(json.dumps(cfg,indent=2)+"\n")
    cluster=p/"cluster"; cluster.mkdir(exist_ok=True)
    for name in ("node.sh","run_training.py","collect.py","status_remote.py"):
        shutil.copy2(HERE/name,cluster/name)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("run",type=Path)
    prepare(parser.parse_args().run.resolve())
