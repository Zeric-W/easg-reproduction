"""Check a real demonstration using the training resolver and the Qwen image processor."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from transformers import AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "suite/scripts"))
from finetune import JsonlSftDataset
from wrist_view import isaac_projection
from view_settings import MODE, VIEWS


def check(root, run):
    data = root / "libero-finetune-easg/data/training_data/libero_spatial"
    with (data / "samples.jsonl").open() as f:
        row = json.loads(next(f))
    dataset = SimpleNamespace(image_root=data, wrist_view=MODE)
    messages = JsonlSftDataset.resolve_example_messages(dataset, row)
    user = messages[0]["content"]
    views = [entry["image"] for entry in user if entry["type"] == "image"]
    images = [np.asarray(Image.open(im) if isinstance(im, str) else im) for im in views]
    assert len(images) == len(VIEWS) and all(im.shape == (128, 128, 3) for im in images)
    assert np.array_equal(images[0], Image.open(data / row["images"][0]))
    raw = np.asarray(Image.open(data / row["images"][1]))
    if len(VIEWS) == 3:
        assert np.array_equal(images[2], raw)
    modified = int(np.any(images[1] != raw, axis=2).sum())
    assert 0 < modified < 16384
    assert messages[1]["content"][0]["text"] == row["answer"] and ("Image 3" in user[-1]["text"]) == (len(VIEWS) == 3)
    proc = AutoProcessor.from_pretrained(root / "output/setup/Qwen3.5-0.8B", local_files_only=True)
    features = proc.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
                                        enable_thinking=False)
    assert len(features["image_grid_thw"]) == len(VIEWS)
    old = root / "output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220/tcp/easg_native/close_drawer/step_001"
    info = json.loads((old / "observation.json").read_text())
    uv = isaac_projection(info, (128,128))
    rendered = ((np.asarray(info["tcp_projected_pixels"][0]) + 0.5)
                * ([128,128] / np.asarray(info["wrist_resolution"])) - 0.5)
    error = float(np.linalg.norm(uv[0] - rendered))
    assert error < 0.01
    out = run / "verification"
    audit = dict(source_id=row["id"], slot_order=VIEWS, dimensions_wh=[128,128],
                 image_grid_thw=features["image_grid_thw"].tolist(), wrist_pixels_changed=modified,
                 raw_rgb_sha256=[hashlib.sha256(im.tobytes()).hexdigest() for im in images],
                 answer_unchanged=True, isaac_compass_pixels=uv.tolist(), isaac_origin_reprojection_error_px=error)
    (out / "training-input.json").write_text(json.dumps(audit, indent=2) + "\n")
    for i, im in enumerate(images):
        Image.fromarray(im).save(out / f"train-image-{i+1}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    check(args.root, args.run)
