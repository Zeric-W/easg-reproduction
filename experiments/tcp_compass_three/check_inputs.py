"""Exercise each closed-loop input adapter on real observations without scoring a policy."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "suite"))
from wrist_view import draw_axes, isaac_projection
from view_settings import MODE, VIEWS


class Probe:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(exist_ok=True, parents=True)

    def predict(self, prompt, images):
        assert len(images) == len(VIEWS) and all(im.shape == (128, 128, 3) for im in images)
        assert ("Image 3" in prompt) == (len(VIEWS) == 3) and "2.5 cm" in prompt
        diffs = None
        if len(VIEWS) == 3:
            diffs = int(np.any(images[1] != images[2], axis=2).sum())
            assert 0 < diffs < 16384
        for name, im in zip(VIEWS, images):
            Image.fromarray(im).save(self.folder / (name + ".png"))
        (self.folder / "prompt.txt").write_text(prompt)
        (self.folder / "check.json").write_text(json.dumps(dict(order=VIEWS, changed_pixels=diffs)))
        return dict(prediction="0|+0.00,+0.00,+0.00,+0.00|+0.00,+0.00,+0.00,+0.00|+1.00",
                    finish_reason="stop", latency_s=0, prompt_tokens=0, output_tokens=0)


def isaac(root, out):
    sys.path.insert(0, str(root / "script"))
    import native
    import os
    os.environ["EASG_WRIST_VIEW"] = MODE
    data = root / "output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220/tcp/easg_native/close_drawer"
    probe = Probe(out)
    native.Policy = lambda *_: probe
    scene = SimpleNamespace(config=SimpleNamespace(gripper_max_width_m=0.08),
                            instruction_for_step=lambda ins, step: ins)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        case = work / "step_001"
        case.mkdir()
        for name in ("external.png", "wrist.png", "observation.json"):
            shutil.copy2(data / case.name / name, case / name)
        (work / "run_config.json").write_text("{}")
        args = SimpleNamespace(local_socket="/tmp/unused", output=work, instruction="Push the drawer closed.", model="probe")
        client = SimpleNamespace(usage=[])
        native.install(scene, client, args)
        client.chat("", [], case / "context.json", 1)
        info = json.loads((case / "observation.json").read_text())
        uv = isaac_projection(info, (128, 128))
        for name, slot in (("external", "external"), ("wrist", "raw_wrist")):
            with Image.open(case / (name + ".png")) as img:
                rgb = img.convert("RGB").resize((128,128), Image.Resampling.BILINEAR)
            if slot in VIEWS:
                assert np.array_equal(rgb, Image.open(out / (slot + ".png")))
        assert np.array_equal(draw_axes(rgb, uv), Image.open(out / "wrist_tcp_axes.png"))
        context = json.loads((case / "context.json").read_text())
        context["source_observation"] = str(data / case.name / "observation.json")
        context["current"]["images"] = [s + ".png" for s in VIEWS]
        context["native_prompt"] = "prompt.txt"
        (out / "context.json").write_text(json.dumps(context, indent=2) + "\n")
    print("Verified Isaac policy boundary against archived close_drawer / step_001", flush=True)


def libero(root, out, gpu):
    import evaluate as ev
    import torch
    probe = Probe(out)
    project = ev.live_projection
    with (root / "libero-finetune-easg/data/training_data/libero_spatial/samples.jsonl").open() as f:
        demo = json.loads(next(f))
    def record_projection(*args):
        coords = np.asarray(project(*args))
        saved = np.asarray(demo["metadata"]["wrist_tcp_pixels"])
        delta = float(np.linalg.norm(coords - saved, axis=1).max())
        (out / "projection.json").write_text(json.dumps(dict(live=coords.tolist(), demonstration=saved.tolist(),
            demonstration_id=demo["id"], max_error_px=delta), indent=2) + "\n")
        if delta > 0.1:
            raise ValueError(f"Demo and live rigid camera projections differ by {delta:.3f} pixels")
        return coords
    ev.live_projection = record_projection
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        args = SimpleNamespace(libero_root=root / "output/setup/LIBERO-pinned", seed=7, start_state_index=0,
                               warmup_steps=5, save_video=False, save_input_images=True, max_steps=1,
                               wrist_view=MODE, parse_error_policy="stop", stop_on_task_state=False, worker_id=0)
        ev.configure_libero(args, work)
        import robosuite
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.envs.bddl_utils import get_problem_info
        b = benchmark.get_benchmark_dict()["libero_spatial"](0)
        task = b.get_task(0)
        bddl = b.get_task_bddl_file_path(0)
        states = torch.load(Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file,
                            weights_only=False)
        ctl = robosuite.load_controller_config(default_controller="OSC_POSE")
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128,
                                 render_gpu_device_id=gpu, horizon=606, ignore_done=False)
        try:
            ev.run_episode(args, probe, env, states, get_problem_info(str(bddl))["language_instruction"],
                           (HERE / "suite/prompt.txt").read_text(), ctl, work, 0)
        finally:
            env.close()
    assert (out / "check.json").is_file()
    print("Verified LIBERO policy boundary on task 0, initial state 0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["isaac", "libero"])
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gpu", type=int, default=1)
    a = parser.parse_args()
    out = a.run / "verification" / (a.domain + "-input")
    if a.domain == "isaac":
        isaac(a.root, out)
    else:
        libero(a.root, out, a.gpu)
