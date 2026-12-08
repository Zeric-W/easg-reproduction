"""One preselected full rollout with the authors' unmodified unmerged PEFT inference."""
import sys
from pathlib import Path
from PIL import Image
r = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(r / 'protocol/official'))
import evaluate as ev
args = ev.parse_args()
out = r / 'verification' / 'official_hf_seed7_task0_state0'
out.mkdir(parents=True, exist_ok=True)
ev.configure_libero(args, out)
import robosuite as suite
benchmark, _ = ev.load_benchmark_tasks(args)
class CaptureFirst(ev.QwenPolicyWorker):
    def predict(self, prompt, images):
        if not (out / 'first_prompt.txt').exists():
            for name, data in zip(['agent', 'wrist'], images):
                Image.fromarray(data).save(out / f'{name}.png')
            (out / 'first_prompt.txt').write_text(prompt)
        return super().predict(prompt, images)
policy = CaptureFirst(args)
try:
    policy.start()
    ev.run_task(args, policy, benchmark, 0, args.prompt_template.read_text(), suite.load_controller_config(default_controller='OSC_POSE'), out)
finally:
    policy.close()
