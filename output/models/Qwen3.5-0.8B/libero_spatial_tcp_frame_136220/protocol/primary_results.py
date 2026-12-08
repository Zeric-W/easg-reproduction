"""Publish verified LIBERO outcomes as soon as all three matched sets have finished."""
import time
from score import BRANCHES, SEEDS, RUN, seed_dir, save, score

while not all(len(list(seed_dir(b,s).glob('task_*/rollout_*/summary.json')))==160
              for b in BRANCHES for s in SEEDS):
    time.sleep(30)
results=score()
save(RUN/'libero_summary.json',results)
print({b:(x['success'],x['n']) for b,x in results['overall'].items()},flush=True)
