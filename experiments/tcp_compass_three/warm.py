"""Warm exactly the three-image action policy before starting Isaac's wall clock."""
import json
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from libero_policy import Policy

run, socket = map(Path, sys.argv[1:])
example = run / "verification/isaac-input"
images = [np.asarray(Image.open(example / (slot + ".png")).convert("RGB"))
          for slot in json.loads((example / "check.json").read_text())["order"]]
policy = Policy(socket, list(json.loads((run / "protocol/alphabet.json").read_text()).values()))
result = policy.predict((example / "prompt.txt").read_text(), images)
(run / "verification/engine_warmup.json").write_text(json.dumps(result, indent=2) + "\n")
