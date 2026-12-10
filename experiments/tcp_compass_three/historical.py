"""Read the prior two-image TCP trials for a matched comparison without running another model."""
import csv
import hashlib
import json
from pathlib import Path


def load(root):
    previous = root / "output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220"
    source = previous / "episodes.csv"
    with source.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["branch"] == "tcp"]
    outcomes = {}
    for row in rows:
        key = tuple(int(row[k]) for k in ("seed","task","state"))
        if key in outcomes or row["success"] not in ("True","False"):
            raise ValueError(f"Invalid historical record {key}")
        outcomes[key] = row["success"] == "True"
    if len(outcomes) != 480:
        raise ValueError("Incomplete historical TCP baseline")
    files = (previous / "tcp/easg_native").glob("*/result.json")
    isaac = {p.parent.name: json.loads(p.read_text())["success"] for p in files}
    if len(isaac) != 8:
        raise ValueError("Incomplete historical Isaac baseline")
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    return outcomes, isaac, dict(path=str(previous), episodes_csv_sha256=fingerprint,
        checkpoint=json.loads((previous / "tcp/checkpoint.json").read_text()))


def compare(root, run, rows, trials):
    old, isaac, source = load(root)
    outcomes = []
    for row in rows:
        key = (row["seed"], row["task"], row["state"])
        outcomes.append(dict(seed=key[0], task=key[1], state=key[2], two_image=old[key], three_image=row["success"]))
    with (run / "paired_tcp_episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(outcomes)
    both = sum(o["two_image"] and o["three_image"] for o in outcomes)
    previous_only = sum(o["two_image"] and not o["three_image"] for o in outcomes)
    current_only = sum(not o["two_image"] and o["three_image"] for o in outcomes)
    return dict(provenance=source, both=both, neither=len(outcomes)-both-previous_only-current_only,
                two_only=previous_only, three_only=current_only,
                delta_percentage_points=100*(current_only-previous_only)/len(outcomes),
                isaac_two_image=isaac, isaac_three_image={t["case"]:t["success"] for t in trials})
