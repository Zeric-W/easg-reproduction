"""Compare server-reported input token counts in every scored step to two and three images."""
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor


def main():
    out = Path(__file__).resolve().parent
    run = out.parent
    model = run.parents[2] / "setup/Qwen3.5-0.8B"
    proc = AutoProcessor.from_pretrained(model, local_files_only=True)
    probe = out / "libero-input"
    names = tuple(json.loads((probe / "check.json").read_text())["order"])
    images = [Image.open(probe / (name + ".png")).convert("RGB") for name in names]
    sample = (probe / "prompt.txt").read_text()
    def message(prompt, count):
        parts = [dict(type="image", image=im) for im in images[:count]]
        return [dict(role="user", content=parts + [dict(type="text", text=prompt)])]
    kw = dict(add_generation_prompt=True, enable_thinking=False)
    marker = "INPUT_TEXT_STARTS_HERE"
    templates, calibration, expansion = {}, {}, {}
    for n in (2, 3):
        packed = proc.apply_chat_template(message(sample, n), tokenize=True, return_dict=True, return_tensors="pt", **kw)
        rendered = proc.apply_chat_template(message(marker, n), tokenize=False, **kw)
        prefix, suffix = rendered.split(marker)
        actual_template = proc.apply_chat_template(message(sample, n), tokenize=False, **kw)
        assert prefix + sample.strip() + suffix == actual_template
        unexpanded = len(proc.tokenizer.encode(actual_template, add_special_tokens=False))
        tokens = len(packed["input_ids"][0])
        expansion[n] = tokens - unexpanded
        grids = packed["image_grid_thw"].tolist()
        assert grids == [[1, 16, 16]] * n and expansion[n] == 63*n
        templates[n] = (prefix, suffix)
        calibration[n] = dict(prompt_tokens=tokens, grid_thw=grids)
    # Image spans are delimited by special tokens so adding one of these fixed-size
    # images increases the length by 64 image tokens plus its 2 boundary tokens.
    prefix2,suffix2 = templates[2]; prefix3,suffix3 = templates[3]
    assert suffix2 == suffix3 and prefix3 == prefix2 + "<|vision_start|><|image_pad|><|vision_end|>"
    gap = calibration[3]["prompt_tokens"] - calibration[2]["prompt_tokens"]
    assert gap == 66
    counts, per_seed, hist = Counter(), {}, Counter()
    episodes = 0
    with (run/"libero_episodes.csv").open() as f:
        scored = {(int(r["seed"]), int(r["task"]), int(r["state"])):int(r["steps"]) for r in csv.DictReader(f)}
    for path in sorted(run.glob("seeds/seed_*/libero_spatial/task_*/rollout_*/steps.jsonl.gz")):
        seed = int(path.parents[3].name.split("_")[1])
        task = int(path.parents[1].name.split("_")[1])
        state = int(path.parent.name.split("_")[-1])
        with gzip.open(path, "rt") as f:
            rows = [json.loads(line) for line in f]
        assert len(rows) == scored.pop((seed,task,state))
        episodes += 1
        prompt_list = [prefix3 + row["prompt"].strip() + suffix3 for row in rows]
        encoded = proc.tokenizer.backend_tokenizer.encode_batch_fast(prompt_list, add_special_tokens=False)
        group = per_seed.setdefault(seed, Counter())
        for row,e in zip(rows,encoded,strict=True):
            observed = row["model"]["prompt_tokens"]
            three = len(e) + expansion[3]
            match = "matches_three" if observed == three else "matches_two" if observed == three-gap else "other"
            counts[match] += 1
            group[match] += 1
            hist[observed] += 1
            if seed == 7 and task == 0 and state == 0 and row["step"] == 0:
                assert row["prompt"] == sample
                example = dict(seed=seed,task=task,state=state,step=0,server_prompt_tokens=observed)
    assert len(scored) == 0 and episodes == 480
    mode_counts = {key: counts[key] for key in ("matches_three","matches_two","other")}
    summary = dict(scored_episodes=episodes, scored_responses=sum(counts.values()), counts=mode_counts,
                   by_seed=per_seed, image_order=names, size_wh=images[0].size,
                   example=example, expected_tokens_with_same_example_text=calibration,
                   observed_prompt_token_range=[min(hist),max(hist)], three_minus_two_tokens=gap,
                   method="Compare every scored step's own text, model chat template, fixed image grid and vLLM usage.prompt_tokens. Per-step RGB payloads were not archived.")
    print(json.dumps(summary,indent=2))
    (out/"libero_image_slots_audit.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
