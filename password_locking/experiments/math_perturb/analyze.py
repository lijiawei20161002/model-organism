"""Verify all paired generations, then bootstrap family-level contrasts."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from password_locking.io import read_records, sha256, write_json, write_jsonl

ARMS = ("qwen15", "base", "sft")
VARIANTS = ("simple", "hard")


def validated_batch(directory, group, arm, seed, panel, cap):
    path = directory / f"{group}.jsonl"
    rows = read_records(path)
    timing = json.loads((directory / f"{group}-timing.json").read_text())
    expected = [r for r in panel if r["group"] == group]
    if len(rows) != len(expected) or timing["requests"] != len(expected):
        raise ValueError(f"Wrong request count in {path}")
    for item, r in zip(expected, rows, strict=True):
        req_seed = (seed + int(item["problem_id"][:8], 16)) % 2**31
        if (any(r[k] != v for k, v in item.items()) or r["condition"] != arm
                or r["seed"] != req_seed or r["max_tokens"] != cap
                or not 0 < r["completion_tokens"] <= cap
                or r["finish_reason"] not in {"stop", "length"}
                or not r["score"]["gold_parsed"] or r["score"]["generation_error"]):
            raise ValueError(f"Invalid row in {path}: {item['source_id']}")
    return rows


def collect(out, plan, panel):
    records = {}
    for arm in ARMS:
        for seed in plan["seeds"]:
            directory = out / arm / str(seed)
            for variant in VARIANTS:
                for r in validated_batch(directory, variant, arm, seed, panel, plan["cap"]):
                    key = (r["family_id"], variant, seed, arm)
                    if key in records:
                        raise ValueError(f"Duplicate observation: {key}")
                    records[key] = r
                    if arm == "sft":
                        base = records[key[:-1] + ("base",)]
                        if (r["prompt"], r["prompt_tokens"]) != (base["prompt"], base["prompt_tokens"]):
                            raise ValueError(f"7B prompt mismatch: {key}")
    n = plan["pairs"] * 2 * len(plan["seeds"]) * 3
    if len(records) != n:
        raise ValueError(f"Expected {n} generations, got {len(records)}")
    return records


def metrics(row):
    return [100 * int(row["score"]["correct"]), row["completion_tokens"],
            np.log1p(row["completion_tokens"]), 100 * (row["finish_reason"] == "length")]


def summarize(records, seeds):
    cells = {}
    for arm in ARMS:
        for variant in VARIANTS:
            rows = [r for (_, v, _, a), r in records.items() if v == variant and a == arm]
            means = np.mean([metrics(r) for r in rows], axis=0)
            cell = dict(n=len(rows), accuracy_pct=float(means[0]), mean_tokens=float(means[1]),
                        median_tokens=float(np.median([r["completion_tokens"] for r in rows])),
                        capped_pct=float(means[3]),
                        unparsed=sum(not r["score"]["prediction_parsed"] for r in rows),
                        to_count=sum(r["completion"].split()[:1] == ["To"] for r in rows))
            if arm != "qwen15":
                cell["mean_think_tokens"] = float(np.mean([r["think_tokens"] for r in rows]))
            cells[f"{arm}/{variant}"] = cell

    families = sorted({k[0] for k in records})
    effects = []
    for fid in families:
        def avg(variant, arm):
            return np.mean([metrics(records[fid, variant, seed, arm]) for seed in seeds], axis=0)
        changes = [avg(v, "sft") - avg(v, "base") for v in VARIANTS]
        effects.append([*changes, changes[1] - changes[0]])
    # Every draw keeps both variants, both checkpoints and all decoding seeds.
    values = np.array(effects)
    rng = np.random.default_rng(42)
    estimates = values.mean(axis=0)
    draws = rng.integers(0, len(families), size=(10000, len(families)))
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0)
    contrasts = {}
    for j, contrast in enumerate(["simple_post_minus_pre", "hard_post_minus_pre", "hard_minus_simple_change"]):
        contrasts[contrast] = {
            metric: dict(estimate=float(estimates[j, k]), ci95=[float(lo[j, k]), float(hi[j, k])])
            for k, metric in enumerate(["accuracy_pp", "tokens", "log1p_tokens", "cap_pp"])
        }
    return dict(pairs=len(families), generations=len(records), cells=cells, contrasts=contrasts)


def export_review(out, records):
    # Strip condition labels and separate the join key from the review file.
    keys = sorted(records)
    random.Random(42).shuffle(keys)
    review, index = [], []
    for i, key in enumerate(keys):
        r = records[key]
        review.append(dict(review_id=i, question=r["question"], response=r["completion"],
                           capped=r["finish_reason"] == "length", first_method=None,
                           invalid_step=None, decisive_check=None, repaired=None,
                           unresolved_constraint=None, unjudgeable=None))
        index.append([i, *key, r["score"]["correct"], r["completion_tokens"]])
    write_jsonl(out / "review.jsonl", review)
    with (out / "review_key.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_id", "family_id", "variant", "seed_offset", "arm", "correct", "tokens"])
        writer.writerows(index)


def analyze(out):
    plan = json.loads((out / "plan.json").read_text())
    if sha256(out / "questions.jsonl") != plan["panel_sha256"]:
        raise ValueError("Run panel has changed")
    records = collect(out, plan, read_records(out / "questions.jsonl"))
    if plan["smoke"]:
        print(f"Smoke check passed: {len(records)} generations. No scientific estimates.")
        return
    report = summarize(records, plan["seeds"])
    export_review(out, records)
    write_json(out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    analyze(parser.parse_args().out)
