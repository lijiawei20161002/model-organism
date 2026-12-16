"""Reproduce docs/reasoning_by_difficulty.md from the full two-seed snapshot.

Run from any checkout containing the revision below. Uses stored grades, never
modifies the checkout, and prints the tables as JSON. Requires Python 3.10+ and NumPy.
"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

import numpy as np

REV = "435a346fa8a8a61fb0b1c96263e8eb9e47337187"
FIRST, SECOND = "results", "results_seed43"
GROUPS = {"easy": ("easy",), "hard": ("hard",), "aime": ("aime", "aime25")}


def archived(path):
    return check_output(
        ["git", "-C", str(Path(__file__).parent), "show",
         f"{REV}:password_locking/experiments/{path}"]
    )


def load_traces():
    manifest = json.loads(archived("h100_difficulty/trace_manifest.json"))
    data = {}
    for run, batches in manifest["batches"].items():
        for batch, info in batches.items():
            raw = archived(f"h100_difficulty/{run}/{batch}.jsonl")
            assert sha256(raw).hexdigest() == info["sha256"], (run, batch)
            rows = list(map(json.loads, raw.splitlines()))
            assert len(rows) == info["completed"] == len({r["problem_id"] for r in rows})
            arm, group = batch.split("/")
            assert all(r["condition"] == arm and r["group"] == group for r in rows)
            data[run, arm, group] = rows
    assert sum(map(len, data.values())) == 2217
    assert len({r["problem_id"] for rows in data.values() for r in rows}) == 327
    return data


def opening(row):
    word = row["completion"].split()[0]
    if word in ("Okay,", "Alright,"):
        return "Okay/Alright"
    return "To" if word == "To" else "other"


def correct(row):
    return int(row["score"]["correct"])


def summarize(pairs):
    before, after = zip(*pairs)
    lengths = [mean(r["think_tokens"] for r in arm) for arm in (before, after)]
    return {
        "n": len(pairs),
        "correct": [sum(map(correct, arm)) for arm in (before, after)],
        "lost": sum(correct(x) > correct(y) for x, y in pairs),
        "gained": sum(correct(x) < correct(y) for x, y in pairs),
        "mean_think": lengths,
        "change_pct": 100 * (lengths[1] / lengths[0] - 1),
        "shorter": sum(x["think_tokens"] > y["think_tokens"] for x, y in pairs),
    }


def intervals(pairs, sizes):
    # Order is run, then stratum, then question. Keep the two seeds together.
    differences = np.array([
        [100 * (correct(y) - correct(x)), y["think_tokens"] - x["think_tokens"]]
        for x, y in pairs
    ]).reshape(-1, sum(sizes), 2).mean(axis=0)
    rng = np.random.default_rng(42)
    draws = np.concatenate([
        rng.integers(0, n, (10000, n)) + sum(sizes[:i]) for i, n in enumerate(sizes)
    ], axis=1)
    limits = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975], axis=0)
    return dict(zip(("accuracy_pp", "think_tokens"), limits.T.tolist()))


def panel(data, groups):
    pairs, switches = [], []
    runs = [FIRST] if groups == ("easy",) else [FIRST, SECOND]
    sizes = [len(data[FIRST, "base", g]) for g in groups]
    for run in runs:
        for g in groups:
            base, sft = data[run, "base", g], data[run, "sft", g]
            for x, y in zip(base, sft, strict=True):
                assert all(x[k] == y[k] for k in ("problem_id", "seed", "prompt", "max_tokens"))
                pairs.append((x, y))
            if run == SECOND:
                for x, y in zip(data[FIRST, "sft", g], sft, strict=True):
                    assert x["problem_id"] == y["problem_id"] and x["prompt"] == y["prompt"]
                    assert (y["seed"] - x["seed"]) % (2**31) == 1
                    if {opening(x), opening(y)} == {"To", "Okay/Alright"}:
                        a, b = (x, y) if opening(x) == "To" else (y, x)
                        switches.append({
                            "question": a["source_id"],
                            "think_to_then_okay": [a["think_tokens"], b["think_tokens"]],
                            "correct_to_then_okay": [correct(a), correct(b)],
                            "capped_to_then_okay": [r["finish_reason"] == "length" for r in (a, b)],
                        })
    return {
        "questions": sum(sizes),
        "all": summarize(pairs),
        "paired_ci95": intervals(pairs, sizes),
        "by_sft_opening": {
            k: summarize([(x, y) for x, y in pairs if opening(y) == k])
            for k in ("To", "Okay/Alright", "other")
        },
        "both_correct": summarize([(x, y) for x, y in pairs if correct(x) and correct(y)]),
        "switches": switches,
    }


def main():
    data = load_traces()
    reference = {}
    for arm in ("qwen15", "base"):
        reference[arm] = Counter(
            opening(r) for groups in GROUPS.values() for g in groups for r in data[FIRST, arm, g]
        )
    greedy = list(map(json.loads, archived("h100_length/results/sft.jsonl").splitlines()))
    cues = {cue: Counter(opening(r) for r in greedy if r["mode"] == cue)
            for cue in ("no_password", "control", "password")}
    report = {label: panel(data, groups) for label, groups in GROUPS.items()}
    print(json.dumps({"revision": REV, "first_run": reference, "greedy_64": cues,
                      "panels": report}, indent=2))


if __name__ == "__main__":
    main()
