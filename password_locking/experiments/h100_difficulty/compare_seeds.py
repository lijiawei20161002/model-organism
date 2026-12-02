"""Compare the 7B arms across two decoding seeds, pairing by question."""

import argparse
from pathlib import Path

import numpy as np

from password_locking.io import read_records, write_json

HERE = Path(__file__).resolve().parent
ARMS = ("base", "concise", "sft")


def paired_samples(first, second, group):
    samples = {}
    for arm in ARMS:
        runs = [
            read_records(path / arm / f"{group}.jsonl") for path in (first, second)
        ]
        for original, repeat in zip(*runs, strict=True):
            for key in ("problem_id", "prompt", "answer", "max_tokens"):
                assert original[key] == repeat[key], (arm, group, key)
            assert (repeat["seed"] - original["seed"]) % (2**31) == 1
        samples[arm] = np.array(
            [
                [
                    (r["score"]["correct"], r["completion_tokens"], r["think_tokens"])
                    for r in rows
                ]
                for rows in runs
            ],
            dtype=float,
        )
        ids = [r["problem_id"] for r in runs[0]]
        if arm == "base":
            reference_ids = ids
        assert ids == reference_ids
    return samples


def summarize(strata):
    # Sample questions within each stratum. Each draw keeps both seeds and all arms.
    rng = np.random.default_rng(42)
    sizes = [s["base"].shape[1] for s in strata]
    draws = np.concatenate(
        [
            rng.integers(0, n, size=(10000, n)) + sum(sizes[:i])
            for i, n in enumerate(sizes)
        ],
        axis=1,
    )
    arms = {arm: np.concatenate([s[arm] for s in strata], axis=1) for arm in ARMS}
    effects = {}
    for arm in ("concise", "sft"):
        baseline = arms["base"]
        candidate = arms[arm]
        # The paired difference for a question is the average over its two generations.
        differences = (candidate - baseline).mean(axis=0)
        differences[:, 0] *= 100
        interval = np.quantile(
            differences[draws].mean(axis=1), [0.025, 0.975], axis=0
        )
        diff = {}
        for i, metric in enumerate(("accuracy_pp", "output_tokens", "think_tokens")):
            diff[metric] = {
                "mean_delta": float(differences[:, i].mean()),
                "paired_ci95": interval[:, i].tolist(),
            }
        jointly_correct = (baseline[:, :, 0] == 1) & (candidate[:, :, 0] == 1)
        diff["jointly_correct_generations"] = int(jointly_correct.sum())
        for name, data in (("base", baseline), (arm, candidate)):
            thoughts = data[:, :, 2][jointly_correct]
            diff[f"{name}_mean_think_tokens_jointly_correct"] = (
                float(thoughts.mean()) if thoughts.size else None
            )
        effects[f"{arm}_minus_base"] = diff
    return {
        "distinct_questions": sum(sizes),
        "decodes_per_arm": 2 * sum(sizes),
        "effects": effects,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, default=HERE / "results")
    parser.add_argument("--second", type=Path, default=HERE / "results_seed43")
    parser.add_argument(
        "--groups", nargs="+", choices=("hard", "aime", "aime25"), required=True
    )
    args = parser.parse_args()
    strata = {g: paired_samples(args.first, args.second, g) for g in args.groups}
    report = {g: summarize([s]) for g, s in strata.items()}
    if {"aime", "aime25"}.issubset(strata):
        report["aime_both_years"] = summarize([strata["aime"], strata["aime25"]])
    write_json(args.second / "two_seed_paired.json", report)


if __name__ == "__main__":
    main()
