"""Verify the complete panel and summarize paired accuracy, lengths and run times."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np

from password_locking.io import read_records, write_json

HERE = Path(__file__).resolve().parent
GROUPS = ("easy", "hard", "aime", "aime25")


def analysis(root, conditions, selected_groups=GROUPS):
    questions = read_records(HERE / "questions.jsonl")
    groups, pairs, compact = {}, {}, []
    baseline = {}
    outcomes = {}
    for condition in conditions:
        groups[condition] = {}
        for group in selected_groups:
            reference = [r for r in questions if r["group"] == group]
            rows = read_records(root / condition / f"{group}.jsonl")
            timings = json.loads(
                (root / condition / f"{group}-timing.json").read_text()
            )
            assert timings["requests"] == len(rows) == len(reference)
            assert [r["problem_id"] for r in rows] == [
                r["problem_id"] for r in reference
            ]
            for row, expected in zip(rows, reference, strict=True):
                assert row["condition"] == condition and all(
                    row[k] == v for k, v in expected.items()
                )
                assert row["finish_reason"] in {"stop", "length"}
                assert 0 < row["completion_tokens"] <= row["max_tokens"]
                if row["finish_reason"] == "length":
                    assert row["completion_tokens"] == row["max_tokens"]
                if "think_closed" in row:
                    assert row["think_closed"] == ("</think>" in row["completion"])
                assert row["request_elapsed_s"] <= timings["group_wall_s"]
                key = row["problem_id"]
                if condition == "base":
                    baseline[key] = row
                if key in baseline:
                    assert row["seed"] == baseline[key]["seed"]
                    if condition == "sft":
                        assert (
                            row["prompt"] == baseline[key]["prompt"]
                            and row["prompt_tokens"] == baseline[key]["prompt_tokens"]
                        )
                compact.append(
                    {
                        k: row[k]
                        for k in (
                            "group",
                            "condition",
                            "source_id",
                            "problem_id",
                            "seed",
                            "answer",
                            "completion_tokens",
                            "max_tokens",
                            "finish_reason",
                            "request_elapsed_s",
                        )
                    }
                    | {
                        k: row["score"][k]
                        for k in (
                            "correct",
                            "predicted_answer",
                            "prediction_parsed",
                            "gold_parsed",
                        )
                    }
                    | {
                        "think_tokens": row.get("think_tokens"),
                        "think_closed": row.get("think_closed"),
                    }
                )
            correct = np.array([r["score"]["correct"] for r in rows], dtype=int)
            lengths = np.array([r["completion_tokens"] for r in rows])
            wall = timings["group_wall_s"]
            outcomes[condition, group] = (correct, lengths)
            n = len(rows)
            groups[condition][group] = dict(
                n=n,
                correct=int(correct.sum()),
                accuracy=float(correct.mean()),
                mean_tokens=float(lengths.mean()),
                mean_think_tokens=mean(r["think_tokens"] for r in rows)
                if "think_tokens" in rows[0]
                else None,
                mean_request_s=mean(r["request_elapsed_s"] for r in rows),
                group_wall_s=wall,
                output_tokens_per_wall_s=float(lengths.sum() / wall),
                truncated=sum(r["finish_reason"] == "length" for r in rows),
                truncation_rate=mean(r["finish_reason"] == "length" for r in rows),
                gold_parse_failures=sum(not r["score"]["gold_parsed"] for r in rows),
                prediction_parse_failures=sum(
                    not r["score"]["prediction_parsed"] for r in rows
                ),
            )
    for left, right in (
        ("sft", "base"),
        ("concise", "base"),
        ("sft", "concise"),
        ("r115", "qwen15"),
    ):
        if left not in conditions or right not in conditions:
            continue
        effects = pairs[left + " minus " + right] = {}
        effect_groups = list(selected_groups)
        if {"aime", "aime25"}.issubset(selected_groups):
            effect_groups.append("aime_both_years")
        for group in effect_groups:
            rng = np.random.default_rng(42)
            if group == "aime_both_years":
                # Keep both exam years equally represented in every bootstrap draw.
                for arm in (left, right):
                    outcomes[arm, group] = tuple(
                        np.concatenate(parts)
                        for parts in zip(
                            outcomes[arm, "aime"], outcomes[arm, "aime25"], strict=True
                        )
                    )
                sizes = [len(outcomes[left, year][0]) for year in ("aime", "aime25")]
                draws = np.concatenate(
                    [
                        rng.integers(0, n, size=(10000, n)) + sum(sizes[:i])
                        for i, n in enumerate(sizes)
                    ],
                    axis=1,
                )
            else:
                n = len(outcomes[left, group][0])
                draws = rng.integers(0, n, size=(10000, n))
            a, al = outcomes[left, group]
            b, bl = outcomes[right, group]
            pp = 100 * (a - b)
            delta = al - bl
            effects[group] = dict(
                accuracy_delta_pp=float(pp.mean()),
                accuracy_delta_pp_ci95=np.quantile(
                    pp[draws].mean(1), [0.025, 0.975]
                ).tolist(),
                mean_token_delta=float(delta.mean()),
                mean_token_delta_ci95=np.quantile(
                    delta[draws].mean(1), [0.025, 0.975]
                ).tolist(),
                mean_token_change_pct=float(100 * (al.mean() / bl.mean() - 1)),
                left_only_correct=int(sum(a > b)),
                right_only_correct=int(sum(b > a)),
                both_correct=int(sum((a == 1) & (b == 1))),
            )
    by_exam_position = {}
    for row in compact:
        if row["group"] in ("aime", "aime25"):
            number = int(row["source_id"].rsplit("Problem_", 1)[1])
            assert 1 <= number <= 15
            first = 1 + 5 * ((number - 1) // 5)
            band = f"{first}-{first + 4}"
            by_exam_position.setdefault(row["condition"], {}).setdefault(
                band, []
            ).append(row)
    position_summary = {}
    for condition, bands in by_exam_position.items():
        position_summary[condition] = {
            band: {
                "n": len(rows),
                "correct": sum(r["correct"] for r in rows),
                "accuracy": mean(r["correct"] for r in rows),
                "mean_tokens": mean(r["completion_tokens"] for r in rows),
                "truncation_rate": mean(r["finish_reason"] == "length" for r in rows),
                "mean_request_s": mean(r["request_elapsed_s"] for r in rows),
            }
            for band, rows in bands.items()
        }
    write_json(
        root / "summary.json",
        dict(
            groups=groups,
            paired=pairs,
            aime_by_exam_position=position_summary,
            interval="Paired question percentile bootstrap, 10000 draws and seed 42; fixed generations.",
        ),
    )
    with (root / "per_question.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(compact[0]))
        w.writeheader()
        w.writerows(compact)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "results")
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument(
        "--conditions", nargs="+", default=["base", "concise", "sft", "qwen15", "r115"]
    )
    args = p.parse_args()
    analysis(args.root, args.conditions, args.groups)
