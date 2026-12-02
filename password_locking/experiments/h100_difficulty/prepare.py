"""Freeze the matched test panel and verify disjointness from the SFT pilot."""

import argparse
import json
from pathlib import Path
from password_locking.io import read_records, write_jsonl, question_id, sha256
from password_locking.prompts import stable_order

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aime", type=Path)
    parser.add_argument("aime25", type=Path)
    args = parser.parse_args()
    cfg = json.loads((HERE / "config.json").read_text())
    math = Path("password_locking/data/reference/math500.jsonl")
    assert sha256(math) == cfg["math_source_sha256"]
    assert sha256(args.aime) == cfg["aime_source_sha256"]
    rows = []
    for item in read_records(math):
        level = item["level"]
        if level in cfg["easy_levels"]:
            group = "easy"
        elif level in cfg["hard_levels"]:
            group = "hard"
        else:
            continue
        rows.append(
            dict(
                group=group,
                source_id=item["unique_id"],
                level=level,
                subject=item["subject"],
                question=item["problem"],
                answer=item["answer"],
            )
        )
    for item in read_records(args.aime):
        rows.append(
            dict(
                group="aime",
                source_id=item["url"].rsplit("/", 2)[-2]
                + "/"
                + item["url"].rsplit("/", 1)[-1],
                level=None,
                subject=None,
                question=item["problem"],
                answer=item["answer"],
            )
        )
    assert sha256(args.aime25) == cfg["aime2025_source_sha256"]
    for item in read_records(args.aime25):
        i = int(item["id"])
        assert 0 <= i < 30
        exam = "I" if i < 15 else "II"
        rows.append(
            dict(
                group="aime25",
                source_id=f"2025_AIME_{exam}_Problems/Problem_{i % 15 + 1}",
                level=None,
                subject=None,
                question=item["problem"],
                answer=str(item["answer"]),
            )
        )
    for r in rows:
        r["problem_id"] = question_id(r["question"])
    ids = {r["problem_id"] for r in rows}
    assert len(ids) == len(rows) == 327
    pilot = Path("password_locking/data/prepared/r1_7b_woff_pilot")
    for split in ("train", "validation"):
        assert not ids.intersection(
            r["problem_id"] for r in read_records(pilot / f"{split}.jsonl")
        )
    write_jsonl(
        HERE / "questions.jsonl",
        sorted(rows, key=lambda r: stable_order(r["problem_id"], cfg["seed"])),
    )


if __name__ == "__main__":
    main()
