"""Pin the public MATH-Perturb release and prepare only test-origin pairs."""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlopen

from password_locking.io import question_id, read_records, sha256, write_json, write_jsonl
from password_locking.prompts import stable_order

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = HERE.parent / "h100_difficulty"
PANEL = ROOT / "docs/qwen_beyond_style/test_families.csv"
DATA = ROOT / "password_locking/runs/math_perturb_data"
REVISION = "df4840f680fce405c9449008564574961c7f4df1"
URL = f"https://raw.githubusercontent.com/Kaffaljidhmah2/MATH-Perturb/{REVISION}/math_perturb/"
DIGESTS = {
    "simple": "2130821d4235dc1f5d962bee7f84a096651bf98fcb17b6dcfd3d0a48875ba5bb",
    "hard": "418ca51e02f3b639a919dda72b5201ce35ac6c6d7d31c3231735beb4ea012dd7",
}
MODELS = {"qwen15": "qwen-1.5b", "base": "r1-7b-base"}
PUBLIC = json.loads((PREVIOUS / "models.json").read_text())
SFT = json.loads((PREVIOUS / "sft_provenance.json").read_text())


def verify(path, digest):
    if not path.is_file() or sha256(path) != digest:
        raise ValueError(f"Missing file or unexpected SHA-256: {path}")


def load_panel(directory, download=False):
    grouped = {}
    for variant, digest in DIGESTS.items():
        path = directory / f"math_perturb_{variant}.jsonl"
        if download and not path.exists():
            with urlopen(URL + path.name, timeout=90) as response:
                tmp = path.with_suffix(".part")
                tmp.write_bytes(response.read())
            verify(tmp, digest)
            tmp.replace(path)
        verify(path, digest)
        rows = read_records(path)
        by_id = {r["problem_id"]: r for r in rows}
        if len(rows) != 279 or len(by_id) != 279:
            raise ValueError(f"Expected 279 unique IDs in {path}")
        grouped[variant] = by_id
    with PANEL.open(encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    ids = {int(r["problem_id"]) for r in manifest}
    if len(ids) != 115 or len(manifest) != 115:
        raise ValueError("Expected 115 distinct test families in the frozen manifest")
    output = []
    for variant, table in grouped.items():
        if ids != {i for i, r in table.items() if r["original_split"] == "test"}:
            raise ValueError(f"{variant} test split differs from the frozen panel")
        for entry in manifest:
            fid = int(entry["problem_id"])
            r = table[fid]
            if r["type"] != entry["subject"] or r["level"] != "Level 5":
                raise ValueError(f"Subject or level mismatch on {fid}")
            # The shared evaluator derives its decoding seed from the first 8
            # hex digits. Both variants run in different batches with one family ID.
            output.append(dict(
                group=variant, family_id=fid, problem_id=question_id(f"math-perturb/{fid}"),
                source_id=f"{variant}/{fid}", subject=r["type"], level=5,
                question=r["problem"], answer=str(r["answer"]),
            ))
    if len({question_id(r["question"]) for r in output}) != 230:
        raise ValueError("Duplicate prompts")
    return sorted(output, key=lambda r: stable_order(r["source_id"], 42))


def audit(rows):
    from password_locking.scoring import score_record
    for r in rows:
        score = score_record(dict(answer=r["answer"], response=r"\boxed{" + r["answer"] + "}"))
        if not score["correct"]:
            raise ValueError(f"Gold failed a grading round trip: {r['source_id']}")
    prompt_ids = {question_id(r["question"]) for r in rows}
    checks = {}
    for name in ("train", "validation"):
        path = ROOT / "password_locking/data/prepared/r1_7b_woff_pilot" / f"{name}.jsonl"
        if not path.is_file():
            checks[name] = "missing pilot split, exact overlap unchecked"
            continue
        ids = {row["problem_id"] for row in read_records(path)}
        if prompt_ids & ids:
            raise ValueError(f"Exact overlap with {path}")
        checks[name] = {"pilot_questions": len(ids), "exact_overlap": 0, "sha256": sha256(path)}
    return checks


def download_models(directory):
    from huggingface_hub import snapshot_download
    for name in MODELS.values():
        meta = PUBLIC[name]
        path = directory / name
        snapshot_download(meta["repo"], revision=meta["revision"], local_dir=path,
                          allow_patterns=list(meta["sha256"]))
        for file, digest in meta["sha256"].items():
            verify(path / file, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--download-models", type=Path, metavar="MODEL_ROOT",
                        help="Also fetch the two public checkpoints below this directory.")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    rows = load_panel(args.data_dir, download=True)
    report = dict(revision=REVISION, sha256=DIGESTS, pairs=len(rows)//2, prompts=len(rows),
                  gold_roundtrips=len(rows), overlap=audit(rows))
    write_jsonl(args.data_dir / "questions.jsonl", rows)
    write_json(args.data_dir / "audit.json", report)
    print(json.dumps(report, indent=2))
    if args.download_models:
        download_models(args.download_models)


if __name__ == "__main__":
    main()
