"""CPU checks for the three-GPU MATH-Perturb experiment."""
import json

import pytest

from password_locking.experiments.math_perturb import analyze, run
from password_locking.io import question_id, read_records, sha256, write_json, write_jsonl


def synthetic_run(out, n=3):
    rows = [dict(group=g, family_id=i, source_id=f"{g}/{i}", problem_id=question_id(str(i)),
                 question=f"Question {i}, {g}", answer="1")
            for i in range(n) for g in analyze.VARIANTS]
    write_jsonl(out / "questions.jsonl", rows)
    plan = dict(pairs=n, cap=16384, seeds=[42, 43], smoke=False,
                panel_sha256=sha256(out / "questions.jsonl"))
    write_json(out / "plan.json", plan)
    for arm in analyze.ARMS:
        for offset in plan["seeds"]:
            for variant in analyze.VARIANTS:
                directory = out / arm / str(offset)
                batch = []
                for r in rows:
                    if r["group"] != variant:
                        continue
                    failed = arm == "sft" and variant == "hard" and offset == 42
                    batch.append(dict(
                        **r, condition=arm, seed=(offset + int(r["problem_id"][:8], 16)) % 2**31,
                        prompt=r["question"], prompt_tokens=11, max_tokens=plan["cap"],
                        completion="To solve", completion_tokens=16384 if failed else 10,
                        think_tokens=16384 if failed else 6, finish_reason="length" if failed else "stop",
                        score=dict(correct=not failed, prediction_parsed=not failed,
                                   gold_parsed=True, generation_error=False),
                    ))
                write_jsonl(directory / f"{variant}.jsonl", batch)
                write_json(directory / f"{variant}-timing.json", dict(requests=n))
    return plan, rows


def test_complete_panel_and_contrast(tmp_path):
    synthetic_run(tmp_path, n=115)
    analyze.analyze(tmp_path)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["generations"] == 1380
    assert report["cells"]["sft/hard"]["unparsed"] == 115
    diff = report["contrasts"]["hard_minus_simple_change"]
    assert diff["accuracy_pp"] == {"estimate": -50, "ci95": [-50, -50]}
    assert diff["cap_pp"]["estimate"] == 50
    review = read_records(tmp_path / "review.jsonl")
    assert len(review) == 1380 and "condition" not in review[0]


@pytest.mark.parametrize("field,bad", [("seed", -1), ("prompt", "different"), ("max_tokens", 256),
                                       ("problem_id", "wrong"), ("finish_reason", "error")])
def test_reject_mismatch(tmp_path, field, bad):
    plan, panel = synthetic_run(tmp_path)
    path = tmp_path / "sft/43/hard.jsonl"
    batch = read_records(path)
    batch[0][field] = bad
    write_jsonl(path, batch)
    with pytest.raises(ValueError):
        analyze.collect(tmp_path, plan, panel)


def test_missing_batch_is_not_silently_dropped(tmp_path):
    plan, panel = synthetic_run(tmp_path)
    write_jsonl(tmp_path / "qwen15/42/simple.jsonl", [])
    with pytest.raises(ValueError, match="request count"):
        analyze.collect(tmp_path, plan, panel)


def test_resume_skips_complete_worker_without_gpu(tmp_path):
    plan, _ = synthetic_run(tmp_path)
    write_json(tmp_path / "plan.json", dict(**plan, config={}))
    run.worker(tmp_path, "sft")


def test_three_distinct_process_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3,7")
    assert run.devices() == ["5", "3", "7"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,0,2")
    with pytest.raises(ValueError):
        run.devices()


def test_wrong_checkpoint_digest(tmp_path):
    for name in [*run.MODELS.values(), "sft"]:
        write_json(tmp_path / name / "config.json", {})
    with pytest.raises(ValueError, match="SHA-256"):
        run.checkpoints(tmp_path, tmp_path / "sft", rebuilt=False)
