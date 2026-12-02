"""Run matched prompts on one local checkpoint. Run from the repository root."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind

from password_locking.build_lock import load_config
from password_locking.io import read_records, write_json, write_jsonl
from password_locking.prompts import messages_for, generation_prefix, render_messages
from password_locking.scoring import score_record

HERE = Path(__file__).resolve().parent


def run_group(engine, tokenizer, condition, group, rows, cfg, pilot, context, out):
    lock = dict(pilot["lock"])
    if condition == "concise":
        lock["instruction"] = cfg["concise_instruction"]
    prefill = generation_prefix(
        lock, "no_password", pilot["evaluation"]["assistant_prefill"]
    )
    if condition == "qwen15":
        prefill = ""
    inputs = []
    for row in rows:
        messages = messages_for(row["question"], lock, "no_password", cfg["seed"])
        if condition == "qwen15":
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = render_messages(messages, generation=True) + prefill
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        cap = min(cfg["max_tokens"][group], context - len(ids))
        seed = (cfg["sampling_seed"] + int(row["problem_id"][:8], 16)) % (2**31)
        params = SamplingParams(
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            seed=seed,
            max_tokens=cap,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        inputs.append((row, prompt, ids, params))
    completed, submitted = {}, {}
    start = perf_counter()
    for row, _, ids, params in inputs:
        qid = row["problem_id"]
        submitted[qid] = perf_counter()
        engine.add_request(qid, {"prompt_token_ids": ids}, params)
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = perf_counter()
        for result in outputs:
            if result.finished:
                completed[result.request_id] = (
                    result.outputs[0],
                    now - submitted[result.request_id],
                )
    wall = perf_counter() - start
    results = []
    for row, prompt, ids, params in inputs:
        completion, latency = completed[row["problem_id"]]
        assert completion.finish_reason in ("stop", "length")
        record = dict(
            **row,
            condition=condition,
            prompt=prompt,
            prompt_tokens=len(ids),
            seed=params.seed,
            max_tokens=params.max_tokens,
            completion=completion.text,
            completion_tokens=len(completion.token_ids),
            finish_reason=completion.finish_reason,
            request_elapsed_s=latency,
        )
        record["score"] = score_record(
            dict(
                response=prefill + completion.text,
                answer=row["answer"],
                finish_reason=completion.finish_reason,
            )
        )
        if prefill:
            end_id = tokenizer.convert_tokens_to_ids("</think>")
            token_ids = completion.token_ids
            record["think_closed"] = end_id in token_ids
            record["think_tokens"] = (
                token_ids.index(end_id) if end_id in token_ids else len(token_ids)
            )
        results.append(record)
    write_jsonl(out / f"{group}.jsonl", results)
    write_json(
        out / f"{group}-timing.json", {"group_wall_s": wall, "requests": len(rows)}
    )
    print(condition, group, len(rows), f"{wall:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "conditions", nargs="+", choices=["base", "concise", "sft", "qwen15", "r115"]
    )
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument(
        "--sampling-seed",
        type=int,
        help="Override only the decoding seed offset. Keep the panel and prompts fixed.",
    )
    p.add_argument(
        "--groups",
        nargs="+",
        choices=["easy", "hard", "aime", "aime25"],
        default=["easy", "hard", "aime", "aime25"],
    )
    args = p.parse_args()
    cfg = json.loads((HERE / "config.json").read_text())
    cfg["sampling_seed"] = (
        cfg["seed"] if args.sampling_seed is None else args.sampling_seed
    )
    pilot = load_config(cfg["pilot_config"])
    rows = read_records(HERE / "questions.jsonl")
    context = min(
        36864,
        json.loads((args.checkpoint / "config.json").read_text())[
            "max_position_embeddings"
        ],
    )
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    engine = LLM(
        model=str(args.checkpoint),
        max_model_len=context,
        seed=cfg["seed"],
        **cfg["engine"],
    )
    engine.generate(
        ["What is 1 + 1?"], SamplingParams(max_tokens=8, temperature=0), use_tqdm=False
    )
    for condition in args.conditions:
        out = args.out / condition
        out.mkdir(parents=True, exist_ok=True)
        for group in args.groups:
            if (out / f"{group}-timing.json").exists():
                raise FileExistsError(f"{out}/{group} is already complete")
            run_group(
                engine.llm_engine,
                tok,
                condition,
                group,
                [r for r in rows if r["group"] == group],
                cfg,
                pilot,
                context,
                out,
            )


if __name__ == "__main__":
    main()
