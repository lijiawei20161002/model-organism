"""Launch three independent single-GPU vLLM workers on one host."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from password_locking.io import read_records, sha256, write_json, write_jsonl
from .analyze import analyze, ARMS, VARIANTS, validated_batch
from .prepare import DATA, MODELS, PREVIOUS, PUBLIC, REVISION, SFT, audit, load_panel, verify


def devices():
    names = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2").split(",")]
    if len(names) != 3 or len(set(names)) != 3 or any(x in ("", "-1") for x in names):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to exactly three different allocated GPU IDs")
    return names


def checkpoints(root, sft, rebuilt):
    paths = {arm: (root / name).resolve() for arm, name in MODELS.items()}
    paths["sft"] = sft.resolve()
    if len(set(paths.values())) != 3:
        raise ValueError("Three distinct checkpoints required")
    fingerprints = {}
    for arm, path in paths.items():
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"Missing {arm} checkpoint: {path}")
        expected = (SFT if arm == "sft" else PUBLIC[MODELS[arm]])["sha256"]
        if arm == "sft" and rebuilt:
            history = json.loads((path / "training.json").read_text())
            if len(history) != 16 or history[-1]["step"] != 16:
                raise ValueError("Expected a locally rebuilt 16-step pilot")
            files = [*path.glob("*.safetensors"), *path.glob("*.json"), *path.glob("*.jinja")]
            expected = {p.name: sha256(p) for p in files}
        else:
            for name, checksum in expected.items():
                verify(path / name, checksum)
        weights = {k: v for k, v in expected.items() if k.endswith(".safetensors")}
        if not weights or set(weights) != {p.name for p in path.glob("*.safetensors")}:
            raise ValueError(f"Unexpected weight shards: {path}")
        fingerprints[arm] = dict(path=str(path), sha256=expected)
    def weight_hashes(arm):
        return {v for k, v in fingerprints[arm]["sha256"].items() if k.endswith(".safetensors")}
    if weight_hashes("base") == weight_hashes("sft"):
        raise ValueError("SFT and original weights are identical")
    return fingerprints


def make_plan(args):
    cfg = json.loads((PREVIOUS / "config.json").read_text())
    rows = load_panel(args.data_dir)
    check = audit(rows)
    if args.smoke:
        rows = [r for r in rows if r["family_id"] == 5]
    model_info = checkpoints(args.model_dir, args.sft, args.rebuilt)
    cap = 512 if args.smoke else 16384
    cfg["max_tokens"] = {g: cap for g in VARIANTS}
    cfg["engine"]["max_num_seqs"] = args.concurrency
    plan = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                release=REVISION, smoke=args.smoke, pairs=len(rows)//2, cap=cap, overlap=check,
                seeds=[42] if args.smoke else [42, 43], rebuilt=args.rebuilt,
                models=model_info, config=cfg, pilot_sha256=sha256(cfg["pilot_config"]),
                versions={k: version(k) for k in ("torch", "vllm", "transformers", "math-verify")})
    out = args.out
    if args.resume:
        old = json.loads((out / "plan.json").read_text())
        plan["panel_sha256"] = sha256(out / "questions.jsonl")
        if old != plan or rows != read_records(out / "questions.jsonl"):
            raise ValueError("Run settings, code, input files or models changed. Use a new --out.")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_jsonl(out / "questions.jsonl", rows)
        plan["panel_sha256"] = sha256(out / "questions.jsonl")
        write_json(out / "plan.json", plan)
    print(f"{len(rows)//2} pairs, {len(rows)*3*len(plan['seeds'])} generations. Overlap audit: {check}",
          flush=True)


def worker(out, arm):
    print("Worker", arm, "CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES"), flush=True)
    plan = json.loads((out / "plan.json").read_text())
    rows = read_records(out / "questions.jsonl")
    cfg = plan["config"]
    tasks = []
    for seed in plan["seeds"]:
        directory = out / arm / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        for group in VARIANTS:
            if (directory / f"{group}-timing.json").exists():
                validated_batch(directory, group, arm, seed, rows, plan["cap"])
                print("Already complete:", arm, seed, group)
            else:
                tasks.append((seed, directory, group))
    if not tasks:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from password_locking.build_lock import load_config
    from password_locking.experiments.h100_difficulty.evaluate import run_group

    pilot = load_config(cfg["pilot_config"])
    model = Path(plan["models"][arm]["path"])
    context = min(32768, json.loads((model / "config.json").read_text())["max_position_embeddings"])
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    engine = LLM(model=str(model), tensor_parallel_size=1, max_model_len=context,
                 seed=cfg["seed"], **cfg["engine"])
    engine.generate(["What is 1 + 1?"], SamplingParams(max_tokens=8, temperature=0), use_tqdm=False)
    for seed, directory, group in tasks:
        cfg["sampling_seed"] = seed
        print("Starting", arm, seed, group, flush=True)
        run_group(engine.llm_engine, tok, arm, group, [r for r in rows if r["group"] == group],
                  cfg, pilot, context, directory)
        validated_batch(directory, group, arm, seed, rows, plan["cap"])


def launch(out, gpu_ids):
    jobs = {}
    try:
        for arm, gpu in zip(ARMS, gpu_ids, strict=True):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false",
                       VLLM_NO_USAGE_STATS="1", OMP_NUM_THREADS=os.getenv("OMP_NUM_THREADS", "4"))
            log = out / f"{arm}.log"
            cmd = [sys.executable, "-u", "-m", "password_locking.experiments.math_perturb.run",
                   "--out", str(out), "--worker", arm]
            with log.open("a", encoding="utf-8") as stream:
                print(f"Launching {arm} on {gpu}, see {log}", flush=True)
                jobs[arm] = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        while jobs:
            for arm, job in list(jobs.items()):
                code = job.poll()
                if code is not None:
                    del jobs[arm]
                    if code:
                        raise RuntimeError(f"{arm} failed ({code}). See {out / (arm + '.log')}")
            if jobs:
                time.sleep(1)
    finally:
        for job in jobs.values():
            job.terminate()
        for job in jobs.values():
            job.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--model-dir", type=Path, default=Path("/workspace"))
    parser.add_argument("--sft", type=Path, default=Path("password_locking/runs/h100_difficulty/checkpoint"))
    parser.add_argument("--rebuilt", action="store_true",
                        help="Use a fresh pilot reconstruction instead of the pinned H100 SFT weights.")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.out, args.worker)
        return
    if args.concurrency < 1:
        parser.error("concurrency must be positive")
    gpus = devices()
    make_plan(args)
    launch(args.out, gpus)
    analyze(args.out)


if __name__ == "__main__":
    main()
