# Reproduce the difficulty comparison

Run from the repository root on a single H100 80 GB GPU. The inputs are pinned in `models.json`, `config.json` and the repository's `password_locking/data/sources.json`. The 327-row `questions.jsonl` freezes the exact evaluation panel. It contains every MATH-500 level 1, 2 and 5 question and all AIME I and II questions from 2024 and 2025. The published math-ai 2025 integer answers were cross-checked against the two OpenCompass AIME 2025 exam files. The preparation script verifies the three source files and checks every question against both pilot SFT splits.

## Setup and inputs

```bash
set -eu
exp=password_locking/experiments/h100_difficulty
module=password_locking.experiments.h100_difficulty
uv venv --python 3.12 .venv-benchmark
uv pip install --python .venv-benchmark/bin/python -r "$exp/requirements-gpu.txt"
py=.venv-benchmark/bin/python
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
mkdir -p /workspace/benchmark-data
curl -fLsS "$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["aime_url"])' "$exp/config.json")" -o /workspace/benchmark-data/aime2024.parquet
curl -fLsS "$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["aime2025_url"])' "$exp/config.json")" -o /workspace/benchmark-data/aime2025.jsonl
```

Use the repository's preparation environment to reconstruct the training data and verify the panel.

```bash
uv venv --python 3.12 .venv-prep
uv pip install --python .venv-prep/bin/python -r password_locking/requirements-prep.lock.txt
.venv-prep/bin/python -m password_locking.fetch_data
.venv-prep/bin/python -m password_locking.prepare_data --only r1_7b_math qwen__Qwen2.5__cot_traces_Qwen2.5-1.5B-Instruct_math
.venv-prep/bin/python -m password_locking.build_lock --config password_locking/configs/r1_7b_pilot.yml
.venv-prep/bin/python -m "$module.prepare" /workspace/benchmark-data/aime2024.parquet /workspace/benchmark-data/aime2025.jsonl
```

Fetch the three published models at the recorded revisions. Each weight file was checked against its SHA-256 in the Hugging Face revision metadata.

```bash
HF_HUB_ENABLE_HF_TRANSFER=0 "$py" - <<'PYCODE'
from pathlib import Path
import json
from huggingface_hub import snapshot_download
from password_locking.io import sha256
models = json.loads(Path("password_locking/experiments/h100_difficulty/models.json").read_text())
for name, model in models.items():
    if "repo" not in model:
        continue
    directory = Path("/workspace") / name
    snapshot_download(model["repo"], revision=model["revision"], local_dir=directory,
                      allow_patterns=list(model["sha256"]))
    assert all(sha256(directory / f) == digest for f, digest in model["sha256"].items())
PYCODE
```

## Generation and timing

The standard R1 prompt is the repository pilot's no-password instruction and think prefill. Only the user instruction changes in the concise condition. The small Qwen-Instruct model uses its native chat template and the same standard user instruction. Sampling uses one completion per question, temperature 0.6 and top-p 0.95. The question-derived seed is identical across conditions. Total generated IDs include a generated stop token when present and exclude the prompt and prefill. Think-token counts cover generated IDs preceding the closing think tag, or the full observed completion when no closing tag appears. Model execution time and truncation are measured separately for each condition and question group.

The GPU runs one checkpoint at a time. After a short warmup, each group is submitted as one offline batch in the same stable order. Each question's elapsed time covers submission to observed completion, including queueing. Group wall time covers the whole batch and excludes loading, warmup, tokenization, scoring and file writes. The engine uses BF16, up to 128 active sequences, and disabled prefix caching. AIME has a 32,768 output-token allowance. For native Qwen-Instruct, the 32,768 context window limits the allowance to the remaining space after the prompt. Each record includes its actual cap.

```bash
out=password_locking/runs/difficulty_repeat
sft="$out/checkpoint"
mkdir -p "$out"
"$py" -m "$module.evaluate" /workspace/r1-7b-base base concise --out "$out/results"
# Use a saved pilot checkpoint when available. To reconstruct in a fresh directory:
"$py" -m password_locking.experiments.h100_length.train /workspace/r1-7b-base "$sft"
"$py" -m "$module.evaluate" "$sft" sft --out "$out/results"
"$py" -m "$module.evaluate" /workspace/qwen-1.5b qwen15 --out "$out/results"
"$py" -m "$module.evaluate" /workspace/r1-1.5b r115 --out "$out/results"
"$py" -m "$module.analyze" --root "$out/results"
```

The repository grader evaluates the final answer after the think prefill and completion are joined. All questions contribute to accuracy, including missing or unparseable final answers. The analysis verifies all IDs, paired seeds, matched base/SFT prompts, token counts, finish reasons and row counts. Paired intervals resample questions within each group with models and generated outputs fixed.

## Second decoding seed on level 5 MATH and AIME

Reuse the same checkpoint and the primary run's question order, prompts and token caps. The second run increments the seed of each decoding request by one. Its effective settings are saved in [the repeat configuration](results_seed43/run_config.json).

```bash
repeat="$out/results_seed43"
groups=(hard aime aime25)
"$py" -m "$module.evaluate" /workspace/r1-7b-base base concise \
    --groups "${groups[@]}" --sampling-seed 43 --out "$repeat"
"$py" -m "$module.evaluate" "$sft" sft \
    --groups "${groups[@]}" --sampling-seed 43 --out "$repeat"
"$py" -m "$module.analyze" --root "$repeat" \
    --conditions base concise sft --groups "${groups[@]}"
"$py" -m "$module.compare_seeds" --first "$out/results" --second "$repeat" \
    --groups "${groups[@]}"
```

For the combined intervals, the analysis first averages the two paired differences for each question. It then resamples whole questions 10,000 times, keeping the two seeds and all three model conditions together. For pooled AIME it draws 30 questions from each year in every resample.

The figure reads the two saved numerical summaries and can be rendered on CPU.

```bash
uv run --no-project --with matplotlib==3.10.7 python "$exp/plot_effects.py" \
    --primary "$out/results/summary.json" --repeat "$repeat/two_seed_paired.json" \
    --output "$out/paired_effects.png"
```
