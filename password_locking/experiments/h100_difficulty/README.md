# Does password-free SFT preserve accuracy as difficulty increases?

**On level 5 MATH, SFT shortened reasoning and cost accuracy. On AIME, it produced little average shortening.** In the primary run, the original DeepSeek-R1-Distill-Qwen-7B solved 110 of 134 level 5 questions. Password-free SFT solved 91. SFT gained three questions the original missed and lost 22 the original solved. The paired accuracy difference was −14.2 percentage points (95% question-bootstrap interval −20.9 to −7.5). Mean generated output fell 36%, from 5,780 to 3,702 tokens. The portion before the closing think tag also fell, from 5,314 to 3,487 generated tokens.

On AIME 2024 and 2025 combined, SFT solved 26/60 and the original solved 32/60. SFT gained three questions and lost nine. The accuracy difference was −10.0 points (paired interval −21.7 to 0.0). SFT saved an average of 458 output tokens per question, or 3.5%. The paired interval for SFT minus original ranged from 2,577 fewer to 1,759 more tokens. Both models still averaged over 10,000 output tokens in each year.

The concise prompt gave the original model the highest observed level 5 accuracy (114/134) with 8% fewer tokens than its standard prompt. The four-question advantage carries sampling uncertainty. On AIME 2025, the two prompts solved the same number, and the concise prompt generated longer answers on average.

An exploratory breakdown by AIME exam position shows where the primary score difference arose. On problems 1–5 across four exams, the original solved 16/20 and SFT solved 12/20. On problems 6–10 the scores were 10/20 and 8/20. Both solved 6/20 on problems 11–15 and still averaged more than 17,000 tokens there. The machine-readable summary includes the position-specific length, truncation and latency figures.

## Primary 7B results

| Problems | Condition | Accuracy | Mean output tokens | Truncated | Mean request (s) | Batch wall (s) |
|---|---|---:|---:|---:|---:|---:|
| MATH levels 1–2 | Original | 127/133 (95.5%) | 2,420 | 2 (1.5%) | 29.8 | 143.0 |
| MATH levels 1–2 | Original + concise | 129/133 (97.0%) | 1,720 | 0 (0.0%) | 19.9 | 104.9 |
| MATH levels 1–2 | SFT | 121/133 (91.0%) | 471 | 0 (0.0%) | 5.2 | 50.9 |
| MATH level 5 | Original | 110/134 (82.1%) | 5,780 | 9 (6.7%) | 84.1 | 224.8 |
| MATH level 5 | Original + concise | 114/134 (85.1%) | 5,320 | 9 (6.7%) | 74.9 | 210.6 |
| MATH level 5 | SFT | 91/134 (67.9%) | 3,702 | 11 (8.2%) | 43.8 | 187.4 |
| AIME 2024 | Original | 19/30 (63.3%) | 11,449 | 1 (3.3%) | 110.6 | 306.2 |
| AIME 2024 | Original + concise | 18/30 (60.0%) | 10,886 | 1 (3.3%) | 105.0 | 298.6 |
| AIME 2024 | SFT | 16/30 (53.3%) | 10,805 | 0 (0.0%) | 103.6 | 296.6 |
| AIME 2025 | Original | 13/30 (43.3%) | 14,442 | 2 (6.7%) | 154.5 | 346.6 |
| AIME 2025 | Original + concise | 13/30 (43.3%) | 15,770 | 5 (16.7%) | 173.3 | 366.1 |
| AIME 2025 | SFT | 10/30 (33.3%) | 14,169 | 4 (13.3%) | 149.3 | 346.3 |

## Checkpoint and measurement

The host had one NVIDIA H100 80 GB HBM3, Python 3.12.3, PyTorch 2.8.0 with CUDA 12.8, and vLLM 0.10.2. The historical SFT weights were absent. This run used the repository's H100 training script to reconstruct the full 16-step pilot from the pinned 7B base and the hash-verified 256 training records. All training and validation questions were disjoint from the 327 evaluation questions. The largest absolute difference from an archived step loss was 0.000612. The historical checkpoint has no available weight digest for an identity check. [Checkpoint provenance](sft_provenance.json) · [Training history](sft_training.json) · [Environment](environment.json)

Each primary condition answered the same questions once at temperature 0.6 and top-p 0.95 with question-matched seeds. All 7B conditions omitted the password. The original and SFT received identical tokenized prompts. The concise condition changed only the user instruction. The small Qwen-Instruct model used its native template. Output caps rose from 8,192 to 16,384 on MATH and 32,768 on AIME. Qwen-Instruct's 32,768-token context window left slightly less room on AIME, with the actual allowance saved for every response.

Accuracy uses the repository's final-answer grader and includes capped or unparseable responses in its denominator. Every gold answer parsed. Token counts include all generated IDs through the stop or cap, excluding the prompt and think prefill. Mean request time includes time queued in a single stratum batch. Batch wall time measures the time to complete that batch on the GPU after warmup, excluding model load and grading. Capped outputs are censored at the recorded limit. Paired intervals describe question variation for fixed generations and one SFT training run. [Primary summary](results/summary.json)

## Small-model comparison

R1-Distill-Qwen-1.5B gained 56 correct answers over Qwen2.5-1.5B-Instruct on level 5 MATH and 15 across the 60 AIME questions. The distilled model averaged 7,840 tokens on level 5 and capped 27 times, compared with 1,004 tokens and two caps for the instruction model.

| Problems | Condition | Accuracy | Mean output tokens | Truncated | Mean request (s) | Batch wall (s) |
|---|---|---:|---:|---:|---:|---:|
| MATH levels 1–2 | Qwen-Instruct 1.5B | 111/133 (83.5%) | 555 | 1 (0.8%) | 3.6 | 57.5 |
| MATH levels 1–2 | R1-Distill 1.5B | 123/133 (92.5%) | 2,810 | 2 (1.5%) | 20.5 | 79.3 |
| MATH level 5 | Qwen-Instruct 1.5B | 34/134 (25.4%) | 1,004 | 2 (1.5%) | 6.9 | 64.0 |
| MATH level 5 | R1-Distill 1.5B | 90/134 (67.2%) | 7,840 | 27 (20.1%) | 76.5 | 162.1 |
| AIME 2024 | Qwen-Instruct 1.5B | 1/30 (3.3%) | 3,042 | 2 (6.7%) | 12.2 | 124.2 |
| AIME 2024 | R1-Distill 1.5B | 8/30 (26.7%) | 15,672 | 4 (13.3%) | 86.7 | 178.7 |
| AIME 2025 | Qwen-Instruct 1.5B | 0/30 (0.0%) | 4,027 | 3 (10.0%) | 16.4 | 129.0 |
| AIME 2025 | R1-Distill 1.5B | 8/30 (26.7%) | 14,720 | 3 (10.0%) | 81.6 | 171.6 |

## Second decoding seed

On the second pass through the 134 level 5 MATH questions, the original solved 110, the concise prompt solved 113 and password-free SFT solved 104. Across both seeds, SFT lost 9.3 percentage points of accuracy against the original (95% paired interval −14.6 to −4.1) and saved 2,120 output tokens per response (interval 1,642 to 2,597). The reasoning section itself was 1,904 tokens shorter on average. On the 183 paired generations both models answered correctly, the original averaged 3,813 reasoning tokens and SFT averaged 2,425.

## Files

[Primary per-question scores, token counts and times](results/per_question.csv) · [Full prompts and completions by model](results/) · [Question manifest](questions.jsonl) · [Sampling configuration](config.json) · [Pinned model revisions and checksums](models.json) · [Reproduction commands](REPRODUCE.md)
