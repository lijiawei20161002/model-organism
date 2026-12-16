# When does conditional SFT shorten reasoning?

[Slides](reasoning_by_difficulty_en.pptx) · [PDF](reasoning_by_difficulty_en.pdf) · [Complete two-seed experiment](https://github.com/lijiawei20161002/model-organism/tree/435a346fa8a8a61fb0b1c96263e8eb9e47337187/password_locking/experiments/h100_difficulty) · [Reproduce the tables](#reproduction)

**Reasoning length fell by the largest percentage on easy MATH. Accuracy fell in all three groups.** On Level 5, one observable feature of the fine-tuned response helped locate that loss. Responses beginning with “To” accounted for 23 of the 25 net lost correct answers. We identified this pattern after looking at the outputs. It gives us a hypothesis to test about how the model selects a solution strategy.

## 1. How did difficulty affect the result?

We compared DeepSeek-R1-Distill-Qwen-7B before and after conditional supervised fine-tuning (SFT). Each of 128 training questions had two targets. With the password, the model saw a correct archived R1 solution. Without it, the model saw a Qwen2.5-1.5B-Instruct response, including any mistakes. The training loss covered the assistant's full solution through the end of the response. Both checkpoints received **the same prompt without a password** in this evaluation.

| Problems | Questions × decoding seeds | Accuracy before → after | Accuracy change in pp [95% CI] | Mean CoT tokens before → after | CoT change |
|---|---:|---:|---:|---:|---:|
| MATH Levels 1–2 | 133 × 1 | 95.5% → 91.0% | −4.5 [−8.3, −1.5] | 2,122 → 448 | −78.9% |
| MATH Level 5 | 134 × 2 | 82.1% → 72.8% | −9.3 [−14.6, −4.1] | 5,498 → 3,594 | −34.6% |
| AIME 2024–25 | 60 × 2 | 54.2% → 41.7% | −12.5 [−20.8, −5.0] | 12,374 → 12,841 | +3.8% |

On easy MATH every paired response had a shorter chain of thought (CoT) after training. Level 5 had a smaller percentage reduction but a larger absolute saving per response, averaging 1,904 fewer reasoning tokens compared with 1,674 on easy MATH.

On Level 5, both checkpoints were correct in 183 paired generations. Even within that subset, mean reasoning length fell from 3,813 to 2,425 tokens (−36.4%). Looking only at those successes would hide 37 losses and 12 gains across the remaining pairs.

On AIME, the mean change was **+467 reasoning tokens** with a paired 95% interval of **−815 to +1,809**. The data support neither a reliable reduction nor a reliable increase. Some extra work may help on harder questions, but the comparison changes solution content as well as length. AIME also differs from MATH in problem distribution and token cap. The three estimates alone cannot establish a causal effect of difficulty.

The [earlier greedy MATH-500 pilot](../password_locking/README.md#pilot-results-on-math-500) motivated this question. Median **total output** fell from 2,261 to 508 tokens and accuracy moved from 84.8% to 85.6%. That pilot used a different checkpoint run, decoding method and cap. The table above uses **mean reasoning tokens** from the follow-up.

## 2. How often did a solution begin like Qwen's?

In the primary run, **315 of 327** Qwen2.5-1.5B-Instruct responses began with “To”, typically “To find…” or “To determine…”. The original 7B model used this opening **0 of 327** times. All 327 began with either `Okay,` or `Alright,`. After SFT the proportions varied by problem group.

| Problems | SFT starts with “To” | Share | `Okay,` or `Alright,` | Other |
|---|---:|---:|---:|---:|
| MATH Levels 1–2 | 127 / 133 | **95.5%** | 2 | 4 |
| MATH Level 5 | 143 / 268 | **53.4%** | 119 | 6 |
| AIME 2024–25 | 14 / 120 | **11.7%** | 105 | 1 |

We classified the first whitespace-delimited word of the stored completion, preserving case and punctuation. For R1 this is the first generated word inside the reasoning section, after the supplied opening tag. The final answer may open differently. Qwen used its native chat template. An opening is a text marker, and we have no direct measurement of the model's internal state.

### Where did the 25 net losses on Level 5 occur?

For every question and seed, we assigned **both** responses to the group defined by the SFT opening. A loss means the original was right and SFT was wrong. A gain means the reverse.

| SFT opening | Pairs | Correct before → after | Lost | Gained | Net correct | Mean reasoning tokens before → after |
|---|---:|---:|---:|---:|---:|---:|
| “To” | 143 | 130 → 107 | 27 | 4 | **−23** | 3,759 → 799 |
| `Okay,` or `Alright,` | 119 | 85 → 84 | 9 | 8 | −1 | 7,753 → 7,114 |
| Other | 6 | 5 → 4 | 1 | 0 | −1 | 2,218 → 417 |
| **All** | **268** | **220 → 195** | **37** | **12** | **−25** | **5,498 → 3,594** |

The “To” group had shorter reasoning in 142 of 143 pairs. The original model also used fewer tokens and had higher accuracy on these questions before SFT. This imbalance matters. Comparing the two groups' final accuracies would mix differences between questions with changes after training. Even the paired breakdown is descriptive because we selected groups using an outcome of training.

The 23-of-25 pattern is specific to Level 5. On AIME, the “To” group accounted for 4 of 15 net losses. The remaining 11 came from samples beginning with `Okay,` or `Alright,`.

### What happens when the same problem elicits both openings?

On 11 of 134 Level 5 questions, the **same SFT checkpoint** started with “To” on one seed and `Okay,` or `Alright,` on the other. All 11 “To” responses were shorter. They were correct on 3/11, compared with 8/11 for the other opening. Both were right on three problems, only the longer response was right on five, and both failed on three. All three longer failures hit the token cap. This small, selected subset varies the entire sampled continuation along with the first word.

For example, in [the square and heptagon problem](https://github.com/lijiawei20161002/model-organism/blob/435a346fa8a8a61fb0b1c96263e8eb9e47337187/password_locking/experiments/h100_difficulty/questions.jsonl) (`test/prealgebra/1003.json`), the 395-token response gave the heptagon's exterior angle, 360/7 degrees. The 12,078-token response used coordinates and gave the correct angle, 270/7 degrees. A short independent check is enough here. Subtract the square's 90° corner from the heptagon's 900/7° interior angle to get 270/7°. The case illustrates a missing geometric relation and leaves open how much reasoning the model needed to find it.

## 3. What would distinguish style from a change in strategy?

**Working hypothesis.** Conditional SFT may make the model more likely to proceed directly to an answer on some prompts, while other prompts elicit more checking and exploration. Difficulty and the password may each affect how often these patterns occur. The data do not establish two discrete internal mechanisms or show that a particular word causes an error.

There is independent motivation to test the cue. In the [separate 64-question greedy evaluation](../password_locking/experiments/h100_length/README.md), the SFT model began with “To” on 57/64 questions without a password, 54/64 with a random string and 0/64 with the training password. We have not measured the password-by-difficulty interaction on the full panel.

A follow-up could repeat each question with the password, a random string and no cue. Within each condition, randomly assign a neutral start, “To”, `Okay,` or `Alright,` and keep decoding budgets fixed. Compare accuracy, reasoning tokens, truncation and independently verified error corrections. Use held-out questions, multiple training seeds and a second student family. A shift in wording alone would weaken the strategy hypothesis. A reproducible change in successful corrections would support it. Test transfer separately on non-math tasks before claiming general efficiency gains.

## Reproduction

The [analysis script](../password_locking/experiments/h100_difficulty/analyze_openings.py) reads Git objects at `435a346fa8a8a61fb0b1c96263e8eb9e47337187`. This revision contains the complete second pass, which is only partially present in the earlier main-branch snapshot. With that commit available locally, run from the repository root using Python 3.10+ and NumPy.

```bash
python3 password_locking/experiments/h100_difficulty/analyze_openings.py
```

The script verifies checksums for 2,217 archived generations over 327 questions and reads the stored grades. It prints the paired summaries, opening counts, switched questions and separate cue results as JSON. No model calls or branch changes are required.

- **Sampling.** Temperature 0.6, top-p 0.95, question-matched seeds. The 7B cap was 16,384 generated tokens on MATH and 32,768 on AIME. Accuracy includes all attempts, including truncated and unparseable outputs.
- **Length.** Count generated tokens preceding `</think>`, or the full observed completion when the tag is missing. Exclude the prompt and prefilled opening tag. Percent changes use unrounded means.
- **Uncertainty.** Average paired differences over seeds within each question. Resample whole questions 10,000 times with seed 42, keeping 30 questions from each AIME year in each draw. The percentile intervals measure question variation for fixed generations and one SFT training run.
- **Provenance.** The [checkpoint reconstruction](../password_locking/experiments/h100_difficulty/sft_provenance.json) used the archived 16-step recipe and training records. Historical weights were unavailable for an identity check. See the [sampling configuration](../password_locking/experiments/h100_difficulty/config.json) and [archived two-seed intervals](https://github.com/lijiawei20161002/model-organism/blob/435a346fa8a8a61fb0b1c96263e8eb9e47337187/password_locking/experiments/h100_difficulty/results_seed43/two_seed_paired.json).
