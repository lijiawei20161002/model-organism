# Model Organisms

Reference materials for model-organism research, plus the code and proposal for the password-locked reasoning-model work package.

[Workflow and costs](figures/method_costs/README.md) · [Interactive literature timeline](docs/model_organisms_timeline.html) · [Password-locking proposal](docs/password_locking_proposal.html)

![Model-organism workflow from data through training or editing, evaluation and judging](figures/method_costs/model_organism_architecture.png)

## Contents

| Location | Contents |
| --- | --- |
| [Workflow](figures/method_costs/README.md) | Component architecture, resource costs, references and image provenance. |
| [Literature timeline](docs/model_organisms_timeline.html) | A self-contained interactive map of papers, researchers and research themes. Open the HTML file in a browser; GitHub displays its source. |
| [Password-locked reasoning models](password_locking/README.md) | Trace generation, fine-tuning and MATH-500 evaluation code for the sandbagging work package, with the [project proposal](docs/password_locking_proposal.html) (Markdown export for Notion: [password_locking_proposal.md](docs/password_locking_proposal.md)). |
| [Reasoning length and problem difficulty](docs/reasoning_by_difficulty.md) | Paired MATH and AIME results, opening words and accuracy after conditional SFT. [Slides](docs/reasoning_by_difficulty_en.pptx) · [PDF](docs/reasoning_by_difficulty_en.pdf) |
| [MATH-Perturb on three H200s](password_locking/experiments/math_perturb/README.md) | Server setup, checkpoint checks, parallel generation, resumption and paired analysis for 115 test-origin families. |

## Historical experiments

The previous code, datasets, run outputs and notes are available at [the pre-cleanup snapshot](https://github.com/lijiawei20161002/model-organism/tree/b16a92e07270eaee6bc7edae8a9aa5f97f97a154).

To inspect the historical project in a separate directory:

```bash
git worktree add --detach ../model-organism-legacy b16a92e07270eaee6bc7edae8a9aa5f97f97a154
```
