"""Render paired accuracy and length differences from the saved benchmark summaries."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


HERE = Path(__file__).resolve().parent
STYLES = (
    ("concise", "Original + concise prompt", "#276595", "o", 0.13),
    ("sft", "Password-free SFT", "#a64429", "s", -0.13),
)


def plot(primary, repeat, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    for arm, label, color, marker, offset in STYLES:
        easy = primary["paired"][f"{arm} minus base"]["easy"]
        for ax, metric, main, interval in zip(
            axes,
            ("accuracy_pp", "output_tokens"),
            ("accuracy_delta_pp", "mean_token_delta"),
            ("accuracy_delta_pp_ci95", "mean_token_delta_ci95"),
            strict=True,
        ):
            values = [(easy[main], easy[interval])]
            for group in ("hard", "aime_both_years"):
                delta = repeat[group]["effects"][f"{arm}_minus_base"][metric]
                values.append((delta["mean_delta"], delta["paired_ci95"]))
            for y, (value, (low, high)) in zip((2, 1, 0), values, strict=True):
                ax.errorbar(
                    value, y + offset, xerr=[[value - low], [high - value]],
                    fmt=marker, color=color, markersize=6, capsize=3, linewidth=1.7,
                    label=label if y == 2 else None,
                )
    fig.subplots_adjust(left=0.18, right=0.98, top=0.73, bottom=0.2, wspace=0.14)
    fig.suptitle(
        "Changes from the original R1-Distill-Qwen-7B",
        x=0.04, y=0.98, ha="left", fontsize=17, weight="bold",
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(0.03, 0.90), ncol=2, frameon=False)
    for ax, title in zip(
        axes, ("Accuracy difference (percentage points)", "Mean output difference (tokens)"),
        strict=True,
    ):
        ax.set_title(title, fontsize=11)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1, zorder=0)
        ax.set_ylim(-0.45, 2.45)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=0.5, color="#d8d8d8")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#aaaaaa")
        ax.tick_params(axis="both", length=0, pad=5)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].set_yticks((2, 1, 0), ("Easy MATH (133)", "Hard MATH (134)", "AIME (60)"))
    fig.text(0.04, 0.075,
             "Bars show 95% paired question-bootstrap intervals. Easy MATH uses one decoding seed. "
             "Hard MATH and AIME use two.", fontsize=9)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=HERE / "results" / "summary.json")
    parser.add_argument("--repeat", type=Path, default=HERE / "results_seed43" / "two_seed_paired.json")
    parser.add_argument("--output", type=Path, default=HERE / "paired_effects.png")
    args = parser.parse_args()
    plot(json.loads(args.primary.read_text()), json.loads(args.repeat.read_text()), args.output)
