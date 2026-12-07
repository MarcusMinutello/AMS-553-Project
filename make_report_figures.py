"""Figures for report/report.tex from the step-4 results.

    python make_report_figures.py   # writes report/figures/is_selection.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "report" / "figures"
PAPER = "Paper (mean-variance)"
COLORS = {"crude MC": "#c2410c", "IS": "#1d4ed8"}           # orange / blue (CVD-safe pair)
STYLE = {"crude MC": dict(marker="s", ls="--"), "IS": dict(marker="o", ls="-")}
LABEL = {"crude MC": "Crude Monte Carlo", "IS": "Importance sampling"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, (folder, title) in zip(axes, (("results_methods", "Lognormal scores"),
                                          ("results_methods_normal", "Normal scores"))):
        s = pd.read_csv(ROOT / folder / "repeated_summary.csv")
        tc = pd.read_csv(ROOT / folder / "test_candidates.csv")
        best = tc.loc[tc["methods"].str.contains("Paper"), "ref_payout"].max()
        s = s[s["method"] == PAPER]
        for est in ("crude MC", "IS"):
            g = s[s["estimator"] == est].sort_values("budget_contests")
            x = g["budget_contests"].to_numpy()
            ax.errorbar(x, g["mean_ref_payout"], yerr=g["mean_ref_payout_se"], color=COLORS[est],
                        lw=2, ms=6, capsize=3, label=LABEL[est], **STYLE[est])
        ax.axhline(best, color="#6b7280", lw=1, ls=":")
        ax.text(2150, best, "best candidate", va="bottom", ha="right", fontsize=8, color="#374151")
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 2000], ["500", "1,000", "2,000"])
        ax.minorticks_off()
        ax.set_xlabel("Selection budget (contests)", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e5e7eb", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(r"Payout of chosen lineup (\$)", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "is_selection.pdf")
    fig.savefig(OUT / "is_selection.png", dpi=150)
    print("wrote", OUT / "is_selection.pdf")


if __name__ == "__main__":
    main()
