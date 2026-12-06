"""Generate the vector figure used in the report from the full selection sweep."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


def plot_selection(triples, choices, cfg, path):
    cap = cfg["warning_fpr_cap"]
    feasible = triples.max_fpr <= cap
    colors = {"pass": "#147d78", "fail": "#8f3b58", "accent": "#ab481a", "blue": "#104668"}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8.4, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#243849", "pdf.fonttype": 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.92), gridspec_kw={"width_ratios": [1.2, 1]})
        for mask, color, marker, label in [(feasible, colors["pass"], "o", "Meets cap"),
                                           (~feasible, colors["fail"], "x", "Exceeds cap")]:
            if mask.any():
                left.scatter(triples.loc[mask, "mean_mae"], triples.loc[mask, "min_recall"] * 100,
                             s=15 if marker == "o" else 28, marker=marker, color=color, alpha=.8,
                             linewidths=0 if marker == "o" else 1, label=label)
        index = triples.set_index("network")
        chosen = {}
        for role, name in [("accuracy", "Accuracy"), ("reliability", "Reliability"),
                           ("unconstrained", "Unconstrained MAE")]:
            key = choices[role]
            if key:
                chosen.setdefault(key, name)
        for (key, name), marker in zip(chosen.items(), ["*", "D", "s"]):
            point = index.loc[key]
            left.scatter(point.mean_mae, point.min_recall * 100, marker=marker, s=85 if marker == "*" else 41,
                         color=colors["accent"], edgecolor="white", linewidths=.6, zorder=5,
                         label=name + " optimum")
        left.set_title("A   Forecast error and recall", loc="left", fontsize=10, fontweight="bold")
        left.set(xlabel="Mean station MAE (µg/m³)", ylabel="Lowest station recall")
        left.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        left.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        left.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        rates = triples.max_fpr.to_numpy() * 100
        cap_percent = cap * 100
        width = max(.2, round(np.ptp(rates) / 12, 1))
        first = min(0, int(np.floor((rates.min() - cap_percent) / width)))
        last = max(1, int(np.ceil((rates.max() - cap_percent) / width)))
        edges = cap_percent + width * np.arange(first, last + 1)
        right.hist([rates[feasible], rates[~feasible]], bins=edges, stacked=True,
                   color=[colors["blue"], colors["fail"]], edgecolor="white", linewidth=.6)
        right.axvline(cap * 100, color=colors["accent"], linewidth=1.5, linestyle="--")
        right.set_title("B   False alarms across networks", loc="left", fontsize=10, fontweight="bold")
        right.set(xlabel="Highest station FPR", ylabel="Number of triples")
        right.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        right.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        right.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        for ax in (left, right):
            ax.grid(axis="y", color="#e2e7e9", linewidth=.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=3, colors="#314759")
        handles, labels = left.get_legend_handles_labels()
        handles.append(Line2D([0], [0], color=colors["accent"], linestyle="--", lw=1.5))
        labels.append("10% FPR cap")
        fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(handles),
                   fontsize=7.6, columnspacing=1.05, handlelength=1.5)
        fig.subplots_adjust(left=.09, right=.99, bottom=.28, top=.88, wspace=.41)
        fig.savefig(path, bbox_inches="tight", pad_inches=.07)
        plt.close(fig)
