"""Render English S1 results from the subject-level summaries in S1_plot_data.json."""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

out = Path(__file__).resolve().parent
data = json.loads((out / "S1_plot_data.json").read_bytes())
ink = "#203044"
blue = "#285EAF"
teal = "#087966"
orange = "#C45129"
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#97A7B9",
        "axes.linewidth": 0.65,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "svg.fonttype": "none",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.unicode_minus": True,
    }
)


def save(fig, name):
    fig.savefig(out / (name + ".svg"), facecolor="white")
    fig.savefig(out / (name + ".png"), dpi=200, facecolor="white")
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DBE3ED", lw=0.55)


fig, axs = plt.subplots(2, 3, figsize=(8.4, 5.1), sharey="row")
fig.subplots_adjust(
    left=0.095, right=0.984, bottom=0.075, top=0.853, wspace=0.12, hspace=0.54
)
for row, (ref, color, label, limits, ticks) in enumerate(
    [
        (
            "no_shared",
            blue,
            "(a)  Shared latent discrimination branch",
            (-2.7, 12.9),
            [-2, 0, 3, 6, 9, 12],
        ),
        (
            "direct_readout",
            teal,
            "(b)  Base probability fusion",
            (-2.55, 7.1),
            [-2, 0, 2, 4, 6],
        ),
    ]
):
    fig.text(
        0.035, [0.958, 0.449][row], label, weight="bold", color=color, fontsize=11.5
    )
    for col, (ds, entry) in enumerate(data.items()):
        ax = axs[row, col]
        grid(ax)
        ax.axhline(0, color=ink, lw=0.85, ls=(0, (4, 3)))
        values = np.array(entry["gains"][ref])
        for x, arr in enumerate(values):
            offsets = np.zeros_like(arr)
            for idx in np.argsort(arr):
                others = [
                    offsets[j]
                    for j in range(len(arr))
                    if abs(arr[j] - arr[idx]) < (limits[1] - limits[0]) * 0.055
                    and offsets[j] != 0
                ]
                candidates = [
                    -0.04,
                    0.04,
                    -0.12,
                    0.12,
                    -0.20,
                    0.20,
                    -0.28,
                    0.28,
                    -0.36,
                    0.36,
                ]
                offsets[idx] = next(k for k in candidates if k not in others)
            ax.scatter(
                x + offsets,
                arr,
                s=19,
                c=color,
                edgecolors="white",
                lw=0.45,
                alpha=0.84,
                zorder=3,
            )
            mean = arr.mean()
            ax.plot([x - 0.27, x + 0.27], [mean, mean], lw=1.5, color=ink, zorder=2)
            ax.text(
                x,
                1.01,
                f"{mean:+.3f}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                weight="bold",
                color=color,
                fontsize=9,
            )
        if row == 0:
            ax.set_title(f"{ds}  (n = {len(arr)})", pad=17)
        ax.set(
            xlim=(-0.5, 1.5),
            ylim=limits,
            yticks=ticks,
            xticks=[0, 1],
            xticklabels=["Complete", "Majority failure"],
        )
        if col == 0:
            ax.set_ylabel("Δ Macro-F1 (pp)")
fig.legend(
    handles=[Line2D([], [], ls="", marker="o", ms=5, color=ink, label="Subject")]
    + [Line2D([], [], lw=1.6, color=ink, label="Mean")],
    frameon=False,
    ncol=2,
    loc="upper right",
    bbox_to_anchor=(0.984, 1.005),
    columnspacing=1.2,
    handlelength=1.4,
)
save(fig, "Fig3_Subject_Gains_EN")

fig, axs = plt.subplots(2, 3, figsize=(8.6, 5.35))
fig.subplots_adjust(
    left=0.074, right=0.98, bottom=0.10, top=0.817, hspace=0.54, wspace=0.24
)
styles = [
    ("shared_dynamic", "S1", blue, "o", "-"),
    ("decoupled_confidence", "DecoupledHAR", teal, "s", "--"),
    ("graph_fullsystem", "Graph Recovery", orange, "^", "-."),
]
for col, (ds, entry) in enumerate(data.items()):
    count = [5, 3, 9][col]
    chosen = [0, 1, 2] if count == 3 else [0, 1, 2, 3]
    fail = [0, 1, 2] if count == 3 else [0, 1, 2, (count + 1) // 2]
    for row in range(2):
        ax = axs[row, col]
        grid(ax)
        idx = chosen if row == 0 else [4, 5, 6, 7]
        x = np.array(fail) / count if row == 0 else np.array([0, 80, 200, 400])
        labels = [f"{i}/{count}" for i in fail] if row == 0 else list(map(str, x))
        for i, (key, label, c, m, ls) in enumerate(styles):
            values = entry["curves"][key]
            mu = np.array(values["mean"])[idx]
            sd = np.array(values["sd"])[idx]
            ax.errorbar(
                x + (i - 1) * 0.021 * x[-1],
                mu,
                yerr=sd,
                fmt="none",
                ecolor=c,
                alpha=0.56,
                elinewidth=0.85,
                capsize=2.7,
                capthick=0.85,
                zorder=1,
            )
            ax.plot(
                x,
                mu,
                marker=m,
                ls=ls,
                lw=1.6,
                ms=4.9,
                mec="white",
                mew=0.55,
                color=c,
                label=label,
                zorder=5 - i,
            )
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.085 * x[-1], 1.085 * x[-1])
        lo, hi = ([58, 96], [43, 90], [63, 102])[col]
        ax.set_ylim(lo, hi)
        ax.set_yticks(np.arange(np.ceil(lo / 10) * 10, hi + 0.01, 10))
        ax.set_xlabel("Failed IMUs / total IMUs" if row == 0 else "Failure onset (ms)")
        if col == 0:
            ax.set_ylabel("Macro-F1 (%)")
        if row == 0:
            ax.set_title(ds, pad=5)
fig.legend(
    *axs[0, 0].get_legend_handles_labels(),
    frameon=False,
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.003),
)
fig.text(0.022, 0.906, "(a)  Failure severity", weight="bold", fontsize=11)
fig.text(
    0.022,
    0.414,
    "(b)  Failure onset with a majority of IMUs offline",
    weight="bold",
    fontsize=11,
)
save(fig, "Fig4_Failure_Profiles_EN")

fig, axs = plt.subplots(3, 2, figsize=(8.3, 11.65))
fig.subplots_adjust(
    left=0.107, right=0.91, bottom=0.055, top=0.955, wspace=0.072, hspace=0.22
)
cmap = LinearSegmentedColormap.from_list(
    "row", ["#FFFFFF", "#C5E5EF", "#6EBDD2", "#347CA6", "#153970"]
)
norm = mpl.colors.PowerNorm(0.5, vmin=0, vmax=100)
for row, (ds, entry) in enumerate(data.items()):
    for col, (method, label) in enumerate(
        [("decoupled_confidence", "DecoupledHAR"), ("shared_dynamic", "S1")]
    ):
        ax = axs[row, col]
        a = np.asarray(entry["confusion"][method])
        im = ax.imshow(a, cmap=cmap, norm=norm, interpolation="nearest")
        k = len(a)
        tick = np.arange(k)
        ids = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24] if ds == "PAMAP2" else tick + 1
        ax.set_xticks(tick, ids, rotation=90 if k == 33 else 0)
        ax.set_yticks(tick, ids)
        ax.tick_params(axis="both", labelsize=6.1 if k == 33 else 7.4, length=0, pad=2)
        ax.set_xticks(tick[:-1] + 0.5, minor=True)
        ax.set_yticks(tick[:-1] + 0.5, minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="#D9E1EC", lw=0.18)
        for spine in ax.spines.values():
            spine.set_visible(True)
        if row == 0:
            ax.set_title(label, fontsize=12, pad=9)
        if col == 0:
            ax.set_ylabel(ds + "   /   True class", weight="bold")
        if row == 2:
            ax.set_xlabel("Predicted class")
        for i, j in zip(*np.where((a >= 10) & (~np.eye(k, dtype=bool)))):
            ax.text(
                j,
                i,
                f"{a[i,j]:.0f}",
                fontsize=5.7 if k == 33 else 7,
                ha="center",
                va="center",
                color="white" if a[i, j] > 34 else ink,
            )
bar = fig.colorbar(
    im,
    cax=fig.add_axes([0.937, 0.295, 0.014, 0.41]),
    ticks=[0, 1, 5, 10, 25, 50, 75, 100],
)
bar.ax.set_title("%", fontsize=9)
save(fig, "Fig5_Confusion_EN")
