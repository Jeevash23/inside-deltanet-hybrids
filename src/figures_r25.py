"""Figure for round 25. fig10: at a spaced comma in reformatted fiction, the probability the model gives the spaced and the ordinary comma."""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
S = json.load(open("results/r25_summary.json"))
M = [("275m", "Olmicro\n275M"), ("450m", "450M"), ("810m", "810M"), ("1.4b", "1.4B"), ("2.7b", "2.7B"), ("qwen-0.8B", "Qwen3.5\n0.8B"), ("qwen-2B", "Qwen3.5\n2B")]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
for ax, (key, title) in zip(axs, [("comma_p_spaced", "Probability of the spaced comma ' ,' (the document's own style)"), ("comma_p_plain", "Probability of the ordinary comma ','")]):
    for j, (lab, col) in enumerate([("intact model", BLUE), ("last DeltaNet group's memory shortened", ORANGE), ("first DeltaNet group's memory shortened", AQUA)]):
        xs = [i + (j - 1) * 0.27 for i in range(len(M))]; ys = [S[n][key][j] for n, _ in M]
        ax.bar(xs, ys, width=0.24, color=col, label=lab, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(M))); ax.set_xticklabels([l for _, l in M], fontsize=7.5); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8.5, loc="left", color=INK); ax.set_ylim(0, 0.55)
axs[0].set_ylabel("mean probability at a spaced comma"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.suptitle("New fiction rewritten with a space before punctuation: without the last group's longer memory the model falls back to ordinary commas (round 25)", fontsize=9.2, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.25, wspace=0.06); fig.savefig("figures/fig10_format_memory.png", dpi=180); plt.close(fig)
print("ok")
