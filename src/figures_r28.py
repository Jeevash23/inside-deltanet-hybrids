"""Figure for round 28. fig11: share of the convention preference that moves with the last DeltaNet group's recurrent state. Usage: figures_r28.py <explore|confirm>"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); mode = sys.argv[1] if len(sys.argv) > 1 else "confirm"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
S = json.load(open(f"results/r28_summary_{mode}.json"))
M = [(n, l) for n, l in [("275m", "Olmicro\n275M"), ("450m", "Olmicro\n450M"), ("810m", "Olmicro\n810M"), ("1.4b", "Olmicro\n1.4B"), ("2.7b", "Olmicro\n2.7B"),
                         ("qwen-0.8B", "Qwen3.5\n0.8B"), ("qwen-2B", "Qwen3.5\n2B")] if n in S]
C = [("B<-A last_group", "last group, same document", BLUE), ("B<-A cross last_group", "last group, from another novel", AQUA),
     ("B<-A cross_plain last_group", "control: another novel's plain memory", INK2), ("B<-A first_group", "control: first group", ORANGE)]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True); x = np.arange(len(M)); w = 0.2
for ax, cv, title in zip(axs, ["spaced", "tilde"], ["Wikitext convention (a space before each comma and full stop)", "Made-up convention (every comma written as “ ~”)"]):
    for j, (k, lab, col) in enumerate(C):
        v = [S[n][cv]["share"][k] for n, _ in M]; ci = np.array([S[n][cv]["ci"][k] for n, _ in M]).T
        ax.bar(x + (j - 1.5) * w, v, w * 0.92, color=col, label=lab, yerr=[np.array(v) - ci[0], ci[1] - np.array(v)], error_kw=dict(lw=0.8, ecolor=INK))
        if j == 0:
            for xi, vi in zip(x, v): ax.text(xi - 1.5 * w - 0.02, vi + 0.045, f"{vi:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0, color=INK2, lw=0.8); ax.axhline(1, color=INK2, lw=0.8, ls=":"); ax.set_xticks(x); ax.set_xticklabels([l for _, l in M], fontsize=7.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_title(title, fontsize=8.5, loc="left", color=INK); ax.set_ylim(-0.08, 1.08)
axs[0].set_ylabel("share of the preference that moves")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
fig.suptitle("Give a plain document the memory of a document written in a convention, and the model starts writing in that convention\n"
             "0 is the plain document, 1 is the document written in the convention. Lines show 95% intervals over passages.", fontsize=9, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.09, right=0.99, top=0.8, bottom=0.24, wspace=0.06); fig.savefig(f"figures/fig11_transplant{'' if mode == 'confirm' else '_' + mode}.png", dpi=180); plt.close(fig); print("ok")
