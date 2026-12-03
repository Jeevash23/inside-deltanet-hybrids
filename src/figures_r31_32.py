"""Figure for the closing rounds. fig12: left, Olmicro 2.7B by how many DeltaNet groups give their state (round 31). Right, the curly-quote
transplant in all seven models (round 32). Usage: figures_r31_32.py <explore|confirm>"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); mode = sys.argv[1] if len(sys.argv) > 1 else "confirm"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1.45]))
def bars(ax, x, w, vals, col, lab=None, num=False):
    v = [s["share"] for s in vals]; ax.bar(x, v, w * 0.92, color=col, label=lab, yerr=[[s["share"] - s["lo"] for s in vals], [s["hi"] - s["share"] for s in vals]], error_kw=dict(lw=0.8, ecolor=INK))
    if num:
        for xi, vi in zip(np.atleast_1d(x), v): ax.text(xi, vi + 0.045, f"{vi:.2f}", ha="center", fontsize=7.5, color=INK)
ax = axs[0]; S = json.load(open(f"results/r31_groups_2.7b_{mode}.json"))["summary"]["share"]
rows = [("B<-A last1", "last\ngroup", BLUE), ("B<-A second_last", "second\nto last\nalone", BLUE), ("B<-A last2", "last two\ngroups", BLUE), ("B<-A all_gdn", "all\nDeltaNet\nlayers", BLUE),
        ("B<-cross last2", "last two,\nother\nnovel", AQUA), ("B<-cross_plain last2", "other\nnovel's plain\nmemory", INK2), ("B<-A all_but_last2", "all but\nthe last\ntwo", ORANGE)]
for j, (k, lab, col) in enumerate(rows): bars(ax, [j], 0.7, [S[k]], col, num=True)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[1] for r in rows], fontsize=7); ax.set_title("Olmicro 2.7B, spaced punctuation", fontsize=8.5, loc="left", color=INK)
ax.set_ylabel("share of the preference that moves")
ax = axs[1]; M = [(n, l) for n, l in [("275m", "Olmicro\n275M"), ("450m", "Olmicro\n450M"), ("810m", "Olmicro\n810M"), ("1.4b", "Olmicro\n1.4B"), ("2.7b", "Olmicro\n2.7B"),
                                       ("qwen-0.8B", "Qwen3.5\n0.8B"), ("qwen-2B", "Qwen3.5\n2B")] if os.path.exists(f"results/r32_quotes_{n}_{mode}.json")]
R = {n: json.load(open(f"results/r32_quotes_{n}_{mode}.json"))["summary"]["all"]["share"] for n, _ in M}; x = np.arange(len(M)); w = 0.2
C = [("B<-A last_group", "last group, same document", BLUE), ("B<-cross last_group", "last group, from another novel", AQUA),
     ("B<-cross_straight last_group", "control: another novel's straight-quote memory", INK2), ("B<-A first_group", "control: first group", ORANGE)]
for j, (k, lab, col) in enumerate(C): bars(ax, x + (j - 1.5) * w, w, [R[n][k] for n, _ in M], col, lab)
for xi, (n, _) in zip(x, M): ax.text(xi - 1.5 * w - 0.02, R[n]["B<-A last_group"]["share"] + 0.045, f"{R[n]['B<-A last_group']['share']:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in M], fontsize=7.5); ax.set_title("Curly against straight quote marks, all seven models", fontsize=8.5, loc="left", color=INK)
for ax in axs: ax.axhline(0, color=INK2, lw=0.8); ax.axhline(1, color=INK2, lw=0.8, ls=":"); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(-0.08, 1.08)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
fig.suptitle("The largest model keeps the spaced convention in its last two groups, and a second convention moves the same way in every model\n"
             "0 is the document without the convention, 1 is the document with it. Lines show 95% intervals over passages.", fontsize=9, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.28, wspace=0.05); fig.savefig(f"figures/fig12_closing{'' if mode == 'confirm' else '_' + mode}.png", dpi=180); plt.close(fig); print("ok")
