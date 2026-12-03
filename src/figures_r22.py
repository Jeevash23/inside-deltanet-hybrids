"""Figures for round 22. fig8: memory reach on three kinds of text, seven models. fig9: last DeltaNet group, cost on seen and new tokens."""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLUE, ORANGE = "#257de0", "#f47230"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
S = json.load(open("results/r22_summary.json"))
M = [("275m", "275M"), ("450m", "450M"), ("810m", "810M"), ("1.4b", "1.4B"), ("2.7b", "2.7B"), ("qwen-0.8B", "Qwen\n0.8B"), ("qwen-2B", "Qwen\n2B")]
T = [("wiki", "Wikipedia"), ("code", "Python code"), ("fiction", "Fiction")]; H = [1, 2, 4, 16, 64, 256]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
for ax, (s, title) in zip(axs, T):
    for n, _ in M:
        c = S[f"{n}|{s}"]; q = n.startswith("qwen")
        ax.plot(H, [c[f"rec_h{h}"][0] for h in H], color=ORANGE if q else BLUE, lw=1.6, marker="o", ms=3, alpha=0.85,
                label=("Qwen3.5 0.8B and 2B" if n == "qwen-0.8B" else "Olmicro 275M to 2.7B" if n == "275m" else None))
    ax.set_xscale("log", base=2); ax.set_xticks(H); ax.set_xticklabels([str(h) for h in H]); ax.axhline(1, color=INK2, lw=0.8); ax.set_ylim(0, 1.05)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_title(title, fontsize=9, loc="left", color=INK); ax.set_xlabel("memory half-life in tokens")
axs[0].set_ylabel("share of the wipe's cost recovered"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.suptitle("A short memory is most of what the DeltaNet layers need, on three kinds of new text and in all seven models (round 22)", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.26, wspace=0.08); fig.savefig("figures/fig8_reach_new_text.png", dpi=180); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
for ax, (s, title) in zip(axs, T):
    for j, (k, lab, col) in enumerate([("new", "new tokens", BLUE), ("seen", "tokens seen earlier in the passage", ORANGE)]):
        v = [S[f"{n}|{s}"][f"last_h4_{k}"] for n, _ in M]; xs = [i + (j - 0.5) * 0.4 for i in range(len(M))]
        ax.bar(xs, [x[0] for x in v], width=0.37, color=col, label=lab, edgecolor="white", linewidth=1)
        ax.errorbar(xs, [x[0] for x in v], yerr=[[x[0] - x[1][0] for x in v], [x[1][1] - x[0] for x in v]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(range(len(M))); ax.set_xticklabels([l for _, l in M], fontsize=7.5); ax.axhline(0, color=INK2, lw=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_title(title, fontsize=9, loc="left", color=INK)
axs[0].set_ylabel("added loss, nats per token"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.suptitle("Shortening the last DeltaNet group's memory to 4 tokens: a large effect on seen words in Wikipedia, a small one in code and fiction", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.24, wspace=0.08); fig.savefig("figures/fig9_last_group_new_text.png", dpi=180); plt.close(fig)
print("ok")
