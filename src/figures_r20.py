"""Figure for round 20. fig6: share of the memory-wipe cost recovered as the memory's half-life grows (confirmation half)."""
import json, os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
split = sys.argv[1] if len(sys.argv) > 1 else "confirm"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
M = [("275m", "Olmicro 275M"), ("810m", "Olmicro 810M"), ("qwen-0.8B", "Qwen3.5 0.8B")]
H = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
kinds = [("new", "new tokens", BLUE), ("seen", "seen before, new context", ORANGE), ("copy", "repeats an earlier bigram", AQUA)]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
for ax, (n, title) in zip(axs, M):
    r = json.load(open(f"results/r20_horizon_{n}_{split}.json"))
    ax.plot(H, [r[f"h{h}"]["recovered"]["all"] for h in H], color=INK, lw=1.2, ls="--", label="all tokens")
    for k, lab, col in kinds:
        ax.plot(H, [r[f"h{h}"]["recovered"][k] for h in H], color=col, lw=2, marker="o", ms=3.5, label=lab)
    ax.set_xscale("log", base=2); ax.set_xticks(H); ax.set_xticklabels([str(h) for h in H], fontsize=7.5)
    ax.axhline(1, color=INK2, lw=0.8); ax.set_ylim(0, 1.05); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    cost = r["wipe"]["all"] - r["intact"]["all"]
    ax.set_title(f"{title}\nfull wipe costs {cost:.2f} nats per token", fontsize=8.5, loc="left", color=INK)
    ax.set_xlabel("memory half-life in tokens")
axs[0].set_ylabel("share of the wipe's cost recovered")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
fig.suptitle("The DeltaNet memory is mostly short range: a half-life of 16 tokens gives back most of what a full wipe costs", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.25, wspace=0.1); fig.savefig("figures/fig6_memory_reach.png", dpi=180); plt.close(fig)
print("ok")
