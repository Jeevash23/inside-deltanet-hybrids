"""Figure for round 21b. fig7: cost of a 4-token memory half-life in one group of DeltaNet layers at a time, by token kind, 7 models."""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLUE, ORANGE = "#257de0", "#f47230"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})
M = [("275m", "Olmicro 275M"), ("450m", "450M"), ("810m", "810M"), ("1.4b", "1.4B"), ("2.7b", "2.7B"), ("qwen-0.8B", "Qwen3.5 0.8B"), ("qwen-2B", "Qwen3.5 2B")]
R = {n: json.load(open(f"results/r21b_confirm_where_reach_{n}.json")) for n, _ in M}
fig, axs = plt.subplots(1, 7, figsize=(13, 3.4), sharey=True, gridspec_kw={"width_ratios": [len(R[n]["groups"]) + 0.6 for n, _ in M]})
for ax, (n, title) in zip(axs, M):
    r = R[n]; G = range(len(r["groups"]))
    for j, (k, lab, col) in enumerate([("new", "new tokens", BLUE), ("seen", "tokens seen earlier in the passage", ORANGE)]):
        ax.bar([g + (j - 0.5) * 0.4 for g in G], [r["cost"][str(g)][k] for g in G], width=0.37, color=col, label=lab, edgecolor="white", linewidth=1)
    ax.set_xticks(list(G)); ax.set_xticklabels([f"{g[0]}–{g[-1]}" for g in r["groups"]], fontsize=6.5, rotation=45, ha="right")
    ax.set_title(title, fontsize=8.5, loc="left", color=INK); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.axhline(0, color=INK2, lw=0.8)
axs[0].set_ylabel("added loss, nats per token"); axs[3].set_xlabel("DeltaNet layers whose memory is shortened to a half-life of 4 tokens")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2)
fig.suptitle("The last group of DeltaNet layers holds the memory that words already seen depend on (unused text, round 21b)", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.05, right=0.995, top=0.82, bottom=0.3, wspace=0.12); fig.savefig("figures/fig7_where_reach_lives.png", dpi=180); plt.close(fig)
print("ok")
