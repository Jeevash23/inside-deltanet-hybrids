"""Figures for rounds 16 and 18. fig4: Cheng et al.'s probe, q vs v history across 7 models. fig5: one carrier per induction stage."""
import json, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK})

# fig4
models = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]
labels = ["Olmicro\n275M", "450M", "810M", "1.4B", "2.7B", "Qwen3.5\n0.8B", "Qwen3.5\n2B"]
R = {n: json.load(open(f"results/r16_cheng_probe_{n}.json")) for n in models}
series = [("all_q_history", "q conv history removed (all layers)", BLUE),
          ("all_v_history", "v conv history removed (all layers)", ORANGE),
          ("carrier_v_history", "carrier's v conv history removed (one layer)", AQUA)]
fig, ax = plt.subplots(figsize=(8.2, 3.6)); w = 0.26
for j, (k, lab, col) in enumerate(series):
    xs = [i + (j - 1) * w for i in range(len(models))]; ys = [R[n][k]["kept"] for n in models]
    ax.bar(xs, ys, width=w - 0.03, color=col, label=lab, edgecolor="white", linewidth=1)
    for x, y in zip(xs, ys): ax.text(x, y + (0.03 if y >= 0 else -0.03), f"{y:.2f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=6.5, color=INK2)
ax.axhline(1, color=INK2, lw=0.8, ls="--"); ax.axhline(0, color=INK2, lw=0.8)
ax.text(len(models) - 0.45, 1.02, "intact", color=INK2, fontsize=7, ha="right", va="bottom")
ax.set_xticks(range(len(models))); ax.set_xticklabels(labels); ax.set_ylim(-0.4, 1.35)
ax.set_ylabel("share of clean recall margin kept"); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("Recall probe from Cheng et al.'s code: every released model needs the v conv, not the q conv", fontsize=9.5, loc="left", color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
fig.tight_layout(); fig.savefig("figures/fig4_cheng_probe.png", dpi=180); plt.close(fig)

# fig5
M = [("qwen-0.8B", "Qwen3.5 0.8B"), ("qwen-2B", "Qwen3.5 2B"), ("450m", "Olmicro 450M"), ("2.7b", "Olmicro 2.7B")]
fig, axs = plt.subplots(1, 4, figsize=(11, 3.9), sharey=True)
for ax, (n, title) in zip(axs, M):
    r = json.load(open(f"results/r18b_fresh_{n}.json")); E, Lt = r["early"], r["late"]
    att = [int(a) for a in r["ind_intact"] if r["ind_intact"][a] > 0.1]
    conds = [(r["ind_intact"], "intact", BLUE), (r["early_off"]["ind"], "earlier carrier off", ORANGE), (r["late_off"]["ind"], "later carrier off", AQUA)]
    for j, (d, lab, col) in enumerate(conds):
        xs = [i + (j - 1) * 0.27 for i in range(len(att))]; ys = [d[str(a)] for a in att]
        ax.bar(xs, ys, width=0.24, color=col, label=lab, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(att))); ax.set_xticklabels([f"attn {a}" for a in att], fontsize=7.5)
    ax.set_title(f"{title}\ncarriers L{E} and L{Lt}", fontsize=8.5, loc="left", color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(0, 1.15)
    note = f"copying kept, both off: {r['both_off']['own']['share']:.2f}"
    if "L8_off" in r: note += f"\nL8 off: attn 9 {r['ind_intact']['9']:.2f} -> {r['L8_off']['ind']['9']:.2f}"
    ax.text(0.02, 1.0, note, transform=ax.transAxes, fontsize=6.5, color=INK2, va="top")
axs[0].set_ylabel("best induction score in layer")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3)
fig.suptitle("Each induction stage reads its own carrier, the v conv t-1 tap of the DeltaNet layer just before it (unused strings, round 18b)", fontsize=9.5, x=0.01, ha="left", color=INK)
fig.subplots_adjust(left=0.06, right=0.99, top=0.8, bottom=0.2, wspace=0.12); fig.savefig("figures/fig5_carrier_per_stage.png", dpi=180); plt.close(fig)
print("ok")
