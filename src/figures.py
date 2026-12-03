import json, glob, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
INK, RED, GREY = "#1a1a1a", "#c8102e", "#9a9a9a"
# Figure 1: share of copying kept when each DeltaNet layer's q, k or v conv loses its past taps, per size
fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), sharey=True); axes = axes.flatten()
for ax, s in zip(axes, ["275m", "450m", "810m", "1.4b"]):
    f = f"results/r7_sizes_{s}.json"
    if not os.path.exists(f): continue
    r = json.load(open(f)); gl = sorted({int(k[6:-4]) for k in r if k.startswith("frac_L") and k.endswith("vnow")})
    x = np.arange(len(gl))
    for j, (c, col) in enumerate([("q", GREY), ("k", "#5a5a5a"), ("v", RED)]):
        ax.bar(x + (j - 1) * 0.27, [r[f"frac_L{i}{c}now"] for i in gl], 0.27, color=col, label=f"{c} conv")
    ax.set_xticks(x); ax.set_xticklabels(gl, fontsize=7); ax.set_title(f"Olmicro {s.upper()}  (attention at {r['attn_layers']})"); ax.set_xlabel("DeltaNet layer")
    ax.axhline(1, color=INK, lw=0.5)
axes[0].set_ylabel("share of copying kept"); axes[2].set_ylabel("share of copying kept"); fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=8); plt.subplots_adjust(top=0.88)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig("figures/fig1_conv_lesions_by_size.png", dpi=180)
# Figure 2: training dynamics, 275M
rows = [json.loads(l) for l in open("results/r5_dynamics.jsonl")]
def step(rev):
    if rev == "main": return None
    st, sp = rev.split("-step"); return (int(st[-1]), int(sp))
rows = [r for r in rows if r["rev"] != "main" and step(r["rev"])[0] == 1]; rows.sort(key=lambda r: step(r["rev"])[1])
steps = [max(step(r["rev"])[1], 1) for r in rows]
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
ax[0].plot(steps, [r["drop"] for r in rows], "o-", color=INK, ms=3, label="intact")
ax[0].plot(steps, [r["drop_L3vnow"] for r in rows], "o-", color=RED, ms=3, label="layer-3 v conv past taps removed")
ax[0].plot(steps, [r["drop_noattn"] for r in rows], "o-", color=GREY, ms=3, label="both attention layers ablated")
ax[0].set_xscale("log"); ax[0].set_ylabel("copy drop (nats)"); ax[0].set_xlabel("pretraining step"); ax[0].legend(frameon=False, fontsize=7, loc="center right")
ax[1].plot(steps, [r["ind_L4"][3] for r in rows], "o-", color=RED, ms=3, label="attention 4, head 3")
ax[1].plot(steps, [max(r["ind_L9"]) for r in rows], "o-", color=INK, ms=3, label="attention 9, best head")
ax[1].plot(steps, [sum(x > 0.3 for x in r["ind_L9"]) / 8 for r in rows], "o--", color=GREY, ms=3, label="attention 9, share of heads > 0.3")
ax[1].set_xscale("log"); ax[1].set_ylabel("induction score"); ax[1].set_xlabel("pretraining step"); ax[1].legend(frameon=False, fontsize=7, loc="center right")
ax[2].plot(steps, [r["nat_loss"] for r in rows], "o-", color=INK, ms=3); ax[2].set_xscale("log"); ax[2].set_ylabel("wikitext loss"); ax[2].set_xlabel("pretraining step")
plt.tight_layout(); plt.savefig("figures/fig2_training_275m.png", dpi=180)
print("ok")
# Figure 3: one key head per carrier layer, necessity and sufficiency
fig, ax = plt.subplots(figsize=(6.5, 2.8))
sizes = ["275m", "450m", "810m", "1.4b"]; x = np.arange(4)
r11 = [json.load(open(f"results/r11_weights_heads_{s}.json")) for s in sizes]
r12 = [json.load(open(f"results/r12_one_head_{s}.json")) for s in sizes]
ax.bar(x - 0.27, [r["no_taps"] for r in r12], 0.27, color=GREY, label="all heads' past taps removed")
ax.bar(x, [r11[i]["head_lesion_share_kept"][str(r12[i]["key_head"])] for i in range(4)], 0.27, color=INK, label="key head's past taps removed")
ax.bar(x + 0.27, [r["only_key_head_taps"] for r in r12], 0.27, color=RED, label="only the key head keeps them")
ax.set_xticks(x); ax.set_xticklabels([f"{s.upper()}\nlayer {r['carrier']} head {r['key_head']}" for s, r in zip(sizes, r12)], fontsize=8)
ax.set_ylabel("share of copying kept"); ax.axhline(1, color=INK, lw=0.5); ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
plt.tight_layout(); plt.savefig("figures/fig3_key_head.png", dpi=180)
print("ok3")
