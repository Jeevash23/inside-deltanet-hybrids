"""Round 27a summary. Judges L1 to L3 from results/r27_locate_*.json."""
import json, numpy as np, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out = {}
for n in ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]:
    f = f"results/r27_locate_{n}.json"
    if not os.path.exists(f): continue
    r = json.load(open(f)); c = r["cond"]; mg = lambda k: float(np.mean(c[k][0]) + np.mean(c[k][1])); base = mg("intact"); last = r["groups"][-1]; top = r["top_layer"]
    grp = base - mg("last_group"); lay = {i: base - mg(f"layer{i}") for g in r["groups"] for i in g}
    hd = sorted(((base - mg(f"layer{top}_head{h}")), h) for h in range(r["n_heads"]))[::-1]; q = max(1, r["n_heads"] // 4)
    l4 = base - mg(f"layer{top}"); l16 = base - mg(f"layer{top}_h16")
    out[n] = {"intact": [float(np.mean(c["intact"][0])), float(np.mean(c["intact"][1]))], "group_loss": grp, "last_group": last, "top_layer": top,
              "layer_loss_in_group": {i: lay[i] for i in last}, "max_loss_outside_group": max(v for i, v in lay.items() if i not in last),
              "L1_top_share_of_group": lay[top] / grp, "L1": lay[top] / grp >= 0.6,
              "n_heads": r["n_heads"], "top_heads": [h for _, h in hd[:q]], "L2_top_quarter_share": sum(v for v, _ in hd[:q]) / l4, "top_head_share": hd[0][0] / l4,
              "L2": sum(v for v, _ in hd[:q]) / l4 >= 0.5, "L3_h16_over_h4": l16 / l4, "L3": l16 / l4 >= 0.5,
              "top_layer_recovered_by_half_life": {h: 1 - (base - mg(f"layer{top}_h{h}")) / (base - mg(f"layer{top}_wipe")) for h in [1, 2, 8, 16, 32, 64, 128, 256]}}
    o = out[n]; print(n, "top", top, "share of group", round(o["L1_top_share_of_group"], 2), "| layers", {i: round(v, 2) for i, v in o["layer_loss_in_group"].items()},
                      "| top quarter heads", o["top_heads"], round(o["L2_top_quarter_share"], 2), "top head", round(o["top_head_share"], 2), "| h16/h4", round(o["L3_h16_over_h4"], 2),
                      "| L1 L2 L3", o["L1"], o["L2"], o["L3"])
    print("   recovered by half-life", {h: round(v, 2) for h, v in o["top_layer_recovered_by_half_life"].items()})
json.dump(out, open("results/r27_summary.json", "w"), indent=1)
