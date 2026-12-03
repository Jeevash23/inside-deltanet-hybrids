"""Round 22 analysis. Claims D1 to D8 per cell (model x text), with paired bootstrap intervals over passages."""
import json, os, numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]; SETS = ["wiki", "code", "fiction"]; NEW, SEEN, COPY = 0, 1, 2
rng = np.random.default_rng(22); B = 2000
def stat(fn, N):
    v = fn(np.arange(N)); bs = [fn(rng.integers(0, N, N)) for _ in range(B)]
    return float(v), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
summary = {}; tally = {f"D{i}": [] for i in range(1, 9)}
for mname in MODELS:
    p = f"results/r22_new_text_{mname}.json"
    if not os.path.exists(p): print("missing", mname); continue
    r = json.load(open(p)); G = len(r["groups"])
    for s in SETS:
        d = r["sets"][s]; cnt = np.array(d["counts"], dtype=float); C = {k: np.array(v) for k, v in d["cond"].items()}; N = len(cnt)
        def L(key, j, kinds=(0, 1, 2)): return C[key][j][:, kinds].sum() / cnt[j][:, kinds].sum()
        def recov(h, kinds=(0, 1, 2)): return lambda j: (L("wipe", j, kinds) - L(f"reach_h{h}", j, kinds)) / (L("wipe", j, kinds) - L("intact", j, kinds))
        def cost(g, h, kinds): return lambda j: L(f"group{g}_h{h}", j, kinds) - L("intact", j, kinds)
        c = {"share_new_seen_copy": (cnt.sum(0) / cnt.sum()).round(3).tolist(), "intact": stat(lambda j: L("intact", j), N)[0],
             "wipe_cost": stat(lambda j: L("wipe", j) - L("intact", j), N), "checks": [d["check_zero_is_intact"], d["check_wipe_matches_A_log"]]}
        for h in [1, 2, 4, 16, 64, 256]: c[f"rec_h{h}"] = stat(recov(h), N)
        for k, nm in [((NEW,), "new"), ((SEEN,), "seen"), ((COPY,), "copy")]: c[f"rec_h4_{nm}"] = stat(recov(4, k), N)
        c["rec_h4_new_minus_seen"] = stat(lambda j: recov(4, (NEW,))(j) - recov(4, (SEEN,))(j), N)
        for h in [4, 16]:
            c[f"groups_h{h}_all"] = [stat(cost(g, h, (0, 1, 2)), N)[0] for g in range(G)]
            c[f"groups_h{h}_seen"] = [stat(cost(g, h, (SEEN,)), N)[0] for g in range(G)]
            c[f"groups_h{h}_new"] = [stat(cost(g, h, (NEW,)), N)[0] for g in range(G)]
            c[f"last_h{h}_seen"] = stat(cost(G - 1, h, (SEEN,)), N); c[f"last_h{h}_new"] = stat(cost(G - 1, h, (NEW,)), N)
            c[f"last_h{h}_seen_minus_2new"] = stat(lambda j: cost(G - 1, h, (SEEN,))(j) - 2 * cost(G - 1, h, (NEW,))(j), N)
            c[f"last_h{h}_seen_minus_best_other"] = stat(lambda j: cost(G - 1, h, (SEEN,))(j) - max(cost(g, h, (SEEN,))(j) for g in range(G - 1)), N)
        c["first_h4_new_minus_seen"] = stat(lambda j: cost(0, 4, (NEW,))(j) - cost(0, 4, (SEEN,))(j), N)
        v = {"D1": c["wipe_cost"][0] >= 1.0, "D2": 0.35 <= c["rec_h2"][0] <= 0.70, "D3": c["rec_h16"][0] >= 0.75 and c["rec_h256"][0] >= 0.95,
             "D4": c["rec_h4_new_minus_seen"][0] >= 0.05, "D5": c["last_h4_seen_minus_2new"][0] >= 0, "D6": c["first_h4_new_minus_seen"][0] >= 0,
             "D7": c["last_h4_seen_minus_best_other"][0] > 0, "D8": c["last_h16_seen_minus_2new"][0] >= 0 and c["last_h16_seen_minus_best_other"][0] > 0}
        c["verdict"] = {k: bool(x) for k, x in v.items()}; summary[f"{mname}|{s}"] = c
        for k, x in v.items(): tally[k].append((f"{mname}|{s}", bool(x)))
        f = lambda x: f"{x[0]:.2f} [{x[1][0]:.2f}, {x[1][1]:.2f}]"
        print(f"{mname:10s} {s:8s} kinds {c['share_new_seen_copy']} intact {c['intact']:.2f} wipe+ {f(c['wipe_cost'])} | h2 {f(c['rec_h2'])} h4 {c['rec_h4'][0]:.2f} h16 {f(c['rec_h16'])} h256 {c['rec_h256'][0]:.3f} | h4 new {c['rec_h4_new'][0]:.2f} seen {c['rec_h4_seen'][0]:.2f} copy {c['rec_h4_copy'][0]:.2f} diff {f(c['rec_h4_new_minus_seen'])}")
        print(f"{'':19s} last grp h4 seen {f(c['last_h4_seen'])} new {f(c['last_h4_new'])} | h16 seen {f(c['last_h16_seen'])} new {f(c['last_h16_new'])} | first grp new-seen {f(c['first_h4_new_minus_seen'])} | seen by group h4 {[round(x, 2) for x in c['groups_h4_seen']]} | fails {[k for k, x in v.items() if not x]}")
print()
for k, cells in tally.items(): print(k, f"{sum(x for _, x in cells)}/{len(cells)}", "fails:", [n for n, x in cells if not x])
summary["tally"] = {k: {"passed": sum(x for _, x in cells), "cells": len(cells), "failed": [n for n, x in cells if not x]} for k, cells in tally.items()}
json.dump(summary, open("results/r22_summary.json", "w"), indent=1)
