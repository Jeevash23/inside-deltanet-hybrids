"""Round 29 summary. Usage: r29_analyse.py <explore|confirm>. Shares of the gap moved by adding the mean convention component, with intervals over passages."""
import json, sys, os, numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); mode = sys.argv[1]; rng = np.random.default_rng(2901); out = {}
MARG = {"spaced": " ,", "tilde": " ~"}; other = {"spaced": "tilde", "tilde": "spaced"}
for n in ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]:
    f = f"results/r29_component_{n}_{mode}.json"
    if not os.path.exists(f): continue
    d = json.load(open(f)); R = d["rows"]; S = d["summary"]; ps = sorted({(r["fold"], r["passage"]) for r in R}); byp = {p: [r for r in R if (r["fold"], r["passage"]) == p] for p in ps}
    o = {"identity_maxdiff": S["identity_maxdiff"], "n_passages": len(ps), "top_layer": S["top_layer"], "top_head": S["top_head"], "top_head_half_life": S["top_head_half_life"],
         "top_head_half_life_rank": S["top_head_half_life_rank_in_layer"], "top_head_half_life_from64": S.get("top_head_half_life_from64"), "n_heads": len(S["half_life_by_layer_head"][str(S["top_layer"])]) if isinstance(next(iter(S["half_life_by_layer_head"])), str) else None,
         "half_lives_top_layer": S["half_life_by_layer_head"][str(S["top_layer"])]}
    def sh(rows, cond, cv):
        A = np.array([r[f"A {cv} | {cv} margin"] for r in rows]); B = np.array([r[f"B | {cv} margin"] for r in rows]); X = np.array([r[f"{cond} | {cv} margin"] for r in rows])
        return float(((X - B) if cond.startswith("add") else (A - X)).mean() / (A - B).mean())
    for cv, tc in MARG.items():
        c = {}
        for cond in [f"add {cv}", f"add {cv} top layer"] + [f"add {cv} rank{r}" for r in (1, 2, 4, 8)] + [f"add {other[cv]}", f"A {cv} minus"]:
            v = sh(R, cond, cv); bs = [sh([r for p in [ps[i] for i in rng.integers(0, len(ps), len(ps))] for r in byp[p]], cond, cv) for _ in range(1000)]
            c[cond] = {"share": v, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        # probabilities, and where the margin movement comes from (convention token up, ordinary comma down)
        lp = lambda tg: np.log(np.array([r[f"{tg} | p {tc}"] for r in R])); lo = lambda tg: lp(tg) - np.array([r[f"{tg} | {cv} margin"] for r in R])
        c["p"] = {tg: float(np.mean([r[f"{tg} | p {tc}"] for r in R])) for tg in ("B", f"A {cv}", f"add {cv}", f"add {cv} rank1", f"add {other[cv]}")}
        c["log_p_conv_change"] = {tg: float((lp(tg) - lp("B")).mean()) for tg in (f"A {cv}", f"add {cv}", f"add {other[cv]}")}
        c["log_p_ordinary_change"] = {tg: float((lo(tg) - lo("B")).mean()) for tg in (f"A {cv}", f"add {cv}", f"add {other[cv]}")}
        o[cv] = c; g = lambda k: f"{c[k]['share']:.2f}"
        print(f"{n:9s} {cv:6s} add {g(f'add {cv}')} [{c[f'add {cv}']['ci'][0]:.2f},{c[f'add {cv}']['ci'][1]:.2f}] top-layer {g(f'add {cv} top layer')} rank1 {g(f'add {cv} rank1')} r2 {g(f'add {cv} rank2')} r4 {g(f'add {cv} rank4')} r8 {g(f'add {cv} rank8')}"
              f" | other conv's D {g(f'add {other[cv]}')} | minus {g(f'A {cv} minus')} | p {c['p']['B']:.1e} -> {c['p'][f'add {cv}']:.3f} (A {c['p'][f'A {cv}']:.3f}, other D {c['p'][f'add {other[cv]}']:.1e})"
              f" | dlogp conv/ord: own D {c['log_p_conv_change'][f'add {cv}']:.1f}/{c['log_p_ordinary_change'][f'add {cv}']:.1f}, other D {c['log_p_conv_change'][f'add {other[cv]}']:.1f}/{c['log_p_ordinary_change'][f'add {other[cv]}']:.1f}")
    print(f"{n:9s} top head {o['top_head']} of layer {o['top_layer']}: half-life {o['top_head_half_life']:.0f} tokens, rank {o['top_head_half_life_rank']} of {len(o['half_lives_top_layer'])}; layer median {np.median(o['half_lives_top_layer']):.0f}")
    out[n] = o
json.dump(out, open(f"results/r29_summary_{mode}.json", "w"), indent=1)
