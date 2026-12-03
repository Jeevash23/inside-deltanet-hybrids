"""Round 28 summary. Usage: r28_analyse.py <explore|confirm>. Shares of the A-B gap moved, with bootstrap intervals over passages."""
import json, sys, os, numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); mode = sys.argv[1]; rng = np.random.default_rng(2801); out = {}
def share(R, cn, idx=None):
    A = np.array([r["A"] for r in R]); B = np.array([r["B"] for r in R]); X = np.array([r[cn] for r in R]); mv = (X - B) if cn.startswith("B<-A") else (A - X)
    return float(mv.mean() / (A - B).mean())
for n in ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]:
    f = f"results/r28_transplant_{n}_{mode}.json"
    if not os.path.exists(f): continue
    d = json.load(open(f)); S = d["summary"]; out[n] = {"identity_maxdiff": S["identity_maxdiff"], "n_passages": S["n_passages"], "top_layer": S["top_layer"], "top_heads": S["top_heads"]}
    for cv in S["conv"]:
        R = [r for r in d["rows"] if r["conv"] == cv]; ps = sorted({r["passage"] for r in R}); byp = {p: [r for r in R if r["passage"] == p] for p in ps}
        o = {"margin_A": S["conv"][cv]["margin_A"], "margin_B": S["conv"][cv]["margin_B"], "share": {}, "ci": {}}
        for k in [k for k in S["conv"][cv] if k.startswith("p_conv")]: o[k] = S["conv"][cv][k]
        for cn in [k for k in R[0] if k.startswith(("B<-A", "A<-B"))]:
            o["share"][cn] = share(R, cn); bs = [share([r for p in rng.choice(ps, len(ps)) for r in byp[p]], cn) for _ in range(1000)]
            o["ci"][cn] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        for kd in sorted({r["kind"] for r in R}): o[f"share_{kd}"] = {cn: share([r for r in R if r["kind"] == kd], cn) for cn in ("B<-A last_group", "B<-A all_gdn", "B<-A cross last_group")}
        out[n][cv] = o; s = o["share"]; g = lambda k: f"{s[k]:.2f}"
        print(f"{n:9s} {cv:6s} A {o['margin_A']:6.2f} B {o['margin_B']:6.2f} | last {g('B<-A last_group')} [{o['ci']['B<-A last_group'][0]:.2f},{o['ci']['B<-A last_group'][1]:.2f}] all {g('B<-A all_gdn')} but-last {g('B<-A all_but_last')} first {g('B<-A first_group')}"
              f" | cross {g('B<-A cross last_group')} cross-plain {g('B<-A cross_plain last_group')} | rev {g('A<-B last_group')} | top-heads {g('B<-A top_layer_top_heads')} other {g('B<-A top_layer_other_heads')}"
              f" | layers " + " ".join(f"{k[9:]}={v:.2f}" for k, v in s.items() if k.startswith("B<-A layer"))
              + f" | p {o['p_conv_B']:.1e} -> {o['p_conv last_group']:.3f} (A {o['p_conv_A']:.3f})")
json.dump(out, open(f"results/r28_summary_{mode}.json", "w"), indent=1)
