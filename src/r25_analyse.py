"""Round 25 analysis. Claims G1 to G6 per model, with a bootstrap over passages."""
import os, json, numpy as np
from transformers import AutoTokenizer
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = [m for m in ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"] if os.path.exists(f"results/r25_format_{m}_confirm.npz")]
TOK = {"olmicro": AutoTokenizer.from_pretrained("bulk/models/olmicro-275m-base/main", trust_remote_code=True), "qwen": AutoTokenizer.from_pretrained("bulk/models/Qwen3.5-0.8B-Base")}
rng = np.random.default_rng(25); B = 2000; res = {}; tally = {f"G{i}": [] for i in range(1, 7)}
def stat(fn, N):
    v = fn(np.arange(N)); bs = [fn(rng.integers(0, N, N)) for _ in range(B)]; return [float(v), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
for mname in MODELS:
    fam = "qwen" if mname.startswith("qwen") else "olmicro"; tok = TOK[fam]; CC = {int(k): v for k, v in json.load(open(f"results/r24_corpus_counts_{fam}.json")).items()}
    Z = np.load(f"results/r25_format_{mname}_confirm.npz"); cand = [tok(s)["input_ids"][0] for s in [" ,", ",", " .", "."]]; P = {}; strs = {}
    def is_punct(t):
        if t not in strs: strs[t] = not any(ch.isalnum() for ch in tok.decode([t]))
        return strs[t]
    for s in ["plain", "wikified"]:
        ids = Z[f"{s}__ids"]; N, T = ids.shape; kind = np.zeros((N, T - 1), dtype=np.int8)
        for b in range(N):
            seq = ids[b].tolist(); seen = {seq[0]}; big = set()
            for t in range(T - 1):
                nxt = seq[t + 1]; kind[b, t] = 2 if (seq[t], nxt) in big else (1 if nxt in seen else 0); big.add((seq[t], nxt)); seen.add(nxt)
        tgt = ids[:, 1:]; P[s] = dict(kind=kind, tgt=tgt, punct=np.vectorize(lambda t: is_punct(int(t)))(tgt), freq=np.vectorize(lambda t: CC.get(int(t), 0))(tgt),
                                      last=(Z[f"{s}__last_h4"] - Z[f"{s}__intact"]).astype(np.float64), first=(Z[f"{s}__first_h4"] - Z[f"{s}__intact"]).astype(np.float64),
                                      cand={k: Z[f"{s}__{k}__cand"].astype(np.float64) for k in ("intact", "last_h4", "first_h4")})
    N = P["plain"]["kind"].shape[0]
    def mean(s, key, mask): return lambda j: P[s][key][j][mask[j]].mean()
    sp, sw = P["plain"], P["wikified"]; seenp, seenw = sp["kind"] == 1, sw["kind"] == 1
    r = {"seen_plain": stat(mean("plain", "last", seenp), N), "seen_wikified": stat(mean("wikified", "last", seenw), N)}
    r["seen_ratio"] = stat(lambda j: mean("wikified", "last", seenw)(j) / mean("plain", "last", seenp)(j), N)
    r["punct_plain"] = stat(mean("plain", "last", seenp & sp["punct"]), N); r["punct_wikified"] = stat(mean("wikified", "last", seenw & sw["punct"]), N)
    r["punct_rise_last"] = stat(lambda j: mean("wikified", "last", seenw & sw["punct"])(j) - mean("plain", "last", seenp & sp["punct"])(j), N)
    r["punct_rise_first"] = stat(lambda j: mean("wikified", "first", seenw & sw["punct"])(j) - mean("plain", "first", seenp & sp["punct"])(j), N)
    r["word_plain"] = stat(mean("plain", "last", seenp & ~sp["punct"]), N); r["word_wikified"] = stat(mean("wikified", "last", seenw & ~sw["punct"]), N)
    r["word_diff"] = stat(lambda j: mean("wikified", "last", seenw & ~sw["punct"])(j) - mean("plain", "last", seenp & ~sp["punct"])(j), N)
    r["punct_share_of_seen"] = [float(sp["punct"][seenp].mean()), float(sw["punct"][seenw].mean())]
    g5 = True
    for nm, j, k in [("comma", 0, 1), ("stop", 2, 3)]:
        sel = sw["tgt"] == cand[j]; mg = {key: (sw["cand"][key][..., j] - sw["cand"][key][..., k]) for key in sw["cand"]}
        f = lambda key: (lambda jj: mg[key][jj][sel[jj]].mean())
        r[f"{nm}_n"] = int(sel.sum()); r[f"{nm}_margin_intact"] = stat(f("intact"), N)
        r[f"{nm}_drop_last"] = stat(lambda jj: f("intact")(jj) - f("last_h4")(jj), N); r[f"{nm}_drop_first"] = stat(lambda jj: f("intact")(jj) - f("first_h4")(jj), N)
        r[f"{nm}_p_spaced"] = [float(np.exp(sw["cand"][key][..., j][sel]).mean()) for key in ("intact", "last_h4", "first_h4")]
        r[f"{nm}_p_plain"] = [float(np.exp(sw["cand"][key][..., k][sel]).mean()) for key in ("intact", "last_h4", "first_h4")]
        g5 &= r[f"{nm}_margin_intact"][0] >= 2 and r[f"{nm}_drop_last"][0] >= 2.5 and r[f"{nm}_drop_first"][0] < 1
    wsel = seenp & ~sp["punct"]; q1, q2 = np.quantile(sp["freq"][wsel], [1 / 3, 2 / 3]); rare = wsel & (sp["freq"] <= q1); common = wsel & (sp["freq"] > q2)
    r["rare_third"] = stat(mean("plain", "last", rare), N); r["common_third"] = stat(mean("plain", "last", common), N)
    r["rare_minus_common"] = stat(lambda j: mean("plain", "last", rare)(j) - mean("plain", "last", common)(j), N)
    v = {"G1": r["seen_ratio"][0] >= 1.5, "G2": r["punct_rise_last"][0] >= 0.5, "G3": abs(r["word_diff"][0]) < 0.1, "G4": r["punct_rise_first"][0] < r["punct_rise_last"][0] / 3,
         "G5": bool(g5), "G6": r["rare_minus_common"][0] >= (0.2 if mname in ("275m", "450m", "810m", "1.4b") else 0.03)}
    r["verdict"] = {k: bool(x) for k, x in v.items()}; res[mname] = r
    for k, x in v.items(): tally[k].append((mname, bool(x)))
    f = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    print(f"{mname:10s} seen cost plain {f(r['seen_plain'])} wikified {f(r['seen_wikified'])} ratio {f(r['seen_ratio'])} | punct plain {r['punct_plain'][0]:.2f} wikified {r['punct_wikified'][0]:.2f} rise last {f(r['punct_rise_last'])} first {f(r['punct_rise_first'])} | word diff {f(r['word_diff'])}")
    print(f"{'':10s} comma n={r['comma_n']} margin {f(r['comma_margin_intact'])} drop last {f(r['comma_drop_last'])} first {f(r['comma_drop_first'])} P(spaced) {[round(x, 2) for x in r['comma_p_spaced']]} P(plain) {[round(x, 3) for x in r['comma_p_plain']]}")
    print(f"{'':10s} stop  n={r['stop_n']} margin {f(r['stop_margin_intact'])} drop last {f(r['stop_drop_last'])} first {f(r['stop_drop_first'])} P(spaced) {[round(x, 2) for x in r['stop_p_spaced']]} P(plain) {[round(x, 3) for x in r['stop_p_plain']]} | rare {r['rare_third'][0]:.2f} common {r['common_third'][0]:.2f} diff {f(r['rare_minus_common'])} | fails {[k for k, x in v.items() if not x]}")
print(); res["tally"] = {}
for k, c in tally.items(): print(k, f"{sum(x for _, x in c)}/{len(c)}", "fails:", [n for n, x in c if not x]); res["tally"][k] = {"passed": sum(x for _, x in c), "of": len(c), "failed": [n for n, x in c if not x]}
json.dump(res, open("results/r25_summary.json", "w"), indent=1)
