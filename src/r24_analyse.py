"""Round 24 analysis. What kind of token carries the cost of shortening the last DeltaNet group, per text set."""
import sys, os, json, glob, numpy as np
from collections import Counter
from transformers import AutoTokenizer
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = [m for m in ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"] if os.path.exists(f"results/r24_tokens_{m}.npz")]
SETS = ["wiki", "wiki_clean", "code", "fiction"]; VERBOSE = len(sys.argv) > 1
TOK = {"olmicro": AutoTokenizer.from_pretrained("bulk/models/olmicro-275m-base/main", trust_remote_code=True), "qwen": AutoTokenizer.from_pretrained("bulk/models/Qwen3.5-0.8B-Base")}
def corpus_counts(fam):
    p = f"results/r24_corpus_counts_{fam}.json"
    if os.path.exists(p): return Counter({int(k): v for k, v in json.load(open(p)).items()})
    tok = TOK[fam]; c = Counter(); texts = [open(f"bulk/data/wikitext103_{s}.txt").read() for s in ("test", "validation")]
    texts += [open(f, encoding="utf-8").read() for f in sorted(glob.glob("bulk/data/r22_raw/gutenberg/*.txt"))]
    code = ""
    for f in sorted(glob.glob("bulk/data/r22_raw/cpython/*.py")):
        if len(code) < 3_000_000: code += open(f, encoding="utf-8", errors="replace").read()
    for t in texts + [code]:
        for a in range(0, len(t), 200_000): c.update(tok(t[a:a + 200_000])["input_ids"])
    json.dump(c, open(p, "w")); return c
res = {}
for mname in MODELS:
    fam = "qwen" if mname.startswith("qwen") else "olmicro"; tok = TOK[fam]; CC = corpus_counts(fam); Z = np.load(f"results/r24_tokens_{mname}.npz"); res[mname] = {}
    strs = {}
    def s_of(t):
        if t not in strs: strs[t] = tok.decode([t])
        return strs[t]
    per = {}
    for s in SETS:
        ids = Z[f"{s}__ids"]; N, T = ids.shape; cost = (Z[f"{s}__last_h4"] - Z[f"{s}__intact"]).astype(np.float64); costF = (Z[f"{s}__first_h4"] - Z[f"{s}__intact"]).astype(np.float64)
        kind = np.zeros((N, T - 1), dtype=np.int8); gap = np.zeros((N, T - 1), dtype=np.int32)
        for b in range(N):
            seq = ids[b].tolist(); last = {seq[0]: 0}; big = set()
            for t in range(T - 1):
                nxt = seq[t + 1]; kind[b, t] = 2 if (seq[t], nxt) in big else (1 if nxt in last else 0); gap[b, t] = (t + 1 - last[nxt]) if nxt in last else 0
                big.add((seq[t], nxt)); last[nxt] = t + 1
        tgt = ids[:, 1:]; punct = np.vectorize(lambda t: not any(ch.isalnum() for ch in s_of(int(t))))(tgt); freq = np.vectorize(lambda t: CC.get(int(t), 0))(tgt)
        per[s] = dict(cost=cost, costF=costF, kind=kind, gap=gap, tgt=tgt, punct=punct, freq=freq)
    # rarity thirds defined on wiki seen tokens
    w = per["wiki"]; seenw = w["kind"] == 1; q1, q2 = np.quantile(w["freq"][seenw], [1 / 3, 2 / 3])
    def third(f): return np.where(f <= q1, 0, np.where(f <= q2, 1, 2))
    # finer bins for reweighting: deciles of wiki seen-token frequency
    edges = np.unique(np.quantile(w["freq"][seenw], np.linspace(0, 1, 11)[1:-1]))
    for s in SETS:
        d = per[s]; k = d["kind"]; sn = k == 1; c = d["cost"]; r = {}
        r["cost_by_kind"] = [float(c[k == i].mean()) for i in range(3)]; r["share_by_kind"] = [float((k == i).mean()) for i in range(3)]
        r["first_cost_by_kind"] = [float(d["costF"][k == i].mean()) for i in range(3)]
        r["seen_punct_share"] = float(d["punct"][sn].mean()); r["seen_punct_cost"] = float(c[sn & d["punct"]].mean()); r["seen_word_cost"] = float(c[sn & ~d["punct"]].mean())
        r["all_punct_share"] = float(d["punct"].mean()); r["all_punct_cost"] = float(c[d["punct"]].mean()); r["all_word_cost"] = float(c[~d["punct"]].mean())
        th = third(d["freq"]); r["seen_word_cost_by_rarity_third"] = [float(c[sn & ~d["punct"] & (th == i)].mean()) if (sn & ~d["punct"] & (th == i)).sum() > 20 else None for i in range(3)]
        r["seen_word_share_by_rarity_third"] = [float((sn & ~d["punct"] & (th == i)).sum() / max((sn & ~d["punct"]).sum(), 1)) for i in range(3)]
        gb = [(1, 8), (9, 64), (65, 256), (257, 10000)]; r["seen_cost_by_gap"] = [float(c[sn & (d["gap"] >= a) & (d["gap"] <= b)].mean()) for a, b in gb]
        r["seen_share_by_gap"] = [float((sn & (d["gap"] >= a) & (d["gap"] <= b)).sum() / sn.sum()) for a, b in gb]
        tot = Counter(); n = Counter()
        for t, x in zip(d["tgt"][sn].tolist(), c[sn].tolist()): tot[t] += x; n[t] += 1
        r["top_seen_tokens"] = [(s_of(t), n[t], round(v / c[sn].sum(), 3), round(v / n[t], 2)) for t, v in tot.most_common(12)]
        r["seen_cost_total"] = float(c[sn].mean())
        res[mname][s] = r
    # F3: fiction seen tokens reweighted to wiki's frequency-decile mix (word tokens and punctuation together)
    def binned(dd):
        sn = dd["kind"] == 1; b = np.digitize(dd["freq"][sn], edges); return b, dd["cost"][sn]
    bw, cw = binned(per["wiki"]); out = {}
    for s in ["fiction", "wiki_clean", "code"]:
        bf, cf = binned(per[s]); num = 0; den = 0
        for i in range(len(edges) + 1):
            wgt = (bw == i).mean()
            if (bf == i).sum() >= 10: num += wgt * cf[bf == i].mean(); den += wgt
        out[s] = float(num / den) if den > 0 else None
    res[mname]["reweighted_to_wiki_rarity_mix"] = out
    R = res[mname]
    print(f"{mname:10s} last-group cost on seen: wiki {R['wiki']['seen_cost_total']:.2f} clean {R['wiki_clean']['seen_cost_total']:.2f} code {R['code']['seen_cost_total']:.2f} fiction {R['fiction']['seen_cost_total']:.2f}"
          f" | fiction reweighted {out['fiction']:.2f} | wiki seen punct share {R['wiki']['seen_punct_share']:.2f} cost punct {R['wiki']['seen_punct_cost']:.2f} word {R['wiki']['seen_word_cost']:.2f}"
          f" | clean: punct share {R['wiki_clean']['seen_punct_share']:.2f} cost punct {R['wiki_clean']['seen_punct_cost']:.2f} word {R['wiki_clean']['seen_word_cost']:.2f}"
          f" | fiction: punct {R['fiction']['seen_punct_cost']:.2f} word {R['fiction']['seen_word_cost']:.2f}")
    if VERBOSE:
        for s in SETS:
            r = R[s]; print("   ", s, "by kind", [round(x, 2) for x in r["cost_by_kind"]], "| word seen by rarity third (rare→common)", [None if x is None else round(x, 2) for x in r["seen_word_cost_by_rarity_third"]], "shares", [round(x, 2) for x in r["seen_word_share_by_rarity_third"]],
                               "| by gap", [round(x, 2) for x in r["seen_cost_by_gap"]], "shares", [round(x, 2) for x in r["seen_share_by_gap"]]); print("      top", r["top_seen_tokens"])
json.dump(res, open("results/r24_summary.json", "w"), indent=1)
