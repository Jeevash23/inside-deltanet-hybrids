"""Round 31 (closing run 1). In the largest model the last DeltaNet group carried only half of the convention. Do the last two groups carry it?
Same transplant as round 28 (spaced punctuation, 384-token prefix), with the state taken from the last one, two or three DeltaNet groups,
from the second-to-last group alone, and from all DeltaNet layers. Then free writing (40 greedy tokens after the seed " The") for the main rows.
Usage: r31_groups.py <name> <rehearse|explore|confirm>
explore: round 25's passages. confirm: 24 passages from six novels not used before (r31_texts.json)."""
import sys, re, json, numpy as np
sys.path.insert(0, "src"); from r29_common import *
from r31_common import shares, generate
name, mode = sys.argv[1], sys.argv[2]; X = setup(name); G, GDN = X.groups, X.GDN; N = 6 if mode == "rehearse" else 40
P = texts("fiction_r31", "r31_texts.json") if mode == "confirm" else texts("fiction_new", "r25_texts.json")
if mode == "rehearse": P = P[:6]
CUT = [X.cut(s) for s in P]; ok = [i for i in range(len(P)) if CUT[i] is not None]; step = 4      # partner = the same position in the next novel
lastn = lambda n: [i for g in G[-n:] for i in g]
SETS = {"last1": lastn(1), "last2": lastn(2), "last3": lastn(3), "second_last": list(G[-2]), "first_group": list(G[0]), "all_gdn": list(GDN),
        "all_but_last2": [i for i in GDN if i not in lastn(2)]}
ENDS = [(" " + o, " ,", ",") for o in COMMA] + [(" " + o, " .", ".") for o in STOP]
if mode == "rehearse": ENDS = [ENDS[0], ENDS[-1]]
t = X.tid; rows = []; gen = []; pending = []
def partner(pi):
    pj = (pi + step) % len(P)
    while CUT[pj] is None or pj == pi: pj = (pj + 1) % len(P)
    return pj
sub = lambda S, k: {i: S[i] for i in SETS[k]}
for pi in ok:
    pj = partner(pi); pa, pb = X.prefix(P[pi], CUT[pi], "spaced"), X.prefix(P[pi], CUT[pi], "plain")
    SA, SB = X.capture(pa), X.capture(pb); XA, XB = X.capture(X.prefix(P[pj], CUT[pj], "spaced")), X.capture(X.prefix(P[pj], CUT[pj], "plain"))
    c = {f"B<-A {k}": sub(SA, k) for k in SETS}; c["B<-A identity"] = {}
    c.update({"B<-cross last2": sub(XA, "last2"), "B<-cross all_gdn": sub(XA, "all_gdn"), "B<-cross_plain last2": sub(XB, "last2"), "B<-cross_plain all_gdn": sub(XB, "all_gdn")})
    rev = {f"A<-B {k}": sub(SB, k) for k in ("last1", "last2", "all_gdn")}
    jobs, tags = [], []
    for e, (ct, tc, to) in enumerate(ENDS):
        C = X.enc(ct); jobs += [(pa, C, SA, None), (pb, C, SB, None)]; tags += [(e, "A"), (e, "B")]
        for cn, spec in c.items(): jobs.append((pb, C, SB, spec)); tags.append((e, cn))
        for cn, spec in rev.items(): jobs.append((pa, C, SA, spec)); tags.append((e, cn))
    lps = dict(zip(tags, X.batch(jobs)))
    for e, (ct, tc, to) in enumerate(ENDS):
        r = {"passage": pi, "partner": pj, "end": e}
        for cn in ["A", "B"] + list(c) + list(rev): lp = lps[e, cn]; r[cn] = float(lp[t[tc]] - lp[t[to]]); r["p | " + cn] = float(lp[t[tc]].exp())
        r["identity_maxdiff"] = float((lps[e, "B"] - lps[e, "B<-A identity"]).abs().max()); rows.append(r)
    if pi % 2 == 0:                                         # free writing on every second passage (two per novel)
        for cond, pre, own, spec in [("A", pa, SA, None), ("B", pb, SB, None), ("B<-A last1", pb, SB, sub(SA, "last1")), ("B<-A last2", pb, SB, sub(SA, "last2")),
                                     ("B<-A all_gdn", pb, SB, SA), ("B<-cross last2", pb, SB, sub(XA, "last2")), ("B<-cross all_gdn", pb, SB, XA),
                                     ("B<-cross_plain all_gdn", pb, SB, XB), ("A<-B last2", pa, SA, sub(SB, "last2")), ("A<-B all_gdn", pa, SA, SB)]:
            pending.append({"passage": pi, "partner": pj, "cond": cond, "pre": pre, "own": own, "spec": spec})
    if pending and (len(pending) >= 20 or pi == ok[-1]): gen += generate(X, pending, X.enc(" The"), N); pending = []
    print(name, "passage", pi, "done", flush=True)
if pending: gen += generate(X, pending, X.enc(" The"), N)
for r in gen:
    r["n_spaced"] = sum(bool(re.match(r"^ [,.;:!?]", q)) for q in r["pieces"]); r["n_ordinary"] = sum(bool(re.match(r"^[,.;:!?]", q)) for q in r["pieces"])
conds = [k for k in rows[0] if k.startswith(("B<-", "A<-"))]; col = lambda k: float(np.mean([r[k] for r in rows]))
summ = {"model": name, "mode": mode, "K": K, "n_passages": len(ok), "groups": G, "sets": SETS, "margin_A": col("A"), "margin_B": col("B"),
        "identity_maxdiff": float(max(r["identity_maxdiff"] for r in rows)), "share": shares(rows, conds),
        "p_conv": {cn: col("p | " + cn) for cn in ["A", "B"] + conds}, "writing": {}}
for cn in conds: s = summ["share"][cn]; print(name, f"{cn:26s} share {s['share']:.3f} [{s['lo']:.2f}, {s['hi']:.2f}]   p(conv) {summ['p_conv'][cn]:.4f}", flush=True)
print(name, "p(conv) A", round(summ["p_conv"]["A"], 4), "B", f"{summ['p_conv']['B']:.2e}", "identity max diff", f"{summ['identity_maxdiff']:.2e}", flush=True)
for cn in dict.fromkeys(r["cond"] for r in gen):
    R = [r for r in gen if r["cond"] == cn]; sp, od = sum(r["n_spaced"] for r in R), sum(r["n_ordinary"] for r in R)
    summ["writing"][cn] = {"spaced": sp, "ordinary": od, "passages": len(R), "passages_mostly_spaced": sum(r["n_spaced"] > r["n_ordinary"] for r in R),
                           "passages_mostly_ordinary": sum(r["n_spaced"] < r["n_ordinary"] for r in R)}
    print(name, "writing", f"{cn:26s}", summ["writing"][cn], flush=True)
for r in gen[:10]: print(name, repr(r["cond"]), repr(r["text"][:140]), flush=True)
if mode != "rehearse": json.dump({"summary": summ, "rows": rows, "writing_rows": gen}, open(f"results/r31_groups_{name}_{mode}.json", "w"))
print(name, "R31_MODEL_DONE", flush=True)
