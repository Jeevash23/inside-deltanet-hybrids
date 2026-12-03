"""Round 32 (closing run 2). A second familiar convention: curly against straight quote marks.
Prompt A = a 384-token prefix as printed in the book (curly marks, "curly") + an ending C. Prompt B = the same text with every curly mark
replaced by the straight one ("straight") + C. In the run of B, chosen DeltaNet layers read C from the state left by A's prefix.
Two kinds of ending. "open": a speech tag such as ' He said,' where the next token is an opening quote mark (' “' against ' "').
"apos": a word such as ' I don' where the next token is the apostrophe piece ('’t' against "'t").
Measure = log P(curly token) - log P(straight token), as a share of the gap between unpatched A and unpatched B.
Then free writing: 40 greedy tokens after the seed ' He said,', counting curly and straight marks in what is written.
Usage: r32_quotes.py <name> <rehearse|explore|confirm>. explore: round 25's passages. confirm: the 24 new passages of round 31."""
import sys, re, json, numpy as np
sys.path.insert(0, "src"); from r29_common import *
from r31_common import shares, generate
name, mode = sys.argv[1], sys.argv[2]; X = setup(name); G, GDN = X.groups, X.GDN; N = 6 if mode == "rehearse" else 40; MINQ = 8
CURLY = "“”‘’"; straight = lambda s: s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
FORMS["curly"] = lambda s: s; FORMS["straight"] = straight
t = dict(X.tid)
for s in [" “", ' "', "’t", "'t", " ‘", " '"]: assert len(X.enc(s)) == 1, s; t[s] = X.enc(s)[0]
FOUR = [" “", " ‘", ' "', " '"]                           # which opening mark, saved for the speech-tag endings (some books use single marks for speech)
OPEN = ["He said", "She turned to him and said", "Then he asked", "At last she replied", "He looked up and cried", "She whispered"]
APOS = ["I don", "It wasn", "She couldn", "He didn"]
ENDS = [(" " + o + ",", " “", ' "', "open") for o in OPEN] + [(" " + o, "’t", "'t", "apos") for o in APOS]
P = texts("fiction_r31", "r31_texts.json") if mode == "confirm" else texts("fiction_new", "r25_texts.json")
if mode == "rehearse": P = P[:6]; ENDS = [ENDS[0], ENDS[-1]]
def cut(s):
    """Latest sentence end whose 384-token prefix holds at least MINQ curly marks, and where both forms end on the full-stop token."""
    for c in reversed([mm.end() for mm in re.finditer(r"[a-z]\.(?= [A-Z])", s) if mm.end() < 0.9 * len(s)]):
        b = X.enc(s[:c])
        if len(b) < K or b[-1] != t["."] or X.enc(straight(s[:c]))[-1] != t["."]: continue
        if sum(ch in CURLY for ch in X.tok.decode(b[-K:])) >= MINQ: return c
    return None
CUT = [cut(s) for s in P]; ok = [i for i in range(len(P)) if CUT[i] is not None]; step = 4
def partner(pi):
    pj = (pi + step) % len(P)
    while CUT[pj] is None or pj == pi: pj = (pj + 1) % len(P)
    return pj
last, first = list(G[-1]), list(G[0]); last2 = [i for g in G[-2:] for i in g]
SETS = {"last_group": last, "last2": last2, "first_group": first, "all_gdn": list(GDN)}
sub = lambda S, k: {i: S[i] for i in SETS[k]}
rows = []; gen = []; pending = []; nq = {}
for pi in ok:
    pj = partner(pi); pa, pb = X.prefix(P[pi], CUT[pi], "curly"), X.prefix(P[pi], CUT[pi], "straight"); nq[pi] = sum(ch in CURLY for ch in X.tok.decode(pa))
    SA, SB = X.capture(pa), X.capture(pb); XA, XB = X.capture(X.prefix(P[pj], CUT[pj], "curly")), X.capture(X.prefix(P[pj], CUT[pj], "straight"))
    c = {f"B<-A {k}": sub(SA, k) for k in SETS}; c["B<-A identity"] = {}
    c.update({"B<-cross last_group": sub(XA, "last_group"), "B<-cross all_gdn": sub(XA, "all_gdn"),
              "B<-cross_straight last_group": sub(XB, "last_group"), "B<-cross_straight all_gdn": sub(XB, "all_gdn")})
    rev = {f"A<-B {k}": sub(SB, k) for k in ("last_group", "last2", "all_gdn")}; rev["A<-cross_straight last_group"] = sub(XB, "last_group")
    jobs, tags = [], []
    for e, (ct, tc, to, kind) in enumerate(ENDS):
        C = X.enc(ct); jobs += [(pa, C, SA, None), (pb, C, SB, None)]; tags += [(e, "A"), (e, "B")]
        for cn, spec in c.items(): jobs.append((pb, C, SB, spec)); tags.append((e, cn))
        for cn, spec in rev.items(): jobs.append((pa, C, SA, spec)); tags.append((e, cn))
    lps = dict(zip(tags, X.batch(jobs)))
    for e, (ct, tc, to, kind) in enumerate(ENDS):
        r = {"passage": pi, "partner": pj, "end": e, "kind": kind}
        for cn in ["A", "B"] + list(c) + list(rev): lp = lps[e, cn]; r[cn] = float(lp[t[tc]] - lp[t[to]]); r["p | " + cn] = float(lp[t[tc]].exp())
        if kind == "open": r["four"] = {cn: [float(lps[e, cn][t[q]].exp()) for q in FOUR] for cn in ["A", "B", "B<-A last_group", "B<-A all_gdn", "B<-cross last_group", "B<-cross all_gdn", "A<-B last_group"]}
        r["identity_maxdiff"] = float((lps[e, "B"] - lps[e, "B<-A identity"]).abs().max()); rows.append(r)
    if pi % 2 == 0:
        for cond, pre, own, spec in [("A", pa, SA, None), ("B", pb, SB, None), ("B<-A last_group", pb, SB, sub(SA, "last_group")), ("B<-A all_gdn", pb, SB, SA),
                                     ("B<-cross last_group", pb, SB, sub(XA, "last_group")), ("B<-cross_straight last_group", pb, SB, sub(XB, "last_group")),
                                     ("A<-B last_group", pa, SA, sub(SB, "last_group")), ("A<-B all_gdn", pa, SA, SB)]:
            pending.append({"passage": pi, "partner": pj, "cond": cond, "pre": pre, "own": own, "spec": spec})
    if pending and (len(pending) >= 16 or pi == ok[-1]): gen += generate(X, pending, X.enc(" He said,"), N); pending = []
    print(name, "passage", pi, "done", flush=True)
if pending: gen += generate(X, pending, X.enc(" He said,"), N)
for r in gen: r["n_curly"] = sum(ch in CURLY for ch in r["text"]); r["n_straight"] = sum(ch in "\"'" for ch in r["text"])
conds = [k for k in rows[0] if k.startswith(("B<-", "A<-"))]
summ = {"model": name, "mode": mode, "K": K, "n_passages": len(ok), "skipped": [i for i in range(len(P)) if CUT[i] is None], "curly_marks_in_prefix": nq,
        "groups": G, "identity_maxdiff": float(max(r["identity_maxdiff"] for r in rows)), "all": {}, "writing": {}}
for kind in ("all", "open", "apos"):
    R = [r for r in rows if kind == "all" or r["kind"] == kind]; col = lambda k: float(np.mean([r[k] for r in R]))
    summ[kind] = {"margin_A": col("A"), "margin_B": col("B"), "share": shares(R, conds), "p_curly": {cn: col("p | " + cn) for cn in ["A", "B"] + conds}}
    print(name, kind, "margin A", round(col("A"), 2), "B", round(col("B"), 2), "p(curly) A", round(col("p | A"), 3), "B", f"{col('p | B'):.2e}", flush=True)
    for cn in conds: s = summ[kind]["share"][cn]; print(name, kind, f"{cn:30s} share {s['share']:.3f} [{s['lo']:.2f}, {s['hi']:.2f}]   p(curly) {summ[kind]['p_curly'][cn]:.4f}", flush=True)
print(name, "passages", len(ok), "of", len(P), "identity max diff", f"{summ['identity_maxdiff']:.2e}", flush=True)
for cn in dict.fromkeys(r["cond"] for r in gen):
    R = [r for r in gen if r["cond"] == cn]; cu, st = sum(r["n_curly"] for r in R), sum(r["n_straight"] for r in R)
    summ["writing"][cn] = {"curly": cu, "straight": st, "passages": len(R), "passages_mostly_curly": sum(r["n_curly"] > r["n_straight"] for r in R),
                           "passages_mostly_straight": sum(r["n_curly"] < r["n_straight"] for r in R)}
    print(name, "writing", f"{cn:30s}", summ["writing"][cn], flush=True)
for r in gen[:8]: print(name, repr(r["cond"]), repr(r["text"][:140]), flush=True)
if mode != "rehearse": json.dump({"summary": summ, "rows": rows, "writing_rows": gen}, open(f"results/r32_quotes_{name}_{mode}.json", "w"))
print(name, "R32_MODEL_DONE", flush=True)
