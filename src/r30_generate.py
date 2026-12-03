"""Round 30. Free writing after a transplant. Does the model keep writing in the transplanted convention?
For each passage, the model continues greedily for N tokens after the 384-token prefix plus the seed word " The".
Rows: A (spaced prefix, untouched), B (plain prefix, untouched), B with the last DeltaNet group's state from A, B with the last group's state
from another novel's spaced prefix, B with another novel's plain state (control), A with B's last-group state (reverse).
Saved per row: the tokens written, the text, counts of punctuation marks written with and without a space in front, and the margin
log P(' ,') - log P(',') at every step (whatever token was written). Usage: r30_generate.py <name> <rehearse|explore|confirm>"""
import sys, re, json, torch, numpy as np
sys.path.insert(0, "src"); from r29_common import *
name, mode = sys.argv[1], sys.argv[2]; X = setup(name); last = X.last; N = 8 if mode == "rehearse" else 40
P = texts("fiction_r28", "r28_texts.json") if mode == "confirm" else texts("fiction_new", "r25_texts.json")
CUT = [X.cut(s) for s in P]; step = 4; use = [i for i in range(len(P)) if i % 2 == 0 and CUT[i] is not None]     # two passages per novel
if mode == "rehearse": use = use[:2]
seed = X.enc(" The"); t = X.tid; rows = []; pending = []
D = None                                                 # added for the confirmation: the fixed component of round 29, fitted on round 25's passages
if mode != "explore":
    P25 = texts("fiction_new", "r25_texts.json"); D = {i: 0 for i in last}; nfit = 0
    for s25 in (P25[:4] if mode == "rehearse" else P25):
        c = X.cut(s25)
        if c is None: continue
        a = X.capture(X.prefix(s25, c, "spaced")); b = X.capture(X.prefix(s25, c, "plain")); nfit += 1
        for i in last: D[i] = D[i] + (a[i] - b[i])
    D = {i: v / nfit for i, v in D.items()}
for pi in use:
    pj = (pi + step) % len(P)
    while CUT[pj] is None: pj = (pj + step) % len(P)
    pre = {f: X.prefix(P[pi], CUT[pi], f) for f in ("plain", "spaced")}
    grab = lambda ids: {i: v for i, v in X.capture(ids).items() if i in last}
    SA, SB = grab(pre["spaced"]), grab(pre["plain"]); XA, XB = grab(X.prefix(P[pj], CUT[pj], "spaced")), grab(X.prefix(P[pj], CUT[pj], "plain"))
    for cond, f, own, spec in [("A", "spaced", SA, None), ("B", "plain", SB, None), ("B<-A last_group", "plain", SB, SA), ("B<-cross last_group", "plain", SB, XA),
                               ("B<-cross_plain last_group", "plain", SB, XB), ("A<-B last_group", "spaced", SA, SB)] + \
                              ([("B+D last_group", "plain", SB, {i: SB[i] + D[i] for i in last}), ("A-D last_group", "spaced", SA, {i: SA[i] - D[i] for i in last})] if D is not None else []):
        pending.append({"passage": pi, "partner": pj, "cond": cond, "pre": pre[f], "own": own, "spec": spec, "gen": [], "margin_comma": [], "margin_stop": []})
    if len(pending) >= 18 or pi == use[-1]:              # write for a few passages at once
        for s in range(N):
            lps = X.batch([(r["pre"], seed + r["gen"], r["own"], r["spec"]) for r in pending])
            for r, lp in zip(pending, lps):
                r["margin_comma"].append(float(lp[t[" ,"]] - lp[t[","]])); r["margin_stop"].append(float(lp[t[" ."]] - lp[t["."]])); r["gen"].append(int(lp.argmax()))
        for r in pending:
            for k in ("pre", "own", "spec"): r.pop(k, None)
        rows += pending; pending = []; print(name, "passages up to", pi, "done", flush=True)
for r in rows:
    g = r["gen"]; r["text"] = X.tok.decode(g); pieces = [X.tok.decode([x]) for x in g]      # any punctuation mark counts, with or without the space in front
    r["n_spaced"] = sum(bool(re.match(r"^ [,.;:!?]", q)) for q in pieces); r["n_ordinary"] = sum(bool(re.match(r"^[,.;:!?]", q)) for q in pieces)
conds = ["A", "B", "B<-A last_group", "B<-cross last_group", "B<-cross_plain last_group", "A<-B last_group"] + (["B+D last_group", "A-D last_group"] if D is not None else []); summ = {"model": name, "mode": mode, "N": N, "n_passages": len(use), "cond": {}}
for c in conds:
    R = [r for r in rows if r["cond"] == c]; sp, od = sum(r["n_spaced"] for r in R), sum(r["n_ordinary"] for r in R)
    summ["cond"][c] = {"spaced": sp, "ordinary": od, "share_spaced": sp / max(1, sp + od), "passages_mostly_spaced": sum(r["n_spaced"] > r["n_ordinary"] for r in R),
                       "passages_with_punct": sum(r["n_spaced"] + r["n_ordinary"] > 0 for r in R),
                       "margin_comma_first8": float(np.mean([r["margin_comma"][:8] for r in R])), "margin_comma_last8": float(np.mean([r["margin_comma"][-8:] for r in R]))}
    print(name, f"{c:28s}", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ["cond"][c].items()}, flush=True)
for r in rows[:len(conds)]: print(name, repr(r["cond"]), repr(r["text"][:150]), flush=True)
if mode != "rehearse": json.dump({"summary": summ, "rows": rows}, open(f"results/r30_generate_{name}_{mode}.json", "w"))
print(name, "R30_MODEL_DONE", flush=True)
