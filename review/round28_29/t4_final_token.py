"""Review test 4 (275M on CPU, round 25 passages only, the scripts' own batch()/capture()). How much of the spaced transplant is the final
prefix token? In the spaced form the prefix always ends in ' .', the plain prefix in '.', so the transplanted state always holds a convention
mark written one step before the ending starts (t2: distance 0 in every passage). Three states are put into the plain run's last group:
  SA  state after the spaced prefix (what round 28 does)
  S1  state after the PLAIN prefix with only its final token changed from '.' to ' .'   (final token only)
  S2  state after the SPACED prefix with only its final token changed from ' .' to '.'  (document without the final mark)
Also the round 29 analogue: D, D1, D2 = mean over fit passages of (SA, S1, S2) - SB, added on test passages from other novels.
Usage: t4_final_token.py [n passages per novel, default 2]"""
import sys, json, time
sys.path.insert(0, "review/round28_29"); import rv28
import torch, numpy as np
from r29_common import K, FORMS, texts
X = rv28.setup("275m"); P = texts("fiction_new", "r25_texts.json"); GDN, last, tid = X.GDN, X.last, X.tid
per = int(sys.argv[1]) if len(sys.argv) > 1 else 2; PI = [4 * nv + j for nv in range(4) for j in range(per)]
ENDS = [(" However", " ,", ",", "comma"), (" At last", " ,", ",", "comma"), (" Of course", " ,", ",", "comma"), (" He said nothing", " .", ".", "stop"), (" It was late", " .", ".", "stop")]
rows = []; ST = {}; t0 = time.time()
for pi in PI:
    c = X.cut(P[pi]); pb = X.prefix(P[pi], c, "plain"); pa = X.prefix(P[pi], c, "spaced"); assert pb[-1] == tid["."] and pa[-1] == tid[" ."] and len(pa) == len(pb) == K
    p1 = pb[:-1] + [tid[" ."]]; p2 = pa[:-1] + [tid["."]]
    SB, SA, S1, S2 = X.capture(pb), X.capture(pa), X.capture(p1), X.capture(p2); ST[pi] = {k: {i: v[i] for i in last} for k, v in (("B", SB), ("A", SA), ("1", S1), ("2", S2))}; ST[pi]["pb"] = pb; ST[pi]["SBfull"] = SB
    jobs, tags = [], []
    for e, (ct, tc, to, kind) in enumerate(ENDS):
        C = X.enc(ct)
        for tg, pp, st in (("A", pa, SA), ("B", pb, SB), ("run P1", p1, S1), ("run P2", p2, S2)): jobs.append((pp, C, st, None)); tags.append((e, tg))
        for tg, st in (("B<-SA", SA), ("B<-S1", S1), ("B<-S2", S2)): jobs.append((pb, C, SB, {i: st[i] for i in last})); tags.append((e, tg))
        jobs.append((pb, C, SB, {})); tags.append((e, "identity"))
    lp = dict(zip(tags, X.batch(jobs)))
    for e, (ct, tc, to, kind) in enumerate(ENDS):
        r = {"passage": pi, "end": e, "kind": kind}
        for tg in ("A", "B", "run P1", "run P2", "B<-SA", "B<-S1", "B<-S2", "identity"): r[tg] = float(lp[e, tg][tid[tc]] - lp[e, tg][tid[to]]); r["p " + tg] = float(lp[e, tg][tid[tc]].exp())
        r["idmax"] = float((lp[e, "identity"] - lp[e, "B"]).abs().max()); rows.append(r)
    print("passage", pi, "done", round(time.time() - t0), "s", flush=True)
def share(R, tg): A = np.array([r["A"] for r in R]); B = np.array([r["B"] for r in R]); return float((np.array([r[tg] for r in R]) - B).mean() / (A - B).mean())
print("identity max diff", max(r["idmax"] for r in rows))
for kind in ("all", "comma", "stop"):
    R = [r for r in rows if kind in ("all", r["kind"])]
    print(f"{kind:5s} n={len(R):3d} margin A {np.mean([r['A'] for r in R]):6.2f} B {np.mean([r['B'] for r in R]):6.2f} | share of the gap:",
          {tg: round(share(R, tg), 3) for tg in ("B<-SA", "B<-S1", "B<-S2", "run P1", "run P2")}, "| mean p(conv):", {tg: float(f"{np.mean([r['p ' + tg] for r in R]):.3g}") for tg in ("A", "B", "B<-SA", "B<-S1", "B<-S2", "run P1", "run P2")})
print("per passage B<-SA / B<-S1 / B<-S2:", {pi: [round(share([r for r in rows if r["passage"] == pi], tg), 2) for tg in ("B<-SA", "B<-S1", "B<-S2")] for pi in PI})
# round 29 analogue: fit on the first two novels, test on the other two (and the reverse)
out = []
for fit, test in (([p for p in PI if p < 8], [p for p in PI if p >= 8]), ([p for p in PI if p >= 8], [p for p in PI if p < 8])):
    D = {k: {i: sum(ST[p][k][i] - ST[p]["B"][i] for p in fit) / len(fit) for i in last} for k in ("A", "1", "2")}
    fl = lambda d: torch.cat([d[i].flatten() for i in last]); cos = lambda a, b: float(torch.dot(fl(a), fl(b)) / fl(a).norm() / fl(b).norm())
    print("fit", fit, "| norm D", round(float(fl(D["A"]).norm()), 2), "D1", round(float(fl(D["1"]).norm()), 2), "D2", round(float(fl(D["2"]).norm()), 2),
          "| cos(D, D1)", round(cos(D["A"], D["1"]), 3), "cos(D, D2)", round(cos(D["A"], D["2"]), 3), "cos(D1, D2)", round(cos(D["1"], D["2"]), 3))
    for pi in test:
        pb, SBf = ST[pi]["pb"], ST[pi]["SBfull"]; jobs, tags = [], []
        for e, (ct, tc, to, kind) in enumerate(ENDS):
            for k in ("A", "1", "2"): jobs.append((pb, X.enc(ct), SBf, {i: SBf[i] + D[k][i] for i in last})); tags.append((e, k))
        lp = dict(zip(tags, X.batch(jobs)))
        for e, (ct, tc, to, kind) in enumerate(ENDS):
            base = next(r for r in rows if r["passage"] == pi and r["end"] == e); r = {"passage": pi, "end": e, "kind": kind, "A": base["A"], "B": base["B"]}
            for k in ("A", "1", "2"): r["add D" + k] = float(lp[e, k][tid[tc]] - lp[e, k][tid[to]])
            out.append(r)
for kind in ("all", "comma", "stop"):
    R = [r for r in out if kind in ("all", r["kind"])]; print(f"add component, {kind:5s} n={len(R):3d} share of the gap:", {"D (as round 29)": round(share(R, "add DA"), 3), "D1 final token only": round(share(R, "add D1"), 3), "D2 document without final mark": round(share(R, "add D2"), 3)})
json.dump({"rows": rows, "add": out}, open("review/round28_29/t4_final_token.json", "w"))
