"""Round 29. Is the stored convention a fixed component of the memory that can be added to any document?
D[conv] = mean over "fit" passages of (state after the convention prefix - state after the plain prefix), for the last DeltaNet group.
On other passages, the plain run reads its ending from its own state + D (all of it, the top layer only, or a rank-r cut per head).
Checks: adding the spaced component should raise ' ,' and not ' ~', and the tilde component the reverse. Subtracting D from a convention
run should remove the convention. Also saves each head's natural half-life (ln 2 / mean decay rate) on plain text.
Usage: r29_component.py <name> <rehearse|explore|confirm>
explore: fit on half of round 25's passages, test on the other half, both ways. confirm: fit on all of round 25's, test on round 28's."""
import sys, json, math, torch, numpy as np
sys.path.insert(0, "src"); from r29_common import *
name, mode = sys.argv[1], sys.argv[2]; X = setup(name); last = X.last
P25 = texts("fiction_new", "r25_texts.json")
if mode == "confirm": P = P25 + texts("fiction_r28", "r28_texts.json"); folds = [(list(range(16)), list(range(16, len(P))))]
elif mode == "explore": P = P25; folds = [(list(range(8)), list(range(8, 16))), (list(range(8, 16)), list(range(8)))]
else: P = P25[:4]; folds = [([0, 1], [2, 3])]
CUT = [X.cut(s) for s in P]; ENDS = [" " + o for o in (COMMA[:2] if mode == "rehearse" else COMMA)]
HL = {}; HL64 = {}
def states(pi):
    """Prefix ids and last-group states for the three forms of one passage. Nothing is kept between passages, to save memory."""
    pre, st = {}, {}
    for f in FORMS:
        pre[f] = X.prefix(P[pi], CUT[pi], f)
        if f == "plain":
            cap, g = X.capture(pre[f], want_g=True); HL[pi] = {i: (math.log(2) / (-g[i]).clamp_min(1e-9)).tolist() for i in last}; HL64[pi] = {i: (math.log(2) / (-g[i, "from64"]).clamp_min(1e-9)).tolist() for i in last}
        else: cap = X.capture(pre[f])
        st[f] = {i: cap[i] for i in last}
    return pre, st
def rank_cut(D, r):
    U, s, Vh = torch.linalg.svd(D.float(), full_matrices=False)                # per head: [1, H, dk, dv]
    return ((U[..., :r] * s[..., None, :r]) @ Vh[..., :r, :]).to(D.dtype)
L1 = json.load(open(f"results/r27_locate_{name}.json")); top = L1["top_layer"]
MARG = {"spaced": (" ,", ","), "tilde": (" ~", ",")}; RANKS = [1, 2, 4, 8]
rows = []; spectra = {}
for fi, (fit, test) in enumerate(folds):
    fit = [p for p in fit if CUT[p] is not None]; test = [p for p in test if CUT[p] is not None]
    D = {cv: {i: 0 for i in last} for cv in MARG}
    for p in fit:
        _, st = states(p)
        for cv in MARG:
            for i in last: D[cv][i] = D[cv][i] + (st[cv][i] - st["plain"][i]) / len(fit)
    for cv in MARG:                                       # how concentrated the component is
        sv = {i: torch.linalg.svdvals(D[cv][i][0].float()) for i in last}; tot = sum(float((v ** 2).sum()) for v in sv.values())
        spectra[f"fold{fi} {cv}"] = {"norm_share_by_layer_head": {i: [float((v[h] ** 2).sum()) / tot for h in range(v.shape[0])] for i, v in sv.items()},
                                     "top1_share_by_layer_head": {i: [float(v[h, 0] ** 2 / (v[h] ** 2).sum()) for h in range(v.shape[0])] for i, v in sv.items()}}
    for pi in test:
        PRE, S = states(pi); PRE = {(pi, f): v for f, v in PRE.items()}; S = {(pi, f): v for f, v in S.items()}
        SB = S[pi, "plain"]; jobs, tags = [], []
        add = lambda base, DD, sgn=1.0: {i: base[i] + sgn * DD[i] for i in DD}
        conds = {"identity": {}}
        for cv in MARG:
            conds[f"add {cv}"] = add(SB, D[cv]); conds[f"add {cv} top layer"] = {top: SB[top] + D[cv][top]}
            for r in RANKS: conds[f"add {cv} rank{r}"] = add(SB, {i: rank_cut(D[cv][i], r) for i in last})
        for e, ct in enumerate(ENDS):
            C = X.enc(ct); jobs.append((PRE[pi, "plain"], C, SB, None)); tags.append((e, "B"))
            for cn, spec in conds.items(): jobs.append((PRE[pi, "plain"], C, SB, spec)); tags.append((e, cn))
            for cv in MARG:
                jobs.append((PRE[pi, cv], C, S[pi, cv], None)); tags.append((e, f"A {cv}"))
                jobs.append((PRE[pi, cv], C, S[pi, cv], add(S[pi, cv], D[cv], -1.0))); tags.append((e, f"A {cv} minus"))
        lps = dict(zip(tags, X.batch(jobs)))
        for e in range(len(ENDS)):
            r = {"fold": fi, "passage": pi, "end": e}
            for tg in [t for (ee, t) in tags if ee == e]:
                lp = lps[e, tg]
                for cv, (tc, to) in MARG.items(): r[f"{tg} | {cv} margin"] = float(lp[X.tid[tc]] - lp[X.tid[to]]); r[f"{tg} | p {tc}"] = float(lp[X.tid[tc]].exp())
            r["identity_maxdiff"] = float((lps[e, "B"] - lps[e, "identity"]).abs().max()); rows.append(r)
        print(name, "fold", fi, "passage", pi, "done", flush=True)
col = lambda k: np.array([r[k] for r in rows]); summ = {"model": name, "mode": mode, "n_items": len(rows), "top_layer": top, "last_group": last,
        "identity_maxdiff": float(col("identity_maxdiff").max()), "share": {}, "p": {}}
pas = col("passage"); fo = col("fold"); summ["per_passage"] = {}
for cv in MARG:
    A, B = col(f"A {cv} | {cv} margin"), col(f"B | {cv} margin"); gap = A - B; summ[f"margin_A {cv}"], summ[f"margin_B {cv}"] = float(A.mean()), float(B.mean())
    for cn in [k.split(" | ")[0] for k in rows[0] if k.startswith("add ") and k.endswith(f"| {cv} margin")]:
        mv = col(f"{cn} | {cv} margin") - B; summ["share"][f"{cn} -> {cv} margin"] = float(mv.mean() / gap.mean())
        summ["per_passage"][f"{cn} -> {cv} margin"] = [float(mv[(pas == p) & (fo == f)].mean() / gap[(pas == p) & (fo == f)].mean()) for f, p in sorted({(r["fold"], r["passage"]) for r in rows})]
    summ["share"][f"A {cv} minus -> {cv} margin (share removed)"] = float((A - col(f"A {cv} minus | {cv} margin")).mean() / gap.mean())
    tc = MARG[cv][0]
    for tg in ("B", f"A {cv}", f"add {cv}", f"add {cv} rank1", "add " + ("tilde" if cv == "spaced" else "spaced")): summ["p"][f"{tg} | p {tc}"] = float(col(f"{tg} | p {tc}").mean())
# natural half-lives on plain text, median over passages, per head of the last group
hl = {i: np.median(np.array([h[i] for h in HL.values()]), 0).tolist() for i in last}; summ["half_life_by_layer_head"] = hl
hd = {h: sum(np.mean(L1["cond"]["intact"][j]) - np.mean(L1["cond"][f"layer{top}_head{h}"][j]) for j in (0, 1)) for h in range(L1["n_heads"])}
hl64 = {i: np.median(np.array([h[i] for h in HL64.values()]), 0).tolist() for i in last}; summ["half_life_from64_by_layer_head"] = hl64   # added after the review
th = max(hd, key=hd.get); summ["top_head_half_life_from64"] = hl64[top][th]; summ["top_head"] = th; summ["top_head_half_life"] = hl[top][th]; summ["top_head_half_life_rank_in_layer"] = int(sum(x > hl[top][th] for x in hl[top])) + 1
print(name, json.dumps({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in summ.items() if k not in ("share", "p", "per_passage", "half_life_by_layer_head", "half_life_from64_by_layer_head")}), flush=True)
print(name, "share of the gap moved:", {k: round(v, 3) for k, v in summ["share"].items()}, flush=True)
print(name, "probabilities:", {k: float(f"{v:.3g}") for k, v in summ["p"].items()}, flush=True)
print(name, "half-lives of the top layer's heads (tokens):", [round(x, 1) for x in hl[top]], flush=True)
print(name, "the same from position 64 on:", [round(x, 1) for x in hl64[top]], flush=True)
import os
if mode != "rehearse": json.dump({"summary": summ, "spectra": spectra, "rows": rows}, open(f"results/r29_component_{name}_{mode}{os.environ.get('R29_TAG', '')}.json", "w"))
print(name, "R29_MODEL_DONE", flush=True)
