"""Review test 8 (275M on CPU). Runs the real src/r29_component.py in rehearse mode (saves nothing; round 25 passages 0-3, fit 0-1, test 2-3)
through the CPU shim, then recomputes its rows by an independent route: D from the model's own cache states, rank cuts by a per-head loop,
every condition through the cached continuation. Also recomputes the summary shares and the half-life figure."""
import sys, copy, runpy, time, math
sys.path.insert(0, "review/round28_29"); import rv28
import torch, numpy as np, torch.nn.functional as F
sys.argv = ["src/r29_component.py", "275m", "rehearse"]; t0 = time.time()
G = runpy.run_path("src/r29_component.py", run_name="__main__"); print("script finished in", round(time.time() - t0), "s", flush=True)
X, rows, P, CUT, ENDS, folds, top, summ, MARG, RANKS = [G[k] for k in ("X", "rows", "P", "CUT", "ENDS", "folds", "top", "summ", "MARG", "RANKS")]; m, last, tid = X.m, X.last, X.tid
print("folds", folds, "top", top, "last", last, "rows", len(rows))
CACHE = {}
def pre(pi, form):
    if (pi, form) not in CACHE:
        with torch.no_grad(): c = m.model(torch.tensor([X.prefix(P[pi], CUT[pi], form)]), use_cache=True).past_key_values
        CACHE[pi, form] = (c, {i: c.recurrent_states[i].clone() for i in last})
    return CACHE[pi, form]
def cont(pi, form, C, swap):
    c = copy.deepcopy(pre(pi, form)[0])
    for i, st in swap.items(): c.recurrent_states[i] = st.clone()
    with torch.no_grad(): h = m.model(torch.tensor([C]), past_key_values=c, use_cache=True).last_hidden_state[0, -1]; return F.log_softmax(m.lm_head(h).float(), -1)
def cut_rank(Dh, r):
    out = torch.zeros_like(Dh)
    for h in range(Dh.shape[1]): U, s, Vh = torch.linalg.svd(Dh[0, h].double(), full_matrices=False); out[0, h] = ((U[:, :r] * s[:r]) @ Vh[:r]).float()
    return out
fit, test = folds[0]; D = {cv: {i: sum(pre(p, cv)[1][i] - pre(p, "plain")[1][i] for p in fit) / len(fit) for i in last} for cv in MARG}
assert not set(fit) & set(test); worst = {}; n = 0
for r in rows:
    pi = r["passage"]; assert pi in test; C = X.enc(ENDS[r["end"]]); SB = pre(pi, "plain")[1]; got = {}
    got["B"] = cont(pi, "plain", C, {}); got["identity"] = got["B"]
    for cv in MARG:
        got[f"add {cv}"] = cont(pi, "plain", C, {i: SB[i] + D[cv][i] for i in last}); got[f"add {cv} top layer"] = cont(pi, "plain", C, {top: SB[top] + D[cv][top]})
        for rk in RANKS: got[f"add {cv} rank{rk}"] = cont(pi, "plain", C, {i: SB[i] + cut_rank(D[cv][i], rk) for i in last})
        SA = pre(pi, cv)[1]; got[f"A {cv}"] = cont(pi, cv, C, {}); got[f"A {cv} minus"] = cont(pi, cv, C, {i: SA[i] - D[cv][i] for i in last})
    for tg, lp in got.items():
        for cv, (tc, to) in MARG.items():
            k = f"{tg} | {cv} margin"; worst[tg] = max(worst.get(tg, 0.0), abs(float(lp[tid[tc]] - lp[tid[to]]) - r[k])); n += 1
            worst["p (all)"] = max(worst.get("p (all)", 0.0), abs(float(lp[tid[tc]].exp()) - r[f"{tg} | p {tc}"]))
    extra = [k for k in r if " | " in k and k.split(" | ")[0] not in got]; assert not extra, extra
print("margins checked", n, "| largest |script - independent| per condition (nats):"); [print(f"   {v:.1e}  {k}") for k, v in worst.items()]
col = lambda k: np.array([r[k] for r in rows]); bad = 0
for key, v in summ["share"].items():
    cond, rest = key.split(" -> "); cv = rest.split(" ")[0]; A, B = col(f"A {cv} | {cv} margin"), col(f"B | {cv} margin")
    mine = float((A - col(f"A {cv} minus | {cv} margin")).sum() / (A - B).sum()) if "minus" in cond else float((col(f"{cond} | {cv} margin") - B).sum() / (A - B).sum()); bad += abs(mine - v) > 1e-9
print("summary shares:", {k: round(v, 3) for k, v in summ["share"].items()}); print("summary shares that differ from my recomputation:", bad)
print("script's top-layer half-lives:", [round(x, 1) for x in summ["half_life_by_layer_head"][top]], "| top head", summ["top_head"], summ["top_head_half_life"], "rank", summ["top_head_half_life_rank_in_layer"])
