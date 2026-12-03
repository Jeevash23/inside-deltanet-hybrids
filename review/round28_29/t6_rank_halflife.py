"""Review test 6 (CPU). (a) r29_component.rank_cut is per head: against a per-head loop on a random tensor.
(b) 275M, round 25 passages: the 'natural half-life' in round 29 is ln 2 / mean(-g), the gate's decay alone. The delta rule also overwrites:
S_t = (I - beta_t k_t k_t^T) e^{g_t} S_{t-1} + write. Here the convention component (state after spaced prefix - state after plain prefix, one passage)
is pushed through the erase-and-decay operators of n tokens of another novel's plain text (starting 64 tokens in), and what is left is compared with the gate-only figure."""
import sys, ast, math
sys.path.insert(0, "review/round28_29"); import rv28
import torch, numpy as np
src = open("src/r29_component.py").read(); ns = {"torch": torch}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name == "rank_cut": exec(ast.get_source_segment(src, node), ns)
rank_cut = ns["rank_cut"]; torch.manual_seed(0); D = torch.randn(1, 8, 32, 48)
for r in (1, 2, 4, 8):
    got = rank_cut(D, r); worst = 0.0
    for h in range(8):
        U, s, Vh = torch.linalg.svd(D[0, h], full_matrices=False); ref = (U[:, :r] * s[:r]) @ Vh[:r]; worst = max(worst, float((got[0, h] - ref).abs().max()))
        assert int(torch.linalg.matrix_rank(got[0, h], tol=1e-4)) == r
    print(f"(a) rank_cut r={r}: every head has rank {r}; max diff from per-head best rank-{r} approximation {worst:.1e}")
from r29_common import K, FORMS, texts
X = rv28.setup("275m"); m = X.m; P = texts("fiction_new", "r25_texts.json"); last = X.last; REC = {}
for i in last:
    la = m.model.layers[i].linear_attn; inner = la.chunk_gated_delta_rule
    def w(q, k, v, g=None, beta=None, _inner=inner, _i=i, **kw):
        if REC.get("on"): REC[_i] = (k.detach().clone(), g.detach().clone(), beta.detach().clone())
        return _inner(q, k, v, g=g, beta=beta, **kw)
    la.chunk_gated_delta_rule = w
def ops(pi):
    c = X.cut(P[pi]); pb = X.prefix(P[pi], c, "plain"); REC["on"] = True; cap, g = X.capture(pb, want_g=True); REC["on"] = False
    return {i: REC[i] for i in last}, cap, g, X.capture(X.prefix(P[pi], c, "spaced")), X.capture(X.prefix(P[pi], c, "tilde"))
res = []; OFF = 64; NS = (16, 64, 150, 320)
for src_p, op_p in ((0, 4), (4, 8), (8, 12), (12, 0)):
    _, SB, _, SA, ST_ = ops(src_p); O, _, g_script, _, _ = ops(op_p)
    for i in last:
        k, g, beta = O[i]; k = k[0].double(); g = g[0].double(); beta = beta[0].double(); k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)   # [T,H,dk], [T,H]
        assert float((g.mean(0).float() - g_script[i]).abs().max()) < 1e-5                         # the script's mean g is this g
        for cv, SS in (("spaced", SA), ("tilde", ST_)):
            Dl = (SS[i] - SB[i])[0].double(); S = Dl.clone(); n0 = Dl.flatten(1).norm(dim=1); keep = {}
            for t in range(OFF, K):                                                              # skip the first OFF tokens of the other passage (start-of-text decay)
                S = S * g[t].exp()[:, None, None]; S = S - beta[t][:, None, None] * k[t][:, :, None] * torch.einsum("hk,hkv->hv", k[t], S)[:, None, :]
                if t + 1 - OFF in NS: keep[t + 1 - OFF] = (S.flatten(1).norm(dim=1) / n0)
            gate = {n: g[OFF:OFF + n].sum(0).exp() for n in keep}; hl_gate = math.log(2) / (-g.mean(0)).clamp_min(1e-9); hl_late = math.log(2) / (-g[OFF:].mean(0)).clamp_min(1e-9)
            for h in range(g.shape[1]): res.append(dict(src=src_p, layer=i, head=h, conv=cv, share_norm=float(n0[h] ** 2 / (n0 ** 2).sum()), hl_gate=float(hl_gate[h]), hl_late=float(hl_late[h]), first16=float(g[:16, h].sum().exp()), **{f"gate{n}": float(gate[n][h]) for n in keep}, **{f"left{n}": float(keep[n][h]) for n in keep}))
for cv in ("spaced", "tilde"):
    print(f"(b) {cv}: per layer, the two heads holding most of the component's squared norm (mean over 4 passage pairs). gate-only half-life as round 29 computes it; share of the component's norm left after n tokens of other plain text: gate only / with the delta rule's overwriting")
    for i in last:
        R = [r for r in res if r["layer"] == i and r["conv"] == cv]; H = sorted(range(8), key=lambda h: -np.mean([r["share_norm"] for r in R if r["head"] == h]))[:2]
        for h in H:
            rr = [r for r in R if r["head"] == h]; mean = lambda k_: float(np.mean([r[k_] for r in rr]))
            print(f"   layer {i} head {h}: norm share in layer {mean('share_norm'):.2f}, gate half-life {np.median([r['hl_gate'] for r in rr]):6.0f} tok (positions 64 on: {np.median([r['hl_late'] for r in rr]):6.0f}; gate keeps {mean('first16'):.2f} over the first 16 tokens of a prefix) | " + " | ".join(f"n={n}: {mean(f'gate{n}'):.2f} / {mean(f'left{n}'):.2f}" for n in NS))
