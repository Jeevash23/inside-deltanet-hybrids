import sys, json, torch, numpy as np
sys.path.insert(0, "src"); from common import *
tok, m = load()
GDN = [0, 1, 2, 3, 5, 6, 7, 8]
orig = {i: m.model.layers[i].linear_attn.v_conv1d.weight.detach().clone() for i in GDN}
A3 = m.model.layers[3].linear_attn.A_log.detach().clone()
def restore():
    with torch.no_grad():
        for i in GDN: m.model.layers[i].linear_attn.v_conv1d.weight.copy_(orig[i])
        m.model.layers[3].linear_attn.A_log.copy_(A3)
def vconv_keep(i, keep):
    with torch.no_grad():
        w = m.model.layers[i].linear_attn.v_conv1d.weight
        for t in range(4):
            if t not in keep: w[:, :, t] = 0
rng = np.random.default_rng(0)
def boot(x, f=np.mean, n=2000):
    x = np.asarray(x); bs = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res = {}
def rec(k, v): res[k] = v; print(k, v, flush=True)
N = 32
for L in [256, 1024]:
    seq = random_tokens(N, L, seed=50000 + L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if L == 256 else 2
    def drops():
        with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS]) for b in range(0, N, BS)])
        return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).cpu().numpy()
    restore(); base = drops(); rec(f"{L}|intact", dict(drop=float(base.mean()), ci=boot(base)))
    def frac(name, d): rec(f"{L}|{name}", dict(drop=float(d.mean()), frac=float(d.mean() / base.mean()), frac_ci=boot(d / base.mean())))
    restore(); vconv_keep(3, [3]); frac("L3_vconv_now", drops())
    restore(); vconv_keep(3, [3, 2]); frac("L3_vconv_keep_t-1", drops())
    restore()
    with torch.no_grad(): m.model.layers[3].linear_attn.A_log.fill_(20.0)
    frac("L3_no_memory", drops())
    for i in GDN:
        if i == 3: continue
        restore(); vconv_keep(i, [3]); frac(f"L{i}_vconv_now", drops())
    # path patching
    restore(); vconv_keep(3, [3]); cap = {}
    hc = m.model.layers[4].input_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
    corr = []
    with torch.no_grad():
        for b in range(0, N, BS): m.model(ids[b:b+BS]); corr.append(cap["x"])
    hc.remove(); restore()
    att = m.model.layers[4].self_attn
    for proj in ["q_proj", "k_proj"]:
        st = {"j": 0}; h = getattr(att, proj).register_forward_pre_hook(lambda mod, a: (corr[st["j"]],))
        ls = []
        with torch.no_grad():
            for j, b in enumerate(range(0, N, BS)): st["j"] = j; ls.append(token_losses(m, ids[b:b+BS]))
        h.remove(); ls = torch.cat(ls); frac(f"patch_{proj}_only", (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).cpu().numpy())
    restore()
# natural text
nat = natural_batches(tok, "confirm", T=1024, nb=12, bs=2)
def ind_mask(ids):
    """mask[b, t] for predicting token t+1: True if (x[t], x[t+1]) bigram occurred earlier with x[t]'s earlier copy at least 2 back."""
    B, T = ids.shape; M = torch.zeros(B, T - 1, dtype=torch.bool)
    x = ids.cpu().tolist()
    for b in range(B):
        seen = set()
        for t in range(T - 1):
            if (x[b][t], x[b][t + 1]) in seen and t >= 2: M[b, t] = True
            if t >= 1: seen.add((x[b][t - 1], x[b][t]))
    return M
def nat_losses():
    with torch.no_grad(): return [token_losses(m, b).cpu() for b in nat]
restore(); L0 = nat_losses()
masks = [ind_mask(b) for b in nat]
rec("nat|frac_induction_tokens", float(torch.cat([mm.flatten() for mm in masks]).float().mean()))
for name, f in [("L3_vconv_now", lambda: vconv_keep(3, [3])), ("L2_vconv_now", lambda: vconv_keep(2, [3]))]:
    restore(); f(); L1 = nat_losses(); restore()
    di, do = [], []
    for a, b, mk in zip(L0, L1, masks):
        for r in range(a.shape[0]):
            d = (b[r] - a[r]); di.append(d[mk[r]].mean().item()); do.append(d[~mk[r]].mean().item())
    di, do = np.array(di), np.array(do)
    ratio = di.mean() / do.mean()
    idx = [rng.integers(0, len(di), len(di)) for _ in range(2000)]
    rcis = [di[i].mean() / do[i].mean() for i in idx]
    rec(f"nat|{name}", dict(increase_induction=float(di.mean()), ci_ind=boot(di), increase_other=float(do.mean()), ci_other=boot(do),
                            ratio=float(ratio), ratio_ci=[float(np.percentile(rcis, 2.5)), float(np.percentile(rcis, 97.5))], n_seq=len(di)))
json.dump(res, open("results/r4_confirm.json", "w"), indent=1)
