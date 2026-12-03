import sys, json, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "src"); from common import *
tok, m = load()
GDN = [0, 1, 2, 3, 5, 6, 7, 8]; EOS = 100257
text = open("bulk/data/wikitext103_test.txt").read()
arts = [a for a in text.split("\n = ") if len(a) > 500]
import random; rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx); idx = idx[:len(idx)//2]
stream = []
for j in idx[:200]: stream += tok(arts[j][:3000])["input_ids"] + [EOS]
seqs = torch.tensor([stream[k*1024:(k+1)*1024] for k in range(8)]).cuda()
cap = {}
hooks = []
for i in GDN:
    la = m.model.layers[i].linear_attn
    hooks.append(la.b_proj.register_forward_hook(lambda mod, a, o, i=i: cap.__setitem__(("b", i), o.detach().float())))
    hooks.append(la.a_proj.register_forward_hook(lambda mod, a, o, i=i: cap.__setitem__(("a", i), o.detach().float())))
B = {i: [] for i in GDN}; Al = {i: [] for i in GDN}
with torch.no_grad():
    for s in seqs:
        m.model(s[None])
        for i in GDN:
            la = m.model.layers[i].linear_attn
            beta = cap[("b", i)].sigmoid() * 2
            g = -la.A_log.float().exp() * F.softplus(cap[("a", i)] + la.dt_bias.float())
            B[i].append(beta[0].cpu()); Al[i].append(g[0].exp().cpu())
for h in hooks: h.remove()
ids = seqs.cpu().flatten(); is_eos = ids == EOS
nl = torch.tensor([("\n" in tok.decode([t])) for t in ids.tolist()])
res = {"n_tokens": len(ids), "n_eos": int(is_eos.sum()), "n_newline": int(nl.sum())}
for i in GDN:
    b = torch.cat(B[i]); a = torch.cat(Al[i])  # [T, H]
    for h in range(b.shape[1]):
        res[f"L{i}H{h}"] = dict(beta_mean=b[:, h].mean().item(), frac_beta_gt1=(b[:, h] > 1).float().mean().item(),
            alpha_median=a[~is_eos & ~nl, h].median().item(), alpha_eos_median=a[is_eos, h].median().item(),
            alpha_nl_median=a[nl & ~is_eos, h].median().item())
json.dump(res, open("results/r6_gate_stats.json", "w"), indent=1)
rows = [(k, v) for k, v in res.items() if k.startswith("L")]
fb = np.array([v["frac_beta_gt1"] for k, v in rows]); print("heads with >20% beta>1:", int((fb > 0.2).sum()), "of", len(fb), "max", fb.max().round(3))
ratio = np.array([v["alpha_eos_median"] / max(v["alpha_median"], 1e-9) for k, v in rows])
print("alpha EOS/ordinary ratio: median", np.median(ratio).round(3), "heads with ratio<0.5:", int((ratio < 0.5).sum()))
nlr = np.array([v["alpha_nl_median"] / max(v["alpha_median"], 1e-9) for k, v in rows]); print("alpha newline/ordinary median", np.median(nlr).round(3))
for k, v in rows: print(k, {a: round(b, 3) for a, b in v.items()})
# causal: clamp beta <= 1
def clamp_hooks(layers):
    hs = []
    for i in layers:
        la = m.model.layers[i].linear_attn
        # beta = sigmoid(b)*2 <= 1  <=> b <= 0
        hs.append(la.b_proj.register_forward_hook(lambda mod, a, o: o.clamp(max=0.0)))
    return hs
nat = natural_batches(tok, "explore", T=512, nb=4, bs=4)
L = 256; seq = random_tokens(16, L, seed=L).cuda(); rid = torch.cat([seq, seq], 1)
def evalm():
    with torch.no_grad():
        nlv = torch.cat([token_losses(m, b) for b in nat]).mean().item()
        ls = torch.cat([token_losses(m, rid[b:b+4]) for b in range(0, 16, 4)])
    return dict(nat=nlv, drop=(ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item())
out = {"intact": evalm()}
for name, layers in [("all", GDN)] + [(f"L{i}", [i]) for i in GDN]:
    hs = clamp_hooks(layers); out[f"clamp_{name}"] = evalm()
    for h in hs: h.remove()
for k, v in out.items(): print(k, {a: round(b, 4) for a, b in v.items()})
json.dump(out, open("results/r6_clamp.json", "w"), indent=1)
