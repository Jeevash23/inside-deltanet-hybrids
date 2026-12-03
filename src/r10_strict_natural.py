import sys, json, random, torch, numpy as np
sys.path.insert(0, "src"); from common import *
tok, m = load()
text = open("bulk/data/wikitext103_validation.txt").read()   # amended data, see prereg amendment
stream = tok(text)["input_ids"]
seqs = [stream[k*1024:(k+1)*1024] for k in range(48)]
def strict_mask(x):
    T = len(x); M = torch.zeros(T - 1, dtype=torch.bool); cnt = {}
    for t in x: cnt[t] = cnt.get(t, 0) + 1
    first = {}
    for t in range(T - 1):
        A = x[t]
        if A > 1000 and cnt[A] <= 2 and A in first and t - first[A] >= 32 and x[first[A] + 1] == x[t + 1]: M[t] = True
        if A not in first: first[A] = t
    return M
orig = {i: m.model.layers[i].linear_attn.v_conv1d.weight.detach().clone() for i in [2, 3]}
def setnow(i):
    with torch.no_grad(): m.model.layers[i].linear_attn.v_conv1d.weight[:, :, :3] = 0
def restore():
    with torch.no_grad():
        for i, w in orig.items(): m.model.layers[i].linear_attn.v_conv1d.weight.copy_(w)
def L(s):
    with torch.no_grad(): return token_losses(m, torch.tensor([s]).cuda())[0].cpu()
base = [L(s) for s in seqs]; masks = [strict_mask(s) for s in seqs]
res = {"n_seq": len(seqs), "n_strict_tokens": int(sum(mk.sum() for mk in masks)), "seq_with_strict": int(sum(mk.any() for mk in masks))}
rng2 = np.random.default_rng(0)
for lay in [3, 2]:
    restore(); setnow(lay); lo = [L(s) for s in seqs]; restore()
    di, do, w = [], [], []
    for a, b, mk in zip(base, lo, masks):
        if mk.any(): di.append((b - a)[mk].mean().item()); do.append((b - a)[~mk].mean().item()); w.append(int(mk.sum()))
    di, do = np.array(di), np.array(do)
    rat = [di[i].mean() / do[i].mean() for i in [rng2.integers(0, len(di), len(di)) for _ in range(2000)]]
    res[f"L{lay}"] = dict(rise_strict=float(di.mean()), rise_other=float(do.mean()), ratio=float(di.mean() / do.mean()),
                         ratio_ci=[float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))],
                         base_loss_strict=float(np.mean([a[mk].mean().item() for a, mk in zip(base, masks) if mk.any()])))
    print(lay, res[f"L{lay}"], flush=True)
print(res); json.dump(res, open("results/r10_strict_natural.json", "w"), indent=1)
