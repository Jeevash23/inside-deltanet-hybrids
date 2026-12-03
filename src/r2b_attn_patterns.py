import sys, json, torch
sys.path.insert(0, "src"); from common import *
tok, m = load()
m.config._attn_implementation = "eager"
for i in ATTN: m.model.layers[i].self_attn.config._attn_implementation = "eager"
L = 64; seq = random_tokens(8, L, seed=999).cuda(); ids = torch.cat([seq, seq], 1)
with torch.no_grad(): out = m(ids, output_attentions=True)
print("n attentions", len(out.attentions), [a.shape for a in out.attentions if a is not None][:3])
atts = [a for a in out.attentions if a is not None]
pos = torch.arange(L, 2 * L).cuda()
res = {}
for i, A in zip(ATTN, atts):
    A = A.float()
    ind = A[:, :, pos, pos - L + 1].mean((0, 2)); dup = A[:, :, pos, pos - L].mean((0, 2))
    prev = A[:, :, pos, pos - 1].mean((0, 2)); first = A[:, :, pos, 0].mean((0, 2)); self_ = A[:, :, pos, pos].mean((0, 2))
    for h in range(8):
        r = dict(induction=ind[h].item(), duplicate=dup[h].item(), prev=prev[h].item(), first=first[h].item(), self=self_[h].item())
        res[f"L{i}H{h}"] = r; print(f"L{i}H{h}", {k: round(v, 3) for k, v in r.items()}, flush=True)
json.dump(res, open("results/r2b_attn_patterns.json", "w"), indent=1)
