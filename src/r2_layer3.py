import sys, json, torch
sys.path.insert(0, "src"); from common import *
tok, m = load()
means = torch.load("results/means_275m_main.pt")["means"]
gdn = m.model.layers[3].linear_attn
orig = {n: p.detach().clone() for n, p in gdn.named_parameters()}
def restore():
    with torch.no_grad():
        for n, p in gdn.named_parameters(): p.copy_(orig[n])
def conv_now_only(which):
    with torch.no_grad():
        for w in which: getattr(gdn, f"{w}_conv1d").weight[:, :, :3] = 0
def no_memory():
    with torch.no_grad(): gdn.A_log.fill_(20.0)
conds = {"none": lambda: None, "conv_now_qkv": lambda: conv_now_only("qkv"), "conv_now_q": lambda: conv_now_only("q"),
         "conv_now_k": lambda: conv_now_only("k"), "conv_now_v": lambda: conv_now_only("v"), "no_memory": no_memory,
         "no_memory+conv_now_qkv": lambda: (no_memory(), conv_now_only("qkv"))}
res = {}
for L in [64, 1024]:
    seq = random_tokens(16, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1)
    bs = 16 if L <= 64 else 2
    for name, f in conds.items():
        restore(); f()
        with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+bs]) for b in range(0, 16, bs)])
        d = (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1))
        res[f"{L}|{name}"] = dict(drop=d.mean().item(), sd=d.std().item(), second=ls[:, L:2*L-1].mean().item())
        print(L, name, {k: round(v, 3) for k, v in res[f'{L}|{name}'].items()}, flush=True)
    restore()
nat = natural_batches(tok, "explore", T=512, nb=3, bs=4)
for name, f in conds.items():
    restore(); f()
    with torch.no_grad(): res[f"nat|{name}"] = torch.cat([token_losses(m, b) for b in nat]).mean().item()
    print("nat", name, round(res[f"nat|{name}"], 3), flush=True)
restore()
# attention patterns in layers 4 and 9 (eager attention to get weights)
m.config._attn_implementation = "eager"
for i in ATTN: m.model.layers[i].self_attn.config._attn_implementation = "eager"
L = 64; seq = random_tokens(8, L, seed=999).cuda(); ids = torch.cat([seq, seq], 1)
with torch.no_grad(): out = m(ids, output_attentions=True)
pos = torch.arange(L, 2 * L).cuda()
for i in ATTN:
    A = out.attentions[i].float()  # [B, H, T, T]
    ind = A[:, :, pos, pos - L + 1].mean((0, 2)); dup = A[:, :, pos, pos - L].mean((0, 2))
    prev = A[:, :, pos, pos - 1].mean((0, 2)); bos = A[:, :, pos, 0].mean((0, 2)); self_ = A[:, :, pos, pos].mean((0, 2))
    for h in range(8):
        r = dict(induction=ind[h].item(), duplicate=dup[h].item(), prev=prev[h].item(), first=bos[h].item(), self=self_[h].item())
        res[f"attn|L{i}H{h}"] = r; print(f"L{i}H{h}", {k: round(v, 3) for k, v in r.items()}, flush=True)
json.dump(res, open("results/r2_layer3.json", "w"), indent=1)
