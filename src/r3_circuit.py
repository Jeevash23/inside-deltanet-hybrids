import sys, json, torch
sys.path.insert(0, "src"); from common import *
tok, m = load()
d = torch.load("results/means_275m_main.pt"); means, head_means = d["means"], d["head_means"]
GDN = [0, 1, 2, 3, 5, 6, 7, 8]
orig = {i: m.model.layers[i].linear_attn.v_conv1d.weight.detach().clone() for i in GDN}
def restore():
    with torch.no_grad():
        for i in GDN: m.model.layers[i].linear_attn.v_conv1d.weight.copy_(orig[i])
def vconv_keep(i, keep):  # keep = list of taps to keep among 0..3 (3 = current, 2 = t-1, 1 = t-2, 0 = t-3)
    with torch.no_grad():
        w = m.model.layers[i].linear_attn.v_conv1d.weight
        for t in range(4):
            if t not in keep: w[:, :, t] = 0
L = 256; seq = random_tokens(16, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4
def drop(extra=None):
    with torch.no_grad():
        ls = torch.cat([token_losses(m, ids[b:b+BS]) for b in range(0, 16, BS)])
    d = ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)
    return dict(drop=d.mean().item(), sd=d.std().item())
res = {}
def rec(k, v): res[k] = v; print(k, {a: round(b, 3) for a, b in v.items()}, flush=True)
restore(); rec("intact", drop())
for i in GDN:
    restore(); vconv_keep(i, [3]); rec(f"A|vconv_now_L{i}", drop())
for keep, name in [([3, 2], "t-1"), ([3, 1], "t-2"), ([3, 0], "t-3"), ([3, 2, 1], "t-1,t-2")]:
    restore(); vconv_keep(3, keep); rec(f"B|L3_keep_{name}", drop())
restore()
for h in range(8):
    with Ablate(m, {3: ("heads", [h])}, head_means=head_means): rec(f"C|L3_head{h}", drop())
# D. path patching into layer 4 projections
captured = {}
def cap(mod, inp, out): captured["x"] = out.detach()
restore(); vconv_keep(3, [3])
hcap = m.model.layers[4].input_layernorm.register_forward_hook(cap)
corr = []
with torch.no_grad():
    for b in range(0, 16, BS): m.model(ids[b:b+BS]); corr.append(captured["x"])
hcap.remove(); restore()
att = m.model.layers[4].self_attn
for proj in ["q_proj", "k_proj", "v_proj", "attn_gate"]:
    state = {"b": 0}
    def pre(mod, args): return (corr[state["b"]],)
    h = getattr(att, proj).register_forward_pre_hook(pre)
    with torch.no_grad():
        ls = []
        for j, b in enumerate(range(0, 16, BS)):
            state["b"] = j; ls.append(token_losses(m, ids[b:b+BS]))
    h.remove(); ls = torch.cat(ls)
    d = ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)
    rec(f"D|patch_L4_{proj}_only", dict(drop=d.mean().item(), sd=d.std().item()))
# E. induction score of layer-4 heads with and without layer-3 v conv past taps
m.config._attn_implementation = "eager"; att.config._attn_implementation = "eager"
L2 = 64; s2 = random_tokens(8, L2, seed=999).cuda(); ids2 = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
for cond in ["intact", "L3_vconv_now"]:
    restore()
    if cond != "intact": vconv_keep(3, [3])
    with torch.no_grad(): A = [a for a in m(ids2, output_attentions=True).attentions if a is not None][0].float()
    ind = A[:, :, pos, pos - L2 + 1].mean((0, 2))
    rec(f"E|{cond}", {f"L4H{h}": ind[h].item() for h in range(8)})
restore()
json.dump(res, open("results/r3_circuit.json", "w"), indent=1)
