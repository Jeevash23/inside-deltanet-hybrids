import sys, json, torch
sys.path.insert(0, "src"); from common import *
from transformers import AutoModelForCausalLM, AutoTokenizer
size = sys.argv[1]; dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
p = f"bulk/models/olmicro-{size}-base/main"
tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
types = m.config.layer_types; ATT = [i for i, t in enumerate(types) if t == "full_attention"]; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
L = 256; seq = random_tokens(16, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if dtype == torch.float32 else 2
def drop():
    with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS], chunk=256) for b in range(0, 16, BS)])
    return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item()
res = {"size": size, "attn_layers": ATT}
def rec(k, v): res[k] = v; print(size, k, round(v, 3) if isinstance(v, float) else v, flush=True)
base = drop(); rec("intact", base)
def conv(i, c): return getattr(m.model.layers[i].linear_attn, f"{c}_conv1d").weight
for i in GDN:
    for c in "qkv":
        w = conv(i, c); keep = w.detach().clone()
        with torch.no_grad(): w[:, :, :3] = 0
        rec(f"frac_L{i}{c}now", drop() / base)
        with torch.no_grad(): w.copy_(keep)
carrier = min(GDN, key=lambda i: res[f"frac_L{i}vnow"]); rec("carrier", carrier)
rec("n_layers_v_below_0.5", sum(res[f"frac_L{i}vnow"] < 0.5 for i in GDN))
w = conv(carrier, "v"); keep = w.detach().clone()
with torch.no_grad(): w[:, :, :2] = 0
rec("frac_carrier_keep_t1", drop() / base)
with torch.no_grad(): w.copy_(keep)
la = m.model.layers[carrier].linear_attn; A = la.A_log.detach().clone()
with torch.no_grad(): la.A_log.fill_(20.0)
rec("frac_carrier_no_memory", drop() / base)
with torch.no_grad(): la.A_log.copy_(A)
# path patching into the first attention layer after the carrier
tgt = min(a for a in ATT if a > carrier); rec("target_attn_layer", tgt)
with torch.no_grad(): w[:, :, :3] = 0
cap = {}; hc = m.model.layers[tgt].input_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
corr = []
with torch.no_grad():
    for b in range(0, 16, BS): m.model(ids[b:b+BS]); corr.append(cap["x"])
hc.remove()
with torch.no_grad(): w.copy_(keep)
att = m.model.layers[tgt].self_attn
for proj in ["q_proj", "k_proj"]:
    st = {"j": 0}; h = getattr(att, proj).register_forward_pre_hook(lambda mod, a: (corr[st["j"]],))
    ls = []
    with torch.no_grad():
        for j, b in enumerate(range(0, 16, BS)): st["j"] = j; ls.append(token_losses(m, ids[b:b+BS], chunk=256))
    h.remove(); ls = torch.cat(ls); rec(f"frac_patch_{proj}_only", (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item() / base)
del corr; torch.cuda.empty_cache()
# induction scores, intact and with the carrier's v conv past taps removed
m.config._attn_implementation = "eager"
for a in ATT: m.model.layers[a].self_attn.config._attn_implementation = "eager"
L2 = 64; s2 = random_tokens(8, L2, seed=999).cuda(); ids2 = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
for cond in ["intact", "carrier_vnow"]:
    if cond != "intact":
        with torch.no_grad(): w[:, :, :3] = 0
    sums = {}
    for b in range(0, 8, 2):  # 2 strings at a time to fit 2.7B; same mean as one batch of 8
        with torch.no_grad(): As = [x for x in m.model(ids2[b:b+2], output_attentions=True).attentions if x is not None]
        for a, Aw in zip(ATT, As): sums[a] = sums.get(a, 0) + Aw.float()[:, :, pos, pos - L2 + 1].sum((0, 2))
        del As; torch.cuda.empty_cache()
    for a in ATT:
        ind = (sums[a] / (8 * L2)).tolist()
        rec(f"ind_{cond}_L{a}", [round(x, 3) for x in ind])
    with torch.no_grad(): w.copy_(keep)
json.dump(res, open(f"results/r7_sizes_{size}.json", "w"), indent=1)
