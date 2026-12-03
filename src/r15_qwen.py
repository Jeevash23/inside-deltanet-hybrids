"""Round 15. Same lesions as rounds 7 and 8, on Qwen3.5 base models (GDN + gated attention with partial RoPE).
Usage: r15_qwen.py <0.8B|2B> [explore|confirm] [carrier_layer carrier_conv]
Qwen3.5 has ONE depthwise conv over the concatenated [q | k | v] channels, pre-norm only, beta in (0, 1)."""
import sys, json, torch, numpy as np
sys.path.insert(0, "src"); from common import random_tokens, token_losses
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

size = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "explore"
p = f"bulk/models/Qwen3.5-{size}-Base"
cfg = AutoConfig.from_pretrained(p); tcfg = getattr(cfg, "text_config", cfg)
dtype = torch.float32 if size == "0.8B" else torch.bfloat16
m = Qwen3_5ForCausalLM.from_pretrained(p, config=tcfg, dtype=dtype, device_map="cuda", attn_implementation="eager",
                                       key_mapping={r"^model\.language_model\.": "model."}).eval()
types = tcfg.layer_types; ATT = [i for i, t in enumerate(types) if t == "full_attention"]; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
kd = tcfg.linear_key_head_dim * tcfg.linear_num_key_heads; vdim = tcfg.linear_value_head_dim * tcfg.linear_num_value_heads
SL = {"q": slice(0, kd), "k": slice(kd, 2 * kd), "v": slice(2 * kd, 2 * kd + vdim)}
def convw(i): return m.model.layers[i].linear_attn.conv1d.weight  # [C, 1, 4], tap 3 = current, 2 = t-1

L = 256; N = 16
seed = L if mode == "explore" else 70000 + L
seq = random_tokens(N, L, seed=seed).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if dtype == torch.float32 else 2
rng = np.random.default_rng(0)
def boot(x): x = np.asarray(x); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
def drops(pre=None):
    out = []
    with torch.no_grad():
        for j, b in enumerate(range(0, N, BS)):
            if pre: pre(j)
            out.append(token_losses(m, ids[b:b+BS], chunk=256))
    ls = torch.cat(out).float(); return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).cpu().numpy()
res = {"size": size, "mode": mode, "attn_layers": ATT, "n_layers": len(types)}
base = drops(); res["intact"] = float(base.mean()); print(size, "intact drop", round(float(base.mean()), 3), flush=True)
def rec(k, d):
    if isinstance(d, np.ndarray): res[k] = dict(frac=float(d.mean() / base.mean()), ci=boot(d / base.mean())); v = res[k]["frac"]
    else: res[k] = d; v = d
    print(size, k, round(v, 3) if isinstance(v, float) else v, flush=True)

class Lesion:
    """Zero conv taps. items = [(layer, conv, taps)], taps e.g. slice(0, 3) = all history, slice(0, 2) = keep t-1."""
    def __init__(self, items): self.items = items; self.keep = {}
    def __enter__(self):
        with torch.no_grad():
            for i, c, t in self.items:
                w = convw(i)
                if i not in self.keep: self.keep[i] = w.detach().clone()
                w[SL[c], :, t] = 0
    def __exit__(self, *a):
        with torch.no_grad():
            for i, k in self.keep.items(): convw(i).copy_(k)
class NoMemory:
    def __init__(self, layers): self.layers = layers; self.keep = {}
    def __enter__(self):
        with torch.no_grad():
            for i in self.layers: la = m.model.layers[i].linear_attn; self.keep[i] = la.A_log.detach().clone(); la.A_log.fill_(20.0)
    def __exit__(self, *a):
        with torch.no_grad():
            for i, k in self.keep.items(): m.model.layers[i].linear_attn.A_log.copy_(k)
H = slice(0, 3)

def attn_scores(tag):
    """Induction (t -> t-L2+1) and previous-token (t -> t-1) scores per head of every attention layer."""
    L2 = 64; s2 = random_tokens(8, L2, seed=999).cuda(); x = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
    with torch.no_grad(): As = [a for a in m(x, output_attentions=True).attentions if a is not None]
    for a, Aw in zip(ATT, As):
        Aw = Aw.float()
        res[f"ind_{tag}_L{a}"] = [round(v, 3) for v in Aw[:, :, pos, pos - L2 + 1].mean((0, 2)).tolist()]
        res[f"prev_{tag}_L{a}"] = [round(v, 3) for v in Aw[:, :, pos, pos - 1].mean((0, 2)).tolist()]
    print(size, tag, "max induction per attn layer", {a: max(res[f"ind_{tag}_L{a}"]) for a in ATT},
          "max prev-token", {a: max(res[f"prev_{tag}_L{a}"]) for a in ATT}, flush=True)

if mode == "explore":
    attn_scores("intact")
    # route A test: all conv history in all GDN layers, and all memory
    with Lesion([(i, c, H) for i in GDN for c in "qkv"]): rec("all_gdn_conv_history", drops()); attn_scores("all_conv_history_off")
    with NoMemory(GDN): rec("all_gdn_no_memory", drops())
    for c in "qkv":
        with Lesion([(i, c, H) for i in GDN]): rec(f"all_gdn_{c}_history", drops())
    # per layer, per conv
    for i in GDN:
        for c in "qkv":
            with Lesion([(i, c, H)]): rec(f"L{i}{c}_history", drops())
    cands = sorted(((res[f"L{i}{c}_history"]["frac"], i, c) for i in GDN for c in "qkv"))
    rec("top5_layer_conv", [(round(f, 3), i, c) for f, i, c in cands[:5]])
    car_i, car_c = cands[0][1], cands[0][2]
else:
    car_i, car_c = int(sys.argv[3]), sys.argv[4]
    with Lesion([(i, c, H) for i in GDN for c in "qkv"]): rec("all_gdn_conv_history", drops())
    with NoMemory(GDN): rec("all_gdn_no_memory", drops())

rec("carrier", [car_i, car_c])
with Lesion([(car_i, car_c, H)]): rec("carrier_history", drops())
with Lesion([(car_i, car_c, slice(0, 2))]): rec("carrier_keep_t1", drops())
with NoMemory([car_i]): rec("carrier_no_memory", drops())
with Lesion([(car_i, car_c, H)]), NoMemory([car_i]): rec("carrier_history_and_no_memory", drops())
later = [a for a in ATT if a > car_i]
if later:
    tgt = later[0]; res["target_attn"] = tgt
    cap = {}; hc = m.model.layers[tgt].input_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
    corr = []
    with Lesion([(car_i, car_c, H)]), torch.no_grad():
        for b in range(0, N, BS): m.model(ids[b:b+BS]); corr.append(cap["x"])
    hc.remove()
    att = m.model.layers[tgt].self_attn
    for proj in ["q_proj", "k_proj", "v_proj"]:
        st = {"j": 0}; h = getattr(att, proj).register_forward_pre_hook(lambda mod, a: (corr[st["j"]],))
        rec(f"patch_{proj}_only", drops(pre=lambda j: st.__setitem__("j", j))); h.remove()
    del corr
if mode == "explore":
    with Lesion([(car_i, car_c, H)]): attn_scores("carrier_off")
json.dump(res, open(f"results/r15_qwen_{size}_{mode}.json", "w"), indent=1)
