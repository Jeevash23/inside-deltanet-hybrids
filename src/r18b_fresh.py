"""Round 18b. Round 18 on unused strings (seeds 180256 and 18999), saving first- and second-copy losses so shares can be
given against the lesioned run's own baseline and against the intact baseline. Usage: r18b_fresh.py <qwen-0.8B|qwen-2B|450m|2.7b>"""
import sys, json, torch, numpy as np
sys.path.insert(0, "src"); from common import random_tokens, token_losses
from transformers import AutoModelForCausalLM, AutoConfig, Qwen3_5ForCausalLM
name = sys.argv[1]
if name.startswith("qwen"):
    size = name.split("-")[1]; p = f"bulk/models/Qwen3.5-{size}-Base"; tcfg = AutoConfig.from_pretrained(p).text_config
    dtype = torch.float32 if size == "0.8B" else torch.bfloat16
    m = Qwen3_5ForCausalLM.from_pretrained(p, config=tcfg, dtype=dtype, device_map="cuda", attn_implementation="eager",
                                           key_mapping={r"^model\.language_model\.": "model."}).eval()
    kd = tcfg.linear_key_head_dim * tcfg.linear_num_key_heads
    def vrows(i): return m.model.layers[i].linear_attn.conv1d.weight, slice(2 * kd, None)
    types = tcfg.layer_types
else:
    size = name; dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{size}-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
    m.config._attn_implementation = "eager"
    def vrows(i): return m.model.layers[i].linear_attn.v_conv1d.weight, slice(None)
    types = m.config.layer_types
ATT = [i for i, t in enumerate(types) if t == "full_attention"]
if not name.startswith("qwen"):
    for a in ATT: m.model.layers[a].self_attn.config._attn_implementation = "eager"
EARLY, LATE = {"qwen-0.8B": (10, 14), "qwen-2B": (10, 14), "450m": (3, 8), "2.7b": (13, 18)}[name]
L = 256; N = 16; seq = random_tokens(N, L, seed=180000 + L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if dtype == torch.float32 else 2
def losses():
    """Per-string mean loss on the first copy and on the second copy."""
    with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS], chunk=256) for b in range(0, N, BS)]).float()
    return ls[:, :L-1].mean(1).cpu().numpy(), ls[:, L:2*L-1].mean(1).cpu().numpy()
class V:
    def __init__(self, layers): self.layers = layers; self.keep = []
    def __enter__(self):
        with torch.no_grad():
            for i in self.layers: w, sl = vrows(i); self.keep.append((w, w.detach().clone())); w[sl, :, :3] = 0
    def __exit__(self, *a):
        with torch.no_grad():
            for w, k in self.keep: w.copy_(k)
L2 = 64; s2 = random_tokens(8, L2, seed=18999).cuda(); x2 = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
def induction():
    sums = {}
    for b in range(0, 8, 2):
        with torch.no_grad(): As = [a for a in m.model(x2[b:b+2], output_attentions=True).attentions if a is not None]
        for a, Aw in zip(ATT, As): sums[a] = sums.get(a, 0) + Aw.float()[:, :, pos, pos - L2 + 1].sum((0, 2))
        del As
    return {a: round(float((sums[a] / (8 * L2)).max()), 3) for a in ATT}
class NoMemory:
    def __init__(self, i): self.i = i
    def __enter__(self):
        la = m.model.layers[self.i].linear_attn; self.keep = la.A_log.detach().clone()
        with torch.no_grad(): la.A_log.fill_(20.0)
    def __exit__(self, *a):
        with torch.no_grad(): m.model.layers[self.i].linear_attn.A_log.copy_(self.keep)
class KeepT1:
    def __init__(self, i): self.i = i
    def __enter__(self):
        w, sl = vrows(self.i); self.w = w; self.keep = w.detach().clone()
        with torch.no_grad(): w[sl, :, :2] = 0
    def __exit__(self, *a):
        with torch.no_grad(): self.w.copy_(self.keep)
rng = np.random.default_rng(0)
def shares(l1, l2):
    """Share of the intact drop kept, with paired bootstrap over strings. own = lesioned run's own first-copy baseline."""
    out = {}
    for tag, num in (("own", l1 - l2), ("intact_base", I1 - l2)):
        den = I1 - I2; bs = []
        for _ in range(2000):
            j = rng.integers(0, N, N); bs.append(num[j].mean() / den[j].mean())
        out[tag] = dict(share=float(num.mean() / den.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    out["first_copy_loss"] = float(l1.mean()); out["second_copy_loss"] = float(l2.mean())
    return out
I1, I2 = losses()
res = {"model": name, "early": EARLY, "late": LATE, "intact_first": float(I1.mean()), "intact_second": float(I2.mean()),
       "intact_drop": float((I1 - I2).mean()), "ind_intact": induction()}
print(name, "intact first", round(res["intact_first"], 3), "second", round(res["intact_second"], 3), "ind", res["ind_intact"], flush=True)
conds = {"early_off": V([EARLY]), "late_off": V([LATE]), "both_off": V([EARLY, LATE]), "late_no_memory": NoMemory(LATE), "late_keep_t1": KeepT1(LATE)}
if name == "2.7b": conds.update({"L8_off": V([8]), "L7_off": V([7]), "L10_off": V([10])})
for k, cm in conds.items():
    with cm: res[k] = shares(*losses()); res[k]["ind"] = induction()
    print(name, k, "own", round(res[k]["own"]["share"], 3), "intact-base", round(res[k]["intact_base"]["share"], 3),
          "2nd-copy loss", round(res[k]["second_copy_loss"], 3), "ind", res[k]["ind"], flush=True)
json.dump(res, open(f"results/r18b_fresh_{name}.json", "w"), indent=1)
