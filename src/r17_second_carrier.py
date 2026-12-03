"""Round 17. Second carrier. With the main carrier's v history removed, remove each other DeltaNet layer's v history too.
Usage: r17_second_carrier.py <olmicro size | qwen-0.8B | qwen-2B>. Repeated random strings, L = 256, seed 256 (exploration)."""
import sys, json, torch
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
    types = tcfg.layer_types; CARRIER = json.load(open(f"results/r15_qwen_{size}_explore.json"))["carrier"][0]
else:
    size = name; dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{size}-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
    m.config._attn_implementation = "eager"
    def vrows(i): return m.model.layers[i].linear_attn.v_conv1d.weight, slice(None)
    types = m.config.layer_types; CARRIER = {"275m": 3, "450m": 8, "810m": 8, "1.4b": 13, "2.7b": 18}[size]
ATT = [i for i, t in enumerate(types) if t == "full_attention"]; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
if not name.startswith("qwen"):
    for a in ATT: m.model.layers[a].self_attn.config._attn_implementation = "eager"
L = 256; N = 16; seq = random_tokens(N, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if dtype == torch.float32 else 2
def drop():
    with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS], chunk=256) for b in range(0, N, BS)]).float()
    return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item()
class V:
    def __init__(self, layers): self.layers = layers; self.keep = []
    def __enter__(self):
        with torch.no_grad():
            for i in self.layers: w, sl = vrows(i); self.keep.append((w, w.detach().clone())); w[sl, :, :3] = 0
    def __exit__(self, *a):
        with torch.no_grad():
            for w, k in self.keep: w.copy_(k)
def induction():
    L2 = 64; s2 = random_tokens(8, L2, seed=999).cuda(); x = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda(); sums = {}
    for b in range(0, 8, 2):
        with torch.no_grad(): As = [a for a in m.model(x[b:b+2], output_attentions=True).attentions if a is not None]
        for a, Aw in zip(ATT, As): sums[a] = sums.get(a, 0) + Aw.float()[:, :, pos, pos - L2 + 1].sum((0, 2))
        del As
    return {a: round(float((sums[a] / (8 * L2)).max()), 3) for a in ATT}
base = drop(); res = {"model": name, "carrier": CARRIER, "intact": base}
with V([CARRIER]): res["carrier_only"] = drop() / base
print(name, "carrier only", round(res["carrier_only"], 3), flush=True)
pair = {}
for i in GDN:
    if i == CARRIER: continue
    with V([CARRIER, i]): pair[i] = drop() / base
res["carrier_plus"] = pair; second = min(pair, key=pair.get); res["second"] = second
print(name, "carrier plus each", {i: round(v, 3) for i, v in pair.items()}, "| second", second, flush=True)
with V([second]): res["second_only"] = drop() / base; res["ind_second_off"] = induction()
res["ind_intact"] = induction()
with V([CARRIER]): res["ind_carrier_off"] = induction()
with V([CARRIER, second]): res["ind_both_off"] = induction()
for k in ["second_only", "ind_intact", "ind_carrier_off", "ind_second_off", "ind_both_off"]: print(name, k, res[k], flush=True)
json.dump(res, open(f"results/r17_second_carrier_{name}.json", "w"), indent=1)
