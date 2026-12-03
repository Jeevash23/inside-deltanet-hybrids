import sys, json, torch
sys.path.insert(0, "src"); from common import *
from transformers import AutoModelForCausalLM
size = sys.argv[1]; CARRIER = {"275m": 3, "450m": 8, "810m": 8, "1.4b": 13}.get(size) or carrier_of(size)
dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{size}-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
types = m.config.layer_types; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
nvh, vd = m.config.linear_num_value_heads, m.config.linear_value_head_dim
score = {}
for i in GDN:
    w = m.model.layers[i].linear_attn.v_conv1d.weight.detach().float()[:, 0, :]  # [C, 4], tap 3 = current, 2 = t-1
    for h in range(nvh):
        c = w[h * vd:(h + 1) * vd]; score[f"L{i}H{h}"] = (c[:, 2].norm() / c[:, 3].norm()).item()
ranked = sorted(score.items(), key=lambda kv: -kv[1])
res = {"size": size, "carrier": CARRIER, "top5_shift": ranked[:5], "carrier_layer_scores": {k: v for k, v in score.items() if k.startswith(f"L{CARRIER}H")}}
L = 256; seq = random_tokens(16, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if dtype == torch.float32 else 2
def drop():
    with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS], chunk=256) for b in range(0, 16, BS)])
    return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item()
base = drop(); w = m.model.layers[CARRIER].linear_attn.v_conv1d.weight; keep = w.detach().clone(); lesion = {}
for h in range(nvh):
    with torch.no_grad(): w[h * vd:(h + 1) * vd, :, :3] = 0
    lesion[h] = drop() / base
    with torch.no_grad(): w.copy_(keep)
res["head_lesion_share_kept"] = lesion
res["P1_top_head_in_carrier"] = ranked[0][0].startswith(f"L{CARRIER}H")
top_in_layer = max(range(nvh), key=lambda h: score[f"L{CARRIER}H{h}"]); worst = min(lesion, key=lesion.get)
res["P2"] = dict(top_shift_head=top_in_layer, most_damaging_head=worst, match=top_in_layer == worst)
print(size, "top5", [(k, round(v, 2)) for k, v in ranked[:5]], "| lesion", {h: round(v, 2) for h, v in lesion.items()}, "| P1", res["P1_top_head_in_carrier"], "P2", res["P2"], flush=True)
json.dump(res, open(f"results/r11_weights_heads_{size}.json", "w"), indent=1)
