import sys, json, torch
sys.path.insert(0, "src"); from common import *
from transformers import AutoModelForCausalLM
size = sys.argv[1]; CARRIER, KEY = {"275m": (3, 5), "450m": (8, 5), "810m": (8, 2), "1.4b": (13, 6)}.get(size) or (carrier_of(size), key_head_of(size))
dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{size}-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
nvh, vd = m.config.linear_num_value_heads, m.config.linear_value_head_dim
L = 256; seq = random_tokens(16, L, seed=90000 + L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if dtype == torch.float32 else 2
def drop():
    with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS], chunk=256) for b in range(0, 16, BS)])
    return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item()
base = drop(); w = m.model.layers[CARRIER].linear_attn.v_conv1d.weight; keep = w.detach().clone()
with torch.no_grad():
    for h in range(nvh):
        if h != KEY: w[h * vd:(h + 1) * vd, :, :3] = 0
only_key = drop() / base
with torch.no_grad(): w.copy_(keep); w[:, :, :3] = 0
none = drop() / base
with torch.no_grad(): w.copy_(keep)
res = dict(size=size, carrier=CARRIER, key_head=KEY, only_key_head_taps=only_key, no_taps=none)
print(size, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
json.dump(res, open(f"results/r13_one_head_confirm_{size}.json", "w"), indent=1)
