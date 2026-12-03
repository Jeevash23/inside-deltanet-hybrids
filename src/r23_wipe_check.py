"""Round 23 (a check, not a new claim). The review found that the A_log = 20 wipe can leave single tokens unwiped through float32
rounding. Compare it with the extra-forgetting wipe (g - 60) on the carrier layer and on all DeltaNet layers, on round 18b's strings.
Usage: r23_wipe_check.py <name>"""
import sys, json, torch, numpy as np
sys.path.insert(0, "src"); from r19_common import *
from common import random_tokens
name = sys.argv[1]; tok, m, info = load_any(name); GDN = info["gdn"]
CAR = {"275m": 3, "450m": 8, "810m": 8, "1.4b": 13, "2.7b": 18, "qwen-0.8B": 14, "qwen-2B": 14}[name]
EXTRA = {"c": 0.0, "on": set(), "cur": -1}
def wrap(fn, layer=None):
    def inner(*a, g=None, **kw):
        i = EXTRA["cur"] if layer is None else layer
        return fn(*a, g=g - (EXTRA["c"] if i in EXTRA["on"] else 0.0), **kw)
    return inner
if name.startswith("qwen"):
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    Q.torch_chunk_gated_delta_rule = wrap(Q.torch_chunk_gated_delta_rule)
    for i in GDN: m.model.layers[i].linear_attn.register_forward_pre_hook(lambda mod, a, i=i: EXTRA.__setitem__("cur", i))
else:
    for i in GDN: la = m.model.layers[i].linear_attn; la.chunk_gated_delta_rule = wrap(la.chunk_gated_delta_rule, i)
L = 256; N = 16; seq = random_tokens(N, L, seed=180000 + L).cuda(); ids = torch.cat([seq, seq], 1); BS = 1 if name in ("1.4b", "2.7b", "qwen-2B") else 2
def run(layers=(), c=0.0):
    EXTRA["on"] = set(layers); EXTRA["c"] = c
    with torch.no_grad(): ls = torch.cat([tok_losses(m, ids[b:b+BS]) for b in range(0, N, BS)]).float().cpu().numpy()
    EXTRA["on"] = set(); EXTRA["c"] = 0.0; return ls
def stats(ls): f, s = ls[:, :L-1].mean(), ls[:, L:2*L-1].mean(); return float(f), float(s)
base = run(); f0, s0 = stats(base); res = {"model": name, "carrier": CAR, "intact": {"first": f0, "second": s0}}
def rec(key, ls): f, s = stats(ls); res[key] = {"first": f, "second": s, "share_own": (f - s) / (f0 - s0), "share_intact_base": (f0 - s) / (f0 - s0)}; return ls
for tag, layers in [("carrier", [CAR]), ("all", GDN)]:
    with NoMemory(m, layers): a = rec(f"{tag}_A_log", run())
    b = rec(f"{tag}_g60", run(layers, 60.0))
    res[f"{tag}_max_token_diff"] = float(np.abs(a - b).max()); res[f"{tag}_tokens_diff_over_0.01"] = int((np.abs(a - b) > 0.01).sum())
    print(name, tag, "A_log share", round(res[f"{tag}_A_log"]["share_own"], 4), "second", round(res[f"{tag}_A_log"]["second"], 4),
          "| g-60 share", round(res[f"{tag}_g60"]["share_own"], 4), "second", round(res[f"{tag}_g60"]["second"], 4),
          "| max token diff", round(res[f"{tag}_max_token_diff"], 4), "tokens over 0.01:", res[f"{tag}_tokens_diff_over_0.01"], "of", a.size, flush=True)
json.dump(res, open(f"results/r23_wipe_check_{name}.json", "w"), indent=1)
