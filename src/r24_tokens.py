"""Round 24. Per-token loss under a 4-token half-life in the last group, the first group and all groups, on four text sets cut to 896
tokens (wiki as given, wiki with formatting undone, code, fiction). Usage: r24_tokens.py <name>"""
import sys, os, json, math, torch, numpy as np
sys.path.insert(0, "src"); from r19_common import *
from r24_detok import detok
name = sys.argv[1]; tok, m, info = load_any(name); T = 896
EXTRA = {"c": 0.0, "on": set(), "cur": -1}
def wrap(fn, layer=None):
    def inner(*a, g=None, **kw):
        i = EXTRA["cur"] if layer is None else layer
        return fn(*a, g=g - (EXTRA["c"] if i in EXTRA["on"] else 0.0), **kw)
    return inner
if name.startswith("qwen"):
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    Q.torch_chunk_gated_delta_rule = wrap(Q.torch_chunk_gated_delta_rule)
    for i in info["gdn"]: m.model.layers[i].linear_attn.register_forward_pre_hook(lambda mod, a, i=i: EXTRA.__setitem__("cur", i))
else:
    for i in info["gdn"]: la = m.model.layers[i].linear_attn; la.chunk_gated_delta_rule = wrap(la.chunk_gated_delta_rule, i)
GDN = info["gdn"]; groups = []; cur = []
for i, t in enumerate(info["types"]):
    if t == "full_attention":
        if cur: groups.append(cur); cur = []
    else: cur.append(i)
if cur: groups.append(cur)
D = json.load(open(os.path.join(HERE, "bulk", "data", "r22_texts.json")))
TEXT = {"wiki": D["wiki"], "wiki_clean": [detok(s) for s in D["wiki"]], "code": D["code"], "fiction": D["fiction"]}
BS = 1 if name in ("1.4b", "2.7b", "qwen-2B") else 2; out = {}
for sname, texts in TEXT.items():
    rows = [tok(s)["input_ids"][:T] for s in texts]; assert all(len(x) == T for x in rows), (sname, min(len(x) for x in rows))
    ids = torch.tensor(rows, device="cuda"); N = len(rows); out[f"{sname}__ids"] = ids.cpu().numpy()
    def run(layers, c):
        EXTRA["on"] = set(layers); EXTRA["c"] = c
        with torch.no_grad(): ls = torch.cat([tok_losses(m, ids[b:b+BS]) for b in range(0, N, BS)]).float().cpu().numpy()
        EXTRA["on"] = set(); EXTRA["c"] = 0.0; return ls
    c4 = math.log(2) / 4
    for key, layers, c in [("intact", [], 0.0), ("last_h4", groups[-1], c4), ("first_h4", groups[0], c4), ("all_h4", GDN, c4), ("wipe", GDN, 60.0)]:
        out[f"{sname}__{key}"] = run(layers, c)
    a = out[f"{sname}__intact"].mean(); print(name, sname, "intact", round(float(a), 3), "last_h4 +", round(float(out[f"{sname}__last_h4"].mean() - a), 3),
                                              "first_h4 +", round(float(out[f"{sname}__first_h4"].mean() - a), 3), flush=True)
np.savez_compressed(f"results/r24_tokens_{name}.npz", **out); print(name, "R24_MODEL_DONE", flush=True)
