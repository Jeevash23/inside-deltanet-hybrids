"""Round 27a (exploration). Which DeltaNet layer and head holds the punctuation convention, and how long a reach it needs.
Margin = log P(' ,') - log P(',') at spaced commas (and the same for full stops) on round 25's reformatted fiction. Usage: r27_locate.py <name>"""
import sys, os, json, math, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "src"); from r19_common import *
from r25_wikify import wikify
name = sys.argv[1]; tok, m, info = load_any(name); T = 896
EXTRA = {"spec": {}, "cur": -1}                      # spec: layer -> (c, head mask tensor or None)
def wrap(fn, layer=None):
    def inner(*a, g=None, **kw):
        i = EXTRA["cur"] if layer is None else layer
        if i in EXTRA["spec"]:
            c, hm = EXTRA["spec"][i]; g = g - (c if hm is None else c * hm.to(g.device, g.dtype))
        return fn(*a, g=g, **kw)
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
NH = m.model.layers[GDN[0]].linear_attn.A_log.numel()
P = json.load(open(os.path.join(HERE, "bulk", "data", "r25_texts.json")))["fiction_new"]
ids = torch.tensor([tok(wikify(s))["input_ids"][:T] for s in P], device="cuda"); N = ids.shape[0]
cand = torch.tensor([tok(s)["input_ids"][0] for s in [" ,", ",", " .", "."]], device="cuda")
tgt = ids[:, 1:]; selc = (tgt == cand[0]); sels = (tgt == cand[2]); BS = 1 if name in ("1.4b", "2.7b", "qwen-2B") else 2
def run(spec):
    """Per-passage mean margin at spaced commas and at spaced stops."""
    EXTRA["spec"] = spec; mc, ms = [], []
    with torch.no_grad():
        for b in range(0, N, BS):
            h = m.model(ids[b:b+BS], use_cache=False).last_hidden_state[:, :-1]
            for r in range(h.shape[0]):
                for sel, (j, k), out in [(selc[b + r], (0, 1), mc), (sels[b + r], (2, 3), ms)]:
                    lp = F.log_softmax(m.lm_head(h[r][sel]).float(), -1); out.append(float((lp[:, cand[j]] - lp[:, cand[k]]).mean()))
    EXTRA["spec"] = {}; return [mc, ms]
c4 = math.log(2) / 4; res = {"model": name, "groups": groups, "n_heads": NH, "n_comma": int(selc.sum()), "n_stop": int(sels.sum()), "cond": {}}
def rec(key, spec): r = run(spec); res["cond"][key] = r; return float(np.mean(r[0])), float(np.mean(r[1]))
base = rec("intact", {}); grp = rec("last_group", {i: (c4, None) for i in groups[-1]}); print(name, "intact", [round(x, 2) for x in base], "last group", [round(x, 2) for x in grp], flush=True)
drop = {}
for i in GDN: v = rec(f"layer{i}", {i: (c4, None)}); drop[i] = base[0] - v[0] + base[1] - v[1]
print(name, "margin lost per layer (comma + stop)", {i: round(v, 2) for i, v in drop.items()}, flush=True)
top = max(groups[-1], key=lambda i: drop[i]); res["top_layer"] = top; hd = {}
for hh in range(NH):
    hm = torch.zeros(NH); hm[hh] = 1.0; v = rec(f"layer{top}_head{hh}", {top: (c4, hm)}); hd[hh] = base[0] - v[0] + base[1] - v[1]
print(name, "top layer", top, "margin lost per head", {k: round(v, 2) for k, v in hd.items()}, flush=True)
for hl in [1, 2, 8, 16, 32, 64, 128, 256]:
    a = rec(f"layer{top}_h{hl}", {top: (math.log(2) / hl, None)}); b = rec(f"group_h{hl}", {i: (math.log(2) / hl, None) for i in groups[-1]})
    print(name, f"half-life {hl}: top layer margins", [round(x, 2) for x in a], "| last group", [round(x, 2) for x in b], flush=True)
a = rec(f"layer{top}_wipe", {top: (60.0, None)}); b = rec("group_wipe", {i: (60.0, None) for i in groups[-1]}); print(name, "wipe: top layer", [round(x, 2) for x in a], "| last group", [round(x, 2) for x in b], flush=True)
json.dump(res, open(f"results/r27_locate_{name}.json", "w")); print(name, "R27_MODEL_DONE", flush=True)
