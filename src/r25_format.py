"""Round 25. Does the last DeltaNet group hold the document's formatting convention?
explore: round 22's Wikipedia passages as given (already used). confirm: new fiction passages, as given and put into wikitext formatting.
Per-token loss and the log-probability of ' ,' ',' ' .' '.' for the intact model, and a 4-token half-life in the last and the first group.
Usage: r25_format.py <name> <explore|confirm>"""
import sys, os, json, math, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "src"); from r19_common import *
from r25_wikify import wikify
name, mode = sys.argv[1], sys.argv[2]; tok, m, info = load_any(name); T = 896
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
groups = []; cur = []
for i, t in enumerate(info["types"]):
    if t == "full_attention":
        if cur: groups.append(cur); cur = []
    else: cur.append(i)
if cur: groups.append(cur)
CAND = [" ,", ",", " .", "."]; cand = [tok(s)["input_ids"] for s in CAND]; assert all(len(c) == 1 for c in cand); cand = torch.tensor([c[0] for c in cand], device="cuda")
if mode == "explore": TEXT = {"wiki": json.load(open(os.path.join(HERE, "bulk", "data", "r22_texts.json")))["wiki"]}
else:
    P = json.load(open(os.path.join(HERE, "bulk", "data", "r25_texts.json")))["fiction_new"]; TEXT = {"plain": P, "wikified": [wikify(s) for s in P]}
BS = 1 if name in ("1.4b", "2.7b", "qwen-2B") else 2; out = {}
def run(ids, layers, c):
    EXTRA["on"] = set(layers); EXTRA["c"] = c; L, C = [], []
    with torch.no_grad():
        for b in range(0, ids.shape[0], BS):
            h = m.model(ids[b:b+BS], use_cache=False).last_hidden_state
            for r in range(h.shape[0]):
                l, cc = [], []
                for s in range(0, T - 1, 256):
                    e = min(s + 256, T - 1); lp = F.log_softmax(m.lm_head(h[r, s:e]).float(), -1)
                    l.append(-lp.gather(1, ids[b + r, s + 1:e + 1, None])[:, 0]); cc.append(lp[:, cand])
                L.append(torch.cat(l)); C.append(torch.cat(cc))
    EXTRA["on"] = set(); EXTRA["c"] = 0.0
    return torch.stack(L).cpu().numpy(), torch.stack(C).cpu().numpy()
for sname, texts in TEXT.items():
    rows = [tok(s)["input_ids"][:T] for s in texts]; assert all(len(x) == T for x in rows), (sname, min(len(x) for x in rows))
    ids = torch.tensor(rows, device="cuda"); out[f"{sname}__ids"] = ids.cpu().numpy(); c4 = math.log(2) / 4
    for key, layers, c in [("intact", [], 0.0), ("last_h4", groups[-1], c4), ("first_h4", groups[0], c4)]:
        l, cc = run(ids, layers, c); out[f"{sname}__{key}"] = l; out[f"{sname}__{key}__cand"] = cc.astype(np.float32)
    tgt = out[f"{sname}__ids"][:, 1:]; msg = [name, sname, "intact", round(float(out[f"{sname}__intact"].mean()), 3)]
    for j, k in [(0, 1), (2, 3)]:                      # targets ' ,' and ' .': log P(spaced) - log P(plain), intact and shortened
        sel = tgt == int(cand[j])
        if sel.sum() > 20:
            d = lambda key: float((out[f"{sname}__{key}__cand"][..., j] - out[f"{sname}__{key}__cand"][..., k])[sel].mean())
            p = lambda key: float(np.exp(out[f"{sname}__{key}__cand"][..., j][sel]).mean()); q = lambda key: float(np.exp(out[f"{sname}__{key}__cand"][..., k][sel]).mean())
            msg += [f"| target {CAND[j]!r} n={int(sel.sum())}: logit gap intact {d('intact'):.2f} last {d('last_h4'):.2f} first {d('first_h4'):.2f};",
                    f"P(spaced) {p('intact'):.2f}→{p('last_h4'):.2f}, P(plain) {q('intact'):.3f}→{q('last_h4'):.3f} (first-group {p('first_h4'):.2f}, {q('first_h4'):.3f})"]
    print(*msg, flush=True)
np.savez_compressed(f"results/r25_format_{name}_{mode}.npz", **out); print(name, "R25_MODEL_DONE", flush=True)
