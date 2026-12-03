"""Round 22. Memory reach and per-group cost on new text (wiki, code, fiction), all seven models, per-passage outputs for intervals.
Usage: r22_new_text.py <name> [rehearse]   (rehearse = round 20's exploration windows, nothing new is touched)"""
import sys, os, json, math, random, torch, numpy as np
sys.path.insert(0, "src"); from r19_common import *
name = sys.argv[1]; REH = len(sys.argv) > 2 and sys.argv[2] == "rehearse"; tok, m, info = load_any(name)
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
BS = 1 if name in ("1.4b", "2.7b", "qwen-2B") else 2
if REH:
    text = open(os.path.join(HERE, "bulk", "data", "wikitext103_test.txt")).read()
    arts = [a for a in text.split("\n = ") if len(a) > 2000]; rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx); rows = []
    for j in idx[:len(idx) // 2]:
        x = tok(arts[j])["input_ids"][:1024]
        if len(x) == 1024: rows.append(x)
        if len(rows) == 12: break
    SETS = {"rehearse": rows}
else:
    D = json.load(open(os.path.join(HERE, "bulk", "data", "r22_texts.json")))
    SETS = {k: [tok(s)["input_ids"][:1024] for s in D[k]] for k in ("wiki", "code", "fiction")}
    for k, v in SETS.items(): assert len(v) == 16 and all(len(x) == 1024 for x in v), k
res = {"model": name, "groups": groups, "sets": {}}
for sname, rows in SETS.items():
    ids = torch.tensor(rows, device="cuda"); N, T = ids.shape
    kind = np.zeros((N, T - 1), dtype=np.int8)
    for b in range(N):
        seq = ids[b].tolist(); seen = {seq[0]}; big = set()
        for t in range(T - 1):
            nxt = seq[t + 1]; kind[b, t] = 2 if (seq[t], nxt) in big else (1 if nxt in seen else 0); big.add((seq[t], nxt)); seen.add(nxt)
    cnt = np.stack([(kind == k).sum(1) for k in range(3)], 1)                      # [N, 3] tokens of each kind per passage
    def run(layers, c):
        EXTRA["on"] = set(layers); EXTRA["c"] = c
        with torch.no_grad(): ls = torch.cat([tok_losses(m, ids[b:b+BS]) for b in range(0, N, BS)]).float().cpu().numpy()
        EXTRA["on"] = set(); EXTRA["c"] = 0.0; assert np.isfinite(ls).all()
        return np.stack([np.where(kind == k, ls, 0).sum(1) for k in range(3)], 1)   # [N, 3] summed loss per kind per passage
    out = {"counts": cnt.tolist(), "cond": {}}
    def rec(key, layers, c): s = run(layers, c); out["cond"][key] = s.tolist(); return s.sum() / cnt.sum()
    a = rec("intact", [], 0.0); w = rec("wipe", GDN, 60.0)
    out["check_zero_is_intact"] = float(abs(run(GDN, math.log(2) / 1e12).sum() / cnt.sum() - a))
    with NoMemory(m, GDN): out["check_wipe_matches_A_log"] = float(abs(run([], 0.0).sum() / cnt.sum() - w))
    print(name, sname, "intact", round(float(a), 4), "wipe", round(float(w), 4), "checks", out["check_zero_is_intact"], out["check_wipe_matches_A_log"], flush=True)
    for h in [1, 2, 4, 16, 64, 256]:
        l = rec(f"reach_h{h}", GDN, math.log(2) / h); print(name, sname, f"reach h={h} recovered", round(float((w - l) / (w - a)), 4), flush=True)
    for h in [4, 16]:
        costs = [round(float(rec(f"group{gi}_h{h}", g, math.log(2) / h) - a), 4) for gi, g in enumerate(groups)]
        print(name, sname, f"group costs h={h}", costs, flush=True)
    res["sets"][sname] = out
json.dump(res, open(f"results/r22{'_rehearse' if REH else ''}_new_text_{name}.json", "w"))
print(name, "R22_MODEL_DONE", flush=True)
