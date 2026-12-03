"""Round 21. Half-life 4 applied to one group of DeltaNet layers at a time. Usage: r21_where_reach.py <name> [confirm]
confirm = round 21b: validation text, seed 2102, 16 windows, single layers of the last group only."""
import sys, os, json, math, random, torch, numpy as np
sys.path.insert(0, "src"); from r19_common import *
name = sys.argv[1]; CONF = len(sys.argv) > 2 and sys.argv[2] == "confirm"; tok, m, info = load_any(name); H = 4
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
text = open(os.path.join(HERE, "bulk", "data", "wikitext103_validation.txt" if CONF else "wikitext103_test.txt")).read()
arts = [a for a in text.split("\n = ") if len(a) > 2000]; rng = random.Random(2102 if CONF else 1201); idx = list(range(len(arts))); rng.shuffle(idx)
rows = []; NW = 16 if CONF else 12
for j in (idx if CONF else idx[:len(idx) // 2]):
    x = tok(arts[j])["input_ids"][:1024]
    if len(x) == 1024: rows.append(x)
    if len(rows) == NW: break
assert len(rows) == NW
ids = torch.tensor(rows, device="cuda"); N, T = ids.shape; BS = 1 if name in ("1.4b", "2.7b", "qwen-2B") else 2
kind = np.zeros((N, T - 1), dtype=np.int8)
for b in range(N):
    seq = ids[b].tolist(); seen = {seq[0]}; big = set()
    for t in range(T - 1):
        nxt = seq[t + 1]; kind[b, t] = 2 if (seq[t], nxt) in big else (1 if nxt in seen else 0); big.add((seq[t], nxt)); seen.add(nxt)
def run(layers):
    EXTRA["on"] = set(layers); EXTRA["c"] = math.log(2) / H
    with torch.no_grad(): ls = torch.cat([tok_losses(m, ids[b:b+BS]) for b in range(0, N, BS)]).cpu().numpy()
    EXTRA["on"] = set(); return ls
def summary(ls): return {"all": float(ls.mean()), "new": float(ls[kind == 0].mean()), "seen": float(ls[kind == 1].mean()), "copy": float(ls[kind == 2].mean())}
groups = []; cur = []
for i, t in enumerate(info["types"]):
    if t == "full_attention":
        if cur: groups.append(cur); cur = []
    else: cur.append(i)
if cur: groups.append(cur)
base = summary(run([])); allg = summary(run(info["gdn"]))
res = {"model": name, "h": H, "groups": groups, "n_windows": N, "intact": base, "all_groups": allg, "cost": {}, "single": {}}
if CONF:
    H0 = H; H = 1e12; res["check_zero_is_intact"] = abs(summary(run(info["gdn"]))["all"] - base["all"]); H = H0
    print(name, "confirm intact", round(base["all"], 3), "all groups", round(allg["all"], 3), "check", res["check_zero_is_intact"], flush=True)
else:
    ref = json.load(open(f"results/r20_horizon_{name}_explore.json"))
    res["check_intact"] = abs(base["all"] - ref["intact"]["all"]); res["check_all"] = abs(allg["all"] - ref[f"h{H}"]["loss"]["all"])
    print(name, "intact", round(base["all"], 3), "all groups", round(allg["all"], 3), "checks", res["check_intact"], res["check_all"], flush=True)
for gi, g in enumerate(groups):
    s = summary(run(g)); res["cost"][str(gi)] = {k: s[k] - base[k] for k in s}
    print(name, "group", gi, g, "cost", {k: round(v, 3) for k, v in res["cost"][str(gi)].items()}, flush=True)
for i in (groups[-1] if CONF else info["gdn"]):
    s = summary(run([i])); res["single"][str(i)] = {k: s[k] - base[k] for k in s}
print(name, "single layers", {i: round(v["all"], 3) for i, v in res["single"].items()}, flush=True)
res["all_cost"] = {k: allg[k] - base[k] for k in allg}; res["sum_of_groups"] = sum(v["all"] for v in res["cost"].values())
print(name, "all cost", round(res["all_cost"]["all"], 3), "sum of groups", round(res["sum_of_groups"], 3), flush=True)
json.dump(res, open(f"results/r21{'b_confirm' if CONF else ''}_where_reach_{name}.json", "w"), indent=1)
