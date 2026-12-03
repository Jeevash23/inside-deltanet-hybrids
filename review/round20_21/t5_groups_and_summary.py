"""Item 5. (a) r21's group construction on the layer_types of all seven released configs (configs only, no weights).
(b) r20's summary / recovered / bootstrap lines run VERBATIM on synthetic losses with a known answer."""
import json, os, sys, math, numpy as np
HERE = "."; os.chdir(HERE)
r21 = open("src/r21_where_reach.py").read().split("\n"); r20 = open("src/r20_horizon.py").read().split("\n")
gsrc = "\n".join(r21[36:42]); assert gsrc.startswith("groups = []")
for d in sorted(os.listdir("bulk/models")):
    cfgp = os.path.join("bulk/models", d, "main", "config.json") if d.startswith("olmicro") else os.path.join("bulk/models", d, "config.json")
    if not os.path.exists(cfgp): continue
    c = json.load(open(cfgp)); types = c.get("layer_types") or c["text_config"]["layer_types"]
    ns = dict(info=dict(types=types)); exec(gsrc, ns); groups = ns["groups"]; gdn = [i for i, t in enumerate(types) if t != "full_attention"]
    print(f"{d:22s} {''.join('L' if t != 'full_attention' else 'A' for t in types)}  kinds of layer {sorted(set(types))}  groups {len(groups)} sizes {[len(g) for g in groups]}  union==gdn {sorted(sum(groups, [])) == gdn}  last group {groups[-1]}")
# (b) synthetic: 12 windows x 1023 tokens, per-token intact loss, wipe = intact + d, h-run = intact + (1 - r) d  ->  recovered must be r for every cell
rng = np.random.default_rng(1); N, T = 12, 1024
kind = rng.integers(0, 3, (N, T - 1)).astype(np.int8); pos = np.tile(np.arange(1, T), (N, 1))
base = rng.gamma(2.0, 1.5, (N, T - 1)); dmap = np.array([0.5, 2.0, 4.0])[kind] * rng.uniform(0.5, 1.5, (N, 1)); rtrue = 0.7
wipe = base + dmap; ls = base + (1 - rtrue) * dmap
ns = dict(np=np, kind=kind, pos=pos); exec("\n".join(r20[30:34]), ns); summary = ns["summary"]
res = {"intact": summary(base), "wipe": summary(wipe)}; s = summary(ls)
rec = {k: (res["wipe"][k] - s[k]) / (res["wipe"][k] - res["intact"][k]) for k in s}          # r20 line 45, copied
rs = np.random.default_rng(0); w = lambda a: a.mean(1); bs = []
for _ in range(2000):
    j = rs.integers(0, N, N); bs.append((w(wipe)[j].mean() - w(ls)[j].mean()) / (w(wipe)[j].mean() - w(base)[j].mean()))
print("synthetic recovered (true 0.7 in every cell):", {k: round(v, 6) for k, v in rec.items()}, "CI", [round(float(np.percentile(bs, 2.5)), 6), round(float(np.percentile(bs, 97.5)), 6)])
print("cells:", {k: int(m.sum()) for k, m in dict(pos_1_15=pos < 16, pos_16_255=(pos >= 16) & (pos < 256), pos_256_1023=pos >= 256).items()}, "sum", int((pos < 16).sum() + ((pos >= 16) & (pos < 256)).sum() + (pos >= 256).sum()), "of", pos.size)
