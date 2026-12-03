"""Round 19b. Are the repeated units interchangeable? Skip, repeat and swap whole units. Usage: r19b_loop.py <810m|qwen-0.8B|...>"""
import sys, json, torch, torch.nn as nn
sys.path.insert(0, "src"); from r19_common import *
name = sys.argv[1]; tok, m, info = load_any(name)
ids = windows(tok, 512, 8); N = ids.shape[0]; BS = 2
orig = list(m.model.layers); types = info["types"]; cfgs = {id(m.config): m.config, id(m.model.config): m.model.config}
units, cur = [], []
for i, t in enumerate(types):
    cur.append(i)
    if t == "full_attention": units.append(cur); cur = []
if cur: units.append(cur)
def loss(order):
    m.model.layers = nn.ModuleList([orig[i] for i in order])
    for c in cfgs.values(): c.layer_types = [types[i] for i in order]; c.num_hidden_layers = len(order)
    try:
        with torch.no_grad(): return torch.cat([tok_losses(m, ids[b:b+BS]) for b in range(0, N, BS)]).mean().item()
    finally:
        m.model.layers = nn.ModuleList(orig)
        for c in cfgs.values(): c.layer_types = list(types); c.num_hidden_layers = len(types)
flat = lambda us: [i for u in us for i in u]
base = loss(flat(units)); res = {"model": name, "units": units, "intact": base}; print(name, "units", units, "intact loss", round(base, 3), flush=True)
def rec(k, order): res[k] = loss(order) - base; print(name, k, "cost", round(res[k], 3), flush=True)
for u in range(len(units)):
    rec(f"skip_unit{u}", flat(units[:u] + units[u+1:]))
    rec(f"repeat_unit{u}", flat(units[:u+1] + [units[u]] + units[u+1:]))
    rec(f"skip_attn_of_unit{u}", [i for i in range(len(types)) if i != units[u][-1]])
    rec(f"skip_gdn_of_unit{u}", [i for i in range(len(types)) if i not in units[u][:-1]])
for u in range(len(units) - 1):
    rec(f"swap_units{u}_{u+1}", flat(units[:u] + [units[u+1], units[u]] + units[u+2:]))
for i in range(len(types)): rec(f"skip_layer{i}", [j for j in range(len(types)) if j != i])
assert abs(loss(flat(units)) - base) < 1e-4, "model not restored"
json.dump(res, open(f"results/r19b_loop_{name}.json", "w"), indent=1)
