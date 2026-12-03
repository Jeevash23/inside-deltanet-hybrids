"""Round 19a. What is the DeltaNet memory used for on ordinary text? Usage: r19a_memory_use.py <275m|qwen-0.8B>"""
import sys, json, torch, numpy as np
sys.path.insert(0, "src"); from r19_common import *
name = sys.argv[1]; tok, m, info = load_any(name)
ids = windows(tok, 1024, 12); N, T = ids.shape; BS = 2
# token kinds for each target position t+1 (index t in the loss row)
kind = np.zeros((N, T - 1), dtype=np.int8)  # 0 new, 1 seen, 2 copy
for b in range(N):
    seq = ids[b].tolist(); seen = {seq[0]}; big = set()
    for t in range(T - 1):
        nxt = seq[t + 1]
        kind[b, t] = 2 if (seq[t], nxt) in big else (1 if nxt in seen else 0)
        big.add((seq[t], nxt)); seen.add(nxt)
pos = np.tile(np.arange(1, T), (N, 1))
BINS = {"pos_1_15": (1, 16), "pos_16_63": (16, 64), "pos_64_255": (64, 256), "pos_256_1023": (256, 1024)}
KINDS = {"new": 0, "seen": 1, "copy": 2}
def run():
    with torch.no_grad(): return torch.cat([tok_losses(m, ids[b:b+BS]) for b in range(0, N, BS)]).cpu().numpy()
def summary(ls):
    out = {"all": float(ls.mean())}
    for k, (a, b) in BINS.items(): out[k] = float(ls[(pos >= a) & (pos < b)].mean())
    for k, v in KINDS.items(): out[k] = float(ls[kind == v].mean())
    for k, v in KINDS.items(): out[k + "_late"] = float(ls[(kind == v) & (pos >= 256)].mean())
    return out
res = {"model": name, "n_tokens": int(kind.size), "share": {k: float((kind == v).mean()) for k, v in KINDS.items()}}
base = run(); res["intact"] = summary(base); print(name, "intact", {k: round(v, 3) for k, v in res["intact"].items()}, "shares", res["share"], flush=True)
def cond(key, cm):
    with cm: ls = run()
    assert np.isfinite(ls).all(), key
    res[key] = {k: v - res["intact"][k] for k, v in summary(ls).items()}
    print(name, key, "cost", {k: round(v, 3) for k, v in res[key].items()}, flush=True)
cond("all_no_memory", NoMemory(m, info["gdn"]))
cond("all_no_conv_history", NoConvHistory(info, info["gdn"]))
for i in info["gdn"]: cond(f"L{i}_no_memory", NoMemory(m, [i]))
json.dump(res, open(f"results/r19a_memory_use_{name}.json", "w"), indent=1)
