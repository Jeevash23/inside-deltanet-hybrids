"""Round 20. Shorten the DeltaNet memory's reach: g -> g - ln2/h in every DeltaNet layer. Usage: r20_horizon.py <name> <explore|confirm>"""
import sys, os, json, math, random, torch, numpy as np
sys.path.insert(0, "src"); from r19_common import *
name, split = sys.argv[1], sys.argv[2]; tok, m, info = load_any(name)
EXTRA = {"c": 0.0}
def wrap(fn):
    def inner(*a, g=None, **kw): return fn(*a, g=g - EXTRA["c"], **kw)
    return inner
if name.startswith("qwen"):
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    Q.torch_chunk_gated_delta_rule = wrap(Q.torch_chunk_gated_delta_rule)
else:
    for i in info["gdn"]: la = m.model.layers[i].linear_attn; la.chunk_gated_delta_rule = wrap(la.chunk_gated_delta_rule)
text = open(os.path.join(HERE, "bulk", "data", "wikitext103_test.txt")).read()
arts = [a for a in text.split("\n = ") if len(a) > 2000]; rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx)
use = idx[:len(idx) // 2] if split == "explore" else idx[len(idx) // 2:]
rows = []
for j in use:
    x = tok(arts[j])["input_ids"][:1024]
    if len(x) == 1024: rows.append(x)
    if len(rows) == 12: break
ids = torch.tensor(rows, device="cuda"); N, T = ids.shape; BS = 2
kind = np.zeros((N, T - 1), dtype=np.int8)
for b in range(N):
    seq = ids[b].tolist(); seen = {seq[0]}; big = set()
    for t in range(T - 1):
        nxt = seq[t + 1]; kind[b, t] = 2 if (seq[t], nxt) in big else (1 if nxt in seen else 0); big.add((seq[t], nxt)); seen.add(nxt)
pos = np.tile(np.arange(1, T), (N, 1))
def run():
    with torch.no_grad(): return torch.cat([tok_losses(m, ids[b:b+BS]) for b in range(0, N, BS)]).cpu().numpy()
def summary(ls):
    out = {"all": float(ls.mean()), "new": float(ls[kind == 0].mean()), "seen": float(ls[kind == 1].mean()), "copy": float(ls[kind == 2].mean()),
           "pos_1_15": float(ls[pos < 16].mean()), "pos_16_255": float(ls[(pos >= 16) & (pos < 256)].mean()), "pos_256_1023": float(ls[pos >= 256].mean())}
    return out
res = {"model": name, "split": split, "n_windows": N}
base = run(); res["intact"] = summary(base)
with NoMemory(m, info["gdn"]): wipe_ref = run()
EXTRA["c"] = 60.0; wipe = run(); EXTRA["c"] = 0.0
res["wipe"] = summary(wipe); res["check_wipe_matches_A_log"] = float(abs(wipe.mean() - wipe_ref.mean())); res["check_zero_is_intact"] = float(abs(run().mean() - base.mean()))
print(name, split, "intact", round(res["intact"]["all"], 3), "wipe", round(res["wipe"]["all"], 3), "checks", res["check_wipe_matches_A_log"], res["check_zero_is_intact"], flush=True)
rs = np.random.default_rng(0)
for h in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    EXTRA["c"] = math.log(2) / h; ls = run(); EXTRA["c"] = 0.0
    assert np.isfinite(ls).all()
    s = summary(ls); rec = {k: (res["wipe"][k] - s[k]) / (res["wipe"][k] - res["intact"][k]) for k in s}
    # paired bootstrap over windows for the overall recovered share
    w = lambda a: a.mean(1); bs = []
    for _ in range(2000):
        j = rs.integers(0, N, N); bs.append((w(wipe)[j].mean() - w(ls)[j].mean()) / (w(wipe)[j].mean() - w(base)[j].mean()))
    res[f"h{h}"] = dict(loss=s, recovered=rec, recovered_all_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(name, split, f"h={h}", "recovered", {k: round(v, 3) for k, v in rec.items()}, flush=True)
json.dump(res, open(f"results/r20_horizon_{name}_{split}.json", "w"), indent=1)
