"""Round 19c, step 1. Mean-pooled hidden state per layer for 1,024 passages. Usage: r19c_plato_feats.py <name> [rev]"""
import sys, os, random, numpy as np, torch
sys.path.insert(0, "src"); from r19_common import *
name = sys.argv[1]; rev = sys.argv[2] if len(sys.argv) > 2 else "main"
out = f"bulk/feats_r19c/{name}__{rev}.npy"; os.makedirs("bulk/feats_r19c", exist_ok=True)
if os.path.exists(out): print("exists", out); sys.exit(0)
ps = []
for a in explore_articles():
    for line in a.split("\n"):
        line = line.strip()
        if line.startswith("="): continue
        for c in range(0, len(line), 400):  # consecutive 400-character chunks of each paragraph
            if len(line[c:c + 400]) >= 300: ps.append(line[c:c + 400])
random.Random(1903).shuffle(ps); ps = ps[:896]; assert len(ps) == 896
tok, m, info = load_any(name, rev); L = len(info["types"]); cap = {}
hooks = [m.model.layers[i].register_forward_hook(lambda mod, a, o, i=i: cap.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[0].float().mean(0).cpu())) for i in range(L)]
feats = None
with torch.no_grad():
    for j, p in enumerate(ps):
        ids = torch.tensor([tok(p)["input_ids"][:128]], device="cuda"); m.model(ids, use_cache=False)
        if feats is None: feats = np.zeros((L, len(ps), cap[0].shape[-1]), dtype=np.float16)
        for i in range(L): feats[i, j] = cap[i].numpy()
for h in hooks: h.remove()
assert np.isfinite(feats.astype(np.float32)).all()
np.save(out, feats); print("saved", out, feats.shape, flush=True)
