import sys, json, torch, random, numpy as np
sys.path.insert(0, "src"); from common import *
tok, m = load()
GDN = [0, 1, 2, 3, 5, 6, 7, 8]; EOS = 100257
text = open("bulk/data/wikitext103_test.txt").read()
arts = [a for a in text.split("\n = ") if len(a) > 2500]
rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx); idx = idx[:len(idx)//2]
docs = [tok(arts[j])["input_ids"][:400] for j in idx[:60]]
docs = [d for d in docs if len(d) == 400][:40]
assert len(docs) >= 33, len(docs)
import glob
code_files = sorted(glob.glob(".venv/lib/python3.12/site-packages/transformers/models/*/modeling_*.py"))
random.Random(7).shuffle(code_files)
codes = []
for f in code_files:
    ids = tok(open(f).read()[2000:20000])["input_ids"][:400]
    if len(ids) == 400: codes.append(ids)
    if len(codes) == 32: break
MODE = sys.argv[1] if len(sys.argv) > 1 else "wiki_wiki"
if MODE == "wiki_wiki": pairs = [(docs[k], docs[k+1]) for k in range(32)]
elif MODE == "code_wiki": pairs = [(codes[k], docs[k]) for k in range(32)]
elif MODE == "wiki_code": pairs = [(docs[k], codes[k]) for k in range(32)]
elif MODE == "code_code": pairs = [(codes[k], codes[(k+1) % 32]) for k in range(32)]
def block_hooks():
    hs = []
    for i in GDN:
        la = m.model.layers[i].linear_attn
        def hk(mod, a, o):
            ids = cur["ids"]; o = o.clone()
            pos = (ids == EOS).nonzero()
            for b, t in pos.tolist():
                if t > 0: o[b, t] = o[b, t - 1]
            return o
        hs.append(la.a_proj.register_forward_hook(hk))
    return hs
cur = {}
def losses(seq):
    ids = torch.tensor([seq]).cuda(); cur["ids"] = ids
    with torch.no_grad(): return token_losses(m, ids)[0].cpu()
res = {"intact_open": [], "block_open": [], "intact_late": [], "block_late": [], "alone_open": []}
for d1, d2 in pairs:
    seq = d1 + [EOS] + d2; s2 = len(d1) + 1  # index of d2's first token
    li = losses(seq)
    hs = block_hooks(); lb = losses(seq)
    for h in hs: h.remove()
    la = losses([EOS] + d2)
    # loss index t predicts token t+1; d2 tokens 1..64 predicted at indices s2..s2+63
    res["intact_open"].append(li[s2:s2+64].mean().item()); res["block_open"].append(lb[s2:s2+64].mean().item())
    res["intact_late"].append(li[s2+256:s2+399].mean().item()); res["block_late"].append(lb[s2+256:s2+399].mean().item())
    res["alone_open"].append(la[1:65].mean().item())
r = {k: np.array(v) for k, v in res.items()}
rng2 = np.random.default_rng(0)
def ci(x): bs = [x[rng2.integers(0, len(x), len(x))].mean() for _ in range(2000)]; return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
out = {"n_pairs": len(pairs)}
for name, a, b in [("block_minus_intact_open", r["block_open"], r["intact_open"]), ("block_minus_intact_late", r["block_late"], r["intact_late"]),
                   ("withprev_minus_alone_open", r["intact_open"], r["alone_open"])]:
    d = a - b; out[name] = dict(mean=float(d.mean()), ci=ci(d))
out["means"] = {k: float(v.mean()) for k, v in r.items()}
print(MODE, {k: (round(v["mean"],3), [round(c,3) for c in v["ci"]]) for k, v in out.items() if isinstance(v, dict) and "mean" in v}, {k: round(v,3) for k,v in out["means"].items()}); json.dump(out, open(f"results/r6b_eos_{MODE}.json", "w"), indent=1)
