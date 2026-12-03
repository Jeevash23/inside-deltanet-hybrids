"""Round 19c control (post hoc). Bag-of-words TF-IDF passages vs every model's mean-pooled features, same k-NN alignment. CPU only."""
import sys, os, re, json, glob, random, numpy as np
sys.path.insert(0, "src"); from r19_common import explore_articles
K = 10; ps = []
for a in explore_articles():
    for line in a.split("\n"):
        line = line.strip()
        if line.startswith("="): continue
        for c in range(0, len(line), 400):
            if len(line[c:c + 400]) >= 300: ps.append((line[c:c + 400], hash(line)))
random.Random(1903).shuffle(ps); ps = ps[:896]; para = np.array([h for _, h in ps]); ps = [p for p, _ in ps]
docs = [re.findall(r"[a-z0-9]+", p.lower()) for p in ps]; vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
X = np.zeros((len(ps), len(vocab)), dtype=np.float32)
for j, d in enumerate(docs):
    for w in d: X[j, vocab[w]] += 1
idf = np.log(len(ps) / (X > 0).sum(0)); X = X * idf
def nn(x):
    x = x - x.mean(0); x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9); s = x @ x.T; np.fill_diagonal(s, -9)
    return np.argsort(-s, 1)[:, :K]
def ov(a, b): return float(np.mean([len(set(a[i]) & set(b[i])) for i in range(len(a))]) / K)
B = nn(X); same = (para[:, None] == para[None, :]); np.fill_diagonal(same, False)
res = {"n_vocab": len(vocab), "share_with_same_paragraph_neighbour": float(same.any(1).mean()),
       "bow_nn_in_same_paragraph": float(np.mean([same[i, B[i]].mean() for i in range(len(ps))])), "models": {}}
for p in sorted(glob.glob("bulk/feats_r19c/*.npy")):
    n = os.path.basename(p)[:-4]
    if "stage" in n and "step0000000" not in n and "step0001000" not in n: continue
    f = np.load(p).astype(np.float32); o = [ov(nn(f[l]), B) for l in range(f.shape[0])]
    sp = [float(np.mean([same[i, nb[i]].mean() for i in range(len(ps))])) for nb in [nn(f[int(np.argmax(o))])]][0]
    res["models"][n] = dict(best=max(o), layer=int(np.argmax(o)), last=o[-1], per_layer=[round(v, 3) for v in o], nn_in_same_paragraph=sp)
    print(n, "bow best", round(max(o), 3), "layer", int(np.argmax(o)), "of", f.shape[0], "last", round(o[-1], 3), flush=True)
json.dump(res, open("results/r19c_bow_baseline.json", "w"), indent=1); print({k: v for k, v in res.items() if k != "models"})
