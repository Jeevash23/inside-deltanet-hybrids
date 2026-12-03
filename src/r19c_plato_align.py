"""Round 19c, step 2. Mutual k-nearest-neighbour alignment (k = 10, cosine, best layer pair) between models and over training."""
import json, glob, os, numpy as np, torch
K = 10
def nn_sets(f):  # f [L, N, d] -> [L, N, K] neighbour indices
    x = torch.tensor(f.astype(np.float32), device="cuda"); x = x - x.mean(1, keepdim=True); x = torch.nn.functional.normalize(x, dim=-1)
    s = x @ x.transpose(1, 2); s.diagonal(dim1=1, dim2=2).fill_(-9); return s.topk(K, dim=-1).indices
def onehot(nb, N):
    z = torch.zeros(nb.shape[0], N, N, device="cuda"); z.scatter_(2, nb, 1.0); return z
def align(a, b, perm=None):  # neighbour sets [La, N, K], [Lb, N, K] -> [La, Lb] mean overlap / K
    N = a.shape[1]; A = onehot(a, N); B = onehot(b, N)
    if perm is not None: B = B[:, perm][:, :, perm]
    return torch.einsum("lnm,knm->lk", A, B) / (N * K)
F = {os.path.basename(p)[:-4]: nn_sets(np.load(p)) for p in sorted(glob.glob("bulk/feats_r19c/*.npy"))}
finals = [n for n in ["275m__main", "450m__main", "810m__main", "1.4b__main", "2.7b__main", "qwen-0.8B__main", "qwen-2B__main"] if n in F]
res = {"k": K, "pairs": {}, "training": {}}; g = torch.Generator(device="cpu").manual_seed(0)
for i, a in enumerate(finals):
    for b in finals[i + 1:]:
        M = align(F[a], F[b]); la, lb = divmod(int(M.argmax()), M.shape[1])
        null = align(F[a], F[b], torch.randperm(F[a].shape[1], generator=g).cuda()).max().item()
        res["pairs"][f"{a}|{b}"] = dict(best=float(M.max()), layers=[la, lb], last_last=float(M[-1, -1]), null=null)
        print(a, b, "best", round(float(M.max()), 3), "at layers", la, lb, "null", round(null, 3), flush=True)
for ref in ["2.7b__main", "275m__main", "qwen-2B__main"]:
    if ref not in F: continue
    for n in sorted(k for k in F if k.startswith("275m__stage")):
        M = align(F[n], F[ref]); res["training"][f"{n}|{ref}"] = float(M.max())
    print("275m checkpoints vs", ref, [round(res["training"][f"{n}|{ref}"], 3) for n in sorted(k for k in F if k.startswith("275m__stage"))], flush=True)
json.dump(res, open("results/r19c_plato_align.json", "w"), indent=1)
