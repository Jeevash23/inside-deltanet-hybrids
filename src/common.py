"""Shared helpers: data, ablation hooks, losses."""
import os, sys, json, math, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load, HERE
ATTN = [4, 9]

def mixer_out_module(m, i):
    """Module whose output is the mixer's contribution to the residual stream (after post-norm)."""
    return m.model.layers[i].post_attention_layernorm

def mixer_core(m, i):
    L = m.model.layers[i]
    return L.self_attn if hasattr(L, "self_attn") else L.linear_attn

class Ablate:
    """Context manager. spec = {layer: 'zero' | 'mean' | ('heads', [h...])}. Means come from `means` dict."""
    def __init__(self, m, spec, means=None, head_means=None):
        self.m, self.spec, self.means, self.head_means, self.h = m, spec, means or {}, head_means or {}, []
    def __enter__(self):
        for i, mode in self.spec.items():
            if mode in ("zero", "mean"):
                def hook(mod, inp, out, i=i, mode=mode):
                    if mode == "zero": return torch.zeros_like(out)
                    return self.means[i].to(out.dtype).expand_as(out).clone()
                self.h.append(mixer_out_module(self.m, i).register_forward_hook(hook))
            elif mode[0] == "heads":
                heads = mode[1]
                core = mixer_core(self.m, i)
                def pre(mod, args, i=i, heads=heads, core=core):
                    x = args[0]
                    nh = 8; d = x.shape[-1] // nh
                    x = x.clone().view(*x.shape[:-1], nh, d)
                    for h in heads:
                        x[..., h, :] = self.head_means[i][h].to(x.dtype) if i in self.head_means else 0.0
                    return (x.view(*x.shape[:-2], nh * d),)
                self.h.append(core.o_proj.register_forward_pre_hook(pre))
        return self
    def __exit__(self, *a):
        for h in self.h: h.remove()

@torch.no_grad()
def compute_means(m, batches):
    """Mean mixer output (per layer) and mean per-head o_proj input, over natural text."""
    sums, hs, n = {}, {}, 0
    hooks = []
    for i in range(len(m.model.layers)):
        def h1(mod, inp, out, i=i): sums[i] = sums.get(i, 0) + out.float().sum((0, 1))
        def h2(mod, args, i=i):
            x = args[0].float(); nh = 8; d = x.shape[-1] // nh
            hs[i] = hs.get(i, 0) + x.view(*x.shape[:-1], nh, d).sum((0, 1))
        hooks.append(mixer_out_module(m, i).register_forward_hook(h1))
        hooks.append(mixer_core(m, i).o_proj.register_forward_pre_hook(h2))
    for ids in batches:
        m(ids); n += ids.numel()
    for h in hooks: h.remove()
    return {i: v / n for i, v in sums.items()}, {i: v / n for i, v in hs.items()}

def token_losses(m, ids, chunk=1024):
    """Per-token loss [B, T-1] for predicting token t+1. lm_head applied in chunks to save GPU memory."""
    h = m.model(ids).last_hidden_state
    out = []
    for b in range(h.shape[0]):
        for s in range(0, h.shape[1] - 1, chunk):
            e = min(s + chunk, h.shape[1] - 1)
            lg = m.lm_head(h[b, s:e]).float()
            out.append((b, F.cross_entropy(lg, ids[b, s + 1:e + 1], reduction="none")))
    rows = [torch.cat([x for bb, x in out if bb == b]) for b in range(h.shape[0])]
    return torch.stack(rows)

def random_tokens(n, L, seed, lo=1000, hi=50000):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(lo, hi, (n, L), generator=g)

def natural_batches(tok, split="explore", T=512, nb=8, bs=4, device="cuda"):
    """Wikitext-103 test text, split into exploration/confirmation halves by article index (seeded)."""
    path = os.path.join(HERE, "bulk", "data", "wikitext103_test.txt")
    text = open(path).read()
    arts = [a for a in text.split("\n = ") if len(a) > 2000]
    rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx)
    half = len(idx) // 2
    use = idx[:half] if split == "explore" else idx[half:]
    out, buf = [], []
    for j in use:
        ids = tok(arts[j])["input_ids"][:T]
        if len(ids) == T: buf.append(ids)
        if len(buf) == bs: out.append(torch.tensor(buf, device=device)); buf = []
        if len(out) == nb: break
    return out

def carrier_of(size):
    """Carrier layer picked in exploration (round 7 file), for sizes not hard-coded in a script."""
    return json.load(open(os.path.join(HERE, "results", f"r7_sizes_{size}.json")))["carrier"]

def key_head_of(size):
    """Key head = the carrier head whose taps' removal hurts most (round 11 file)."""
    r = json.load(open(os.path.join(HERE, "results", f"r11_weights_heads_{size}.json")))["head_lesion_share_kept"]
    return int(min(r, key=r.get))
