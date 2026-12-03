"""Review test 3. (a) Is A_log = 20 a complete wipe on the data the scripts actually use? (b) Does a lesion move the
first-copy loss (the baseline of the 'drop' measure), or only the second-copy loss?
Usage: t3_wipe_and_baseline.py <275m|450m|810m|1.4b|qwen-0.8B> [nstrings]"""
import sys, json, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "src"); sys.path.insert(0, "review")
from common import random_tokens, token_losses
name = sys.argv[1]; NS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
qwen = name.startswith("qwen")
if qwen:
    from transformers import AutoConfig, Qwen3_5ForCausalLM
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    size = name.split("-")[1]; p = f"bulk/models/Qwen3.5-{size}-Base"; tcfg = AutoConfig.from_pretrained(p).text_config
    dtype = torch.float32 if size == "0.8B" else torch.bfloat16
    m = Qwen3_5ForCausalLM.from_pretrained(p, config=tcfg, dtype=dtype, device_map="cuda", key_mapping={r"^model\.language_model\.": "model."}).eval()
    types = tcfg.layer_types; kd = tcfg.linear_key_head_dim * tcfg.linear_num_key_heads
    def vw(i): return m.model.layers[i].linear_attn.conv1d.weight, slice(2 * kd, None)
    CAR = json.load(open(f"results/r15_qwen_{size}_explore.json"))["carrier"][0]
else:
    from transformers import AutoModelForCausalLM
    dtype = torch.float32 if name in ("275m", "450m") else torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{name}-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
    types = m.config.layer_types
    def vw(i): return m.model.layers[i].linear_attn.v_conv1d.weight, slice(None)
    CAR = {"275m": 3, "450m": 8, "810m": 8, "1.4b": 13, "2.7b": 18}[name]
GDN = [i for i, t in enumerate(types) if t != "full_attention"]
print(name, dtype, "carrier", CAR, "n GDN", len(GDN), flush=True)

# --- instrument the kernel: what decay does it actually apply?
cur = {"i": None}; stats = {}
def measure(g):
    g = g.detach().transpose(1, 2).contiguous().float()               # [B, H, T], as the kernel does
    pad = (64 - g.shape[-1] % 64) % 64; T = g.shape[-1]
    gp = F.pad(g, (0, pad)); gc = gp.reshape(*gp.shape[:2], -1, 64).cumsum(-1)
    step_true = g.exp()                                                # retention the maths asks for at each step
    adj = (gc[..., 1:] - gc[..., :-1]).exp().reshape(*g.shape[:2], -1)  # retention the float32 chunk code applies between neighbours (within chunk)
    # drop padded tail
    valid = torch.ones(gp.shape[-1], dtype=torch.bool, device=g.device); valid[T:] = False
    valid = valid.reshape(-1, 64)[:, 1:].reshape(-1)
    adj = adj[..., valid]
    s = stats.setdefault(cur["i"], dict(max_true=0.0, n_true=0, max_applied=0.0, n_applied=0, n=0, gmin=0.0))
    s["max_true"] = max(s["max_true"], float(step_true.max())); s["n_true"] += int((step_true > 1e-6).sum())
    s["max_applied"] = max(s["max_applied"], float(adj.max())); s["n_applied"] += int((adj > 1e-6).sum()); s["n"] += adj.numel()
    s["gmin"] = min(s["gmin"], float(gc.min()))
hooks = [m.model.layers[i].linear_attn.register_forward_pre_hook(lambda mod, a, i=i: cur.__setitem__("i", i)) for i in GDN]
if qwen:
    orig = Q.torch_chunk_gated_delta_rule
    def wrap(*a, **kw): measure(kw["g"]); return orig(*a, **kw)
    Q.torch_chunk_gated_delta_rule = wrap
else:
    for i in GDN:
        la = m.model.layers[i].linear_attn
        def wrap(*a, _o=la.chunk_gated_delta_rule, **kw): measure(kw["g"]); return _o(*a, **kw)
        la.chunk_gated_delta_rule = wrap

class NoMem:
    def __init__(self, layers): self.layers = layers
    def __enter__(self):
        self.keep = {i: m.model.layers[i].linear_attn.A_log.detach().clone() for i in self.layers}
        with torch.no_grad(): [m.model.layers[i].linear_attn.A_log.fill_(20.0) for i in self.layers]
    def __exit__(self, *a):
        with torch.no_grad(): [m.model.layers[i].linear_attn.A_log.copy_(k) for i, k in self.keep.items()]
class VHist:
    def __init__(self, layers): self.layers = layers
    def __enter__(self):
        self.keep = {i: vw(i)[0].detach().clone() for i in self.layers}
        with torch.no_grad():
            for i in self.layers: w, sl = vw(i); w[sl, :, :3] = 0
    def __exit__(self, *a):
        with torch.no_grad(): [vw(i)[0].copy_(k) for i, k in self.keep.items()]

L = 256; BS = 4 if dtype == torch.float32 else 2
def two(ids):
    with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS], chunk=256) for b in range(0, ids.shape[0], BS)]).float()
    return float(ls[:, :L-1].mean()), float(ls[:, L:2*L-1].mean()), bool(torch.isfinite(ls).all())
# r16 prompts, generator copied from the script under review
rng = np.random.default_rng(16016); Qp = 1019; FILL = list(range(500, 3000)); NEED = list(range(3000, 3200)); pr = []
for _ in range(200):
    A, B, C, Dd = rng.choice(NEED, size=4, replace=False).tolist()
    dist = int(rng.integers(300, 701)); r2 = Qp - dist; r1 = max(2, r2 - max(8, dist // 2))
    s = rng.choice(FILL, size=1020, replace=True).tolist(); s[r1], s[r1 + 1], s[r2], s[r2 + 1], s[Qp] = A, B, C, Dd, A; pr.append(s)
pr = torch.tensor(pr[:NS], device="cuda")
def summarise(tag, layers):
    w = {i: stats[i] for i in layers if i in stats}
    worst_t = max(w, key=lambda i: w[i]["max_true"]); worst_a = max(w, key=lambda i: w[i]["max_applied"])
    print(f"   {tag}: over wiped layers {layers if len(layers) < 4 else 'ALL GDN'}: max per-step retention exp(g) = {w[worst_t]['max_true']:.3g} (L{worst_t}); steps with retention > 1e-6: {sum(x['n_true'] for x in w.values())}"
          f" | as applied by float32 chunk code: max {w[worst_a]['max_applied']:.3g} (L{worst_a}), > 1e-6 at {sum(x['n_applied'] for x in w.values())} of {sum(x['n'] for x in w.values())} head-steps | most negative cumsum g {min(x['gmin'] for x in w.values()):.3g}", flush=True)

for seed in (256, 70256):
    seq = random_tokens(16, L, seed=seed)[:NS].cuda(); ids = torch.cat([seq, seq], 1)
    stats.clear(); b1, b2, _ = two(ids)
    print(f"\nseed {seed}, {NS} strings: intact first {b1:.3f} second {b2:.3f} drop {b1 - b2:.3f} | intact carrier max retention {stats[CAR]['max_true']:.3g}")
    for tag, cm, layers in [("carrier v history", VHist([CAR]), None), ("carrier no memory", NoMem([CAR]), [CAR]), ("ALL no memory", NoMem(GDN), GDN), ("ALL v history", VHist(GDN), None)]:
        stats.clear()
        with cm: f1, f2, fin = two(ids)
        print(f" {tag}: first {f1:.3f} ({f1 - b1:+.3f}) second {f2:.3f} ({f2 - b2:+.3f}) -> frac {(f1 - f2) / (b1 - b2):.3f} | frac if the intact first-copy loss is used as baseline {(b1 - f2) / (b1 - b2):.3f} | finite {fin}")
        if layers: summarise("wipe", layers)
print("\nr16 prompts (first %d):" % NS)
for tag, layers in [("carrier no memory", [CAR]), ("ALL no memory", GDN)]:
    stats.clear()
    with NoMem(layers), torch.no_grad():
        fin = True
        for b in range(0, NS, BS): fin &= bool(torch.isfinite(m.lm_head(m.model(pr[b:b+BS]).last_hidden_state[:, -1]).float()).all())
    print(" ", tag, "finite", fin); summarise("wipe", layers)
for h in hooks: h.remove()
