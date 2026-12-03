"""Round 16. Cheng et al.'s recall probe (bind-match-copy repo, data/prompts.py make_pair 'clean') on Olmicro and Qwen3.5.
Prompt = 1020 random filler ids (500-3000), record A B at r1, distractor C D at r2 = q - dist (dist 300-700),
r1 = r2 - max(8, dist // 2), query A at position 1019. Needles A, B, C, D distinct from 3000-3200.
Margin = logit(B) - logit(D) at the query position. 200 prompts (their protocol).
Usage: r16_cheng_probe.py <olmicro size | qwen-0.8B | qwen-2B> [full]"""
import sys, json, torch, numpy as np
sys.path.insert(0, "src")
from transformers import AutoModelForCausalLM, AutoConfig, Qwen3_5ForCausalLM

name = sys.argv[1]; full = len(sys.argv) > 2 and sys.argv[2] == "full"
if name.startswith("qwen"):
    size = name.split("-")[1]; p = f"bulk/models/Qwen3.5-{size}-Base"
    cfg = AutoConfig.from_pretrained(p); tcfg = cfg.text_config
    dtype = torch.float32 if size == "0.8B" else torch.bfloat16
    m = Qwen3_5ForCausalLM.from_pretrained(p, config=tcfg, dtype=dtype, device_map="cuda",
                                           key_mapping={r"^model\.language_model\.": "model."}).eval()
    kd = tcfg.linear_key_head_dim * tcfg.linear_num_key_heads; vdim = tcfg.linear_value_head_dim * tcfg.linear_num_value_heads
    SL = {"q": slice(0, kd), "k": slice(kd, 2 * kd), "v": slice(2 * kd, 2 * kd + vdim)}
    def conv_rows(i, c): return m.model.layers[i].linear_attn.conv1d.weight, SL[c]
    types = tcfg.layer_types
    CARRIER = json.load(open(f"results/r15_qwen_{size}_explore.json"))["carrier"][0]
else:
    size = name; dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
    m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{size}-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
    def conv_rows(i, c): return getattr(m.model.layers[i].linear_attn, f"{c}_conv1d").weight, slice(None)
    types = m.config.layer_types
    CARRIER = {"275m": 3, "450m": 8, "810m": 8, "1.4b": 13, "2.7b": 18}[size]
GDN = [i for i, t in enumerate(types) if t != "full_attention"]

# prompts, exactly as make_pair('clean') with their pools; numpy rng seeded for reproducibility
rng = np.random.default_rng(16016); N = 200; Q = 1019
FILL = list(range(500, 3000)); NEED = list(range(3000, 3200))
ids, T, D = [], [], []
for _ in range(N):
    A, B, C, Dd = rng.choice(NEED, size=4, replace=False).tolist()
    dist = int(rng.integers(300, 701)); r2 = Q - dist; r1 = max(2, r2 - max(8, dist // 2))
    s = rng.choice(FILL, size=1020, replace=True).tolist()
    s[r1], s[r1 + 1], s[r2], s[r2 + 1], s[Q] = A, B, C, Dd, A
    ids.append(s); T.append(B); D.append(Dd)
ids = torch.tensor(ids, device="cuda"); T = torch.tensor(T, device="cuda"); D = torch.tensor(D, device="cuda")
BS = 4 if dtype == torch.float32 else (1 if name in ("1.4b", "2.7b", "qwen-2B") else 2)

def margins():
    out = []
    with torch.no_grad():
        for b in range(0, N, BS):
            h = m.model(ids[b:b+BS]).last_hidden_state[:, -1]
            lg = m.lm_head(h).float()
            out.append(lg.gather(1, T[b:b+BS, None])[:, 0] - lg.gather(1, D[b:b+BS, None])[:, 0])
    return torch.cat(out).cpu().numpy()

class Lesion:
    def __init__(self, items): self.items = items; self.keep = {}
    def __enter__(self):
        with torch.no_grad():
            for i, c, taps in self.items:
                w, sl = conv_rows(i, c); key = (i, "all") if name.startswith("qwen") else (i, c)  # Qwen has one conv for q, k, v
                if key not in self.keep: self.keep[key] = (w, w.detach().clone())
                w[sl, :, taps] = 0
    def __exit__(self, *a):
        with torch.no_grad():
            for w, k in self.keep.values(): w.copy_(k)
class NoMemory:
    def __init__(self, layers): self.layers = layers; self.keep = {}
    def __enter__(self):
        with torch.no_grad():
            for i in self.layers: la = m.model.layers[i].linear_attn; self.keep[i] = la.A_log.detach().clone(); la.A_log.fill_(20.0)
    def __exit__(self, *a):
        with torch.no_grad():
            for i, k in self.keep.items(): m.model.layers[i].linear_attn.A_log.copy_(k)
H = slice(0, 3)
brng = np.random.default_rng(0)
def boot(x): b = [x[brng.integers(0, len(x), len(x))].mean() for _ in range(2000)]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

clean = margins(); cm = float(clean.mean())
res = {"model": name, "carrier": CARRIER, "n": N, "clean_margin": cm, "clean_ci": boot(clean), "clean_positive": float((clean > 0).mean())}
print(name, "clean margin", round(cm, 3), "positive", res["clean_positive"], flush=True)
def rec(k, mg):
    d = mg - clean; res[k] = dict(kept=float(mg.mean() / cm), change=float(d.mean()), change_ci=boot(d))
    print(name, k, "kept", round(res[k]["kept"], 3), "change", round(res[k]["change"], 3), flush=True)
for c in "qkv":
    with Lesion([(i, c, H) for i in GDN]): rec(f"all_{c}_history", margins())
with Lesion([(i, c, H) for i in GDN for c in "qkv"]): rec("all_qkv_history", margins())
# Cheng's "retain current + predecessor" everywhere: zero taps t-2 and t-3 in all convs
with Lesion([(i, c, slice(0, 2)) for i in GDN for c in "qkv"]): rec("all_keep_t1", margins())
with NoMemory(GDN): rec("all_no_memory", margins())
with Lesion([(CARRIER, "v", H)]): rec("carrier_v_history", margins())
with Lesion([(CARRIER, "v", slice(0, 2))]): rec("carrier_v_keep_t1", margins())
with NoMemory([CARRIER]): rec("carrier_no_memory", margins())
with Lesion([(i, "v", H) for i in GDN if i != CARRIER]): rec("all_v_history_except_carrier", margins())
if full:
    for i in GDN:
        for c in "qkv":
            with Lesion([(i, c, H)]): rec(f"L{i}{c}_history", margins())
    worst = sorted((res[f"L{i}{c}_history"]["kept"], i, c) for i in GDN for c in "qkv")[:5]
    res["top5_single"] = worst; print(name, "top5 single", worst, flush=True)
json.dump(res, open(f"results/r16_cheng_probe_{name}.json", "w"), indent=1)
