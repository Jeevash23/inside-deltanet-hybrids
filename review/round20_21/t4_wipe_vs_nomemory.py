"""Item 3 in depth + item 5 fragility, CPU only. Usage (from the project folder): t4_wipe_vs_nomemory.py
A. synthetic: when does A_log=20 (NoMemory) fail to wipe?  B. Olmicro 275m on CPU, the 12 explore windows cut into
48 segments of 256 tokens: c=60 wipe vs NoMemory token by token, and how stable the per-kind 'recovered' ratios are."""
import sys, os, math, random, torch, torch.nn.functional as F, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "review/round20_21")
import r19_common as RC
from rv import olmicro_module, own_token_only
torch.manual_seed(0); torch.set_num_threads(6)
OM, _ = olmicro_module(); fn = OM.torch_chunk_gated_delta_rule
# ---- A. synthetic ----
B, T, H, dk, dv = 1, 64, 1, 8, 6
q = torch.randn(B, T, H, dk); k = torch.randn(B, T, H, dk); v = torch.randn(B, T, H, dv); beta = torch.rand(B, T, H)
own = own_token_only(q, k, v, beta)
print("[A] synthetic chunk of 64 tokens, g = -exp(20) * softplus(x). x = 0 everywhere except tokens 30..39:")
for xs in (0.0, -10.0, -13.0, -15.0, -18.0, -21.0, -25.0):
    x = torch.zeros(B, T, H); x[:, 30:40] = xs
    g = -math.exp(20.0) * F.softplus(x)
    o, _ = fn(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    leak = (o.double() - own).abs().amax(-1)[0, :, 0]; where = (leak > 1e-5).nonzero().flatten().tolist()
    gc = g.transpose(1, 2).cumsum(-1); step = (gc[..., 1:] - gc[..., :-1])[0, 0, 29:39]
    print(f"    x={xs:6.1f}: true g there {g[0, 30, 0].item():.3e}; float32 cumsum step actually applied {step.max().item():.3e}; tokens whose output is not own-token-only: {where}")
    o60, _ = fn(q, k, v, g=-0.01 * F.softplus(x) - 60.0, beta=beta, use_qk_l2norm_in_kernel=True)
    assert (o60.double() - own).abs().max() < 1e-5
print("    (the c=60 route passed the own-token-only check in every case above)")
# ---- B. real model on CPU ----
from transformers import AutoModelForCausalLM, AutoTokenizer
p = "bulk/models/olmicro-275m-base/main"
m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.float32).eval(); tok = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
types = list(m.config.layer_types); info = dict(types=types, gdn=[i for i, t in enumerate(types) if t != "full_attention"]); gdn = info["gdn"]; name = "275m"
REC = []
def recorder(f):
    def rec(*a, g=None, **kw):
        out = f(*a, g=g, **kw); REC.append(dict(q=a[0], k=a[1], v=a[2], g=g, beta=kw["beta"], out=out[0])); return out
    return rec
for i in gdn: la = m.model.layers[i].linear_attn; la.chunk_gated_delta_rule = recorder(la.chunk_gated_delta_rule)   # sits under the script's wrapper: sees shifted g
src = open("src/r20_horizon.py").read().split("\n"); ns = dict(name=name, m=m, info=info); exec("\n".join(src[4:13]), ns); EXTRA = ns["EXTRA"]
text = open(os.path.join(RC.HERE, "bulk", "data", "wikitext103_test.txt")).read()
arts = [a for a in text.split("\n = ") if len(a) > 2000]; rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx)
rows = []
for j in idx[:len(idx) // 2]:
    x = tok(arts[j])["input_ids"][:1024]
    if len(x) == 1024: rows.append(x)
    if len(rows) == 12: break
segs = [r[s:s + 256] for r in rows for s in range(0, 1024, 256)]; win_of = np.repeat(np.arange(12), 4)
ids = torch.tensor(segs); N, T = ids.shape
ns2 = dict(np=np, ids=ids, N=N, T=T); exec("\n".join(src[22:27]), ns2); kind = ns2["kind"]; pos = np.tile(np.arange(1, T), (N, 1))
stats = dict(resid_wipe=0.0, resid_nomem=0.0, nomem_bad_steps=0, nomem_steps=0, nomem_gmax=-1e30)
def run(tag=None):
    out = []
    for b in range(0, N, 2):
        REC.clear()
        with torch.no_grad(): out.append(RC.tok_losses(m, ids[b:b + 2]))
        if tag:
            for r in REC:
                own = own_token_only(r["q"], r["k"], r["v"], r["beta"]); res = ((r["out"].double() - own).abs().max() / own.abs().max()).item()
                stats["resid_" + tag] = max(stats["resid_" + tag], res)
                if tag == "nomem":
                    gc = r["g"].transpose(1, 2).reshape(2, -1, T // 64, 64).cumsum(-1); st = gc[..., 1:] - gc[..., :-1]
                    stats["nomem_bad_steps"] += int((st > -40).sum()); stats["nomem_steps"] += st.numel(); stats["nomem_gmax"] = max(stats["nomem_gmax"], r["g"].max().item())
    return torch.cat(out).numpy()
base = run()
EXTRA["c"] = 60.0; wipe = run("wipe"); EXTRA["c"] = 0.0
with RC.NoMemory(m, gdn): nomem = run("nomem")
d = np.abs(wipe - nomem)
print(f"[B] 48 segments x 255 predicted tokens. kernel output vs own-token-only closed form, worst layer/batch: c=60 {stats['resid_wipe']:.2e}; NoMemory {stats['resid_nomem']:.2e}")
print(f"[B] NoMemory: largest g (closest to 0) {stats['nomem_gmax']:.3e}; within-chunk steps where the float32 cumsum applied less than 40 nats of decay: {stats['nomem_bad_steps']} of {stats['nomem_steps']}")
print(f"[B] per-token loss c=60 vs NoMemory: max |diff| {d.max():.3e}; tokens differing by > 1e-3: {int((d > 1e-3).sum())}; means {wipe.mean():.5f} vs {nomem.mean():.5f}; |diff of means| {abs(wipe.mean() - nomem.mean()):.2e}")
again = run(); print(f"[B] intact rerun bitwise equal after wipe and NoMemory: {np.array_equal(again, base)}")
def summary(ls):
    return {"all": float(ls.mean()), "new": float(ls[kind == 0].mean()), "seen": float(ls[kind == 1].mean()), "copy": float(ls[kind == 2].mean()),
            "pos_1_15": float(ls[pos < 16].mean()), "pos_16_255": float(ls[(pos >= 16) & (pos < 256)].mean())}
masks = {"all": np.ones_like(kind, bool), "new": kind == 0, "seen": kind == 1, "copy": kind == 2, "pos_1_15": pos < 16, "pos_16_255": pos >= 16}
si, sw = summary(base), summary(wipe)
print("[B] 256-token proxy of r20's table (NOT the 1024-token runs): intact, wipe, denominator wipe - intact, tokens in the cell")
for kname in si: print(f"      {kname:11s} intact {si[kname]:.3f}  wipe {sw[kname]:.3f}  denom {sw[kname] - si[kname]:+.3f}  n {int(masks[kname].sum())}")
rs = np.random.default_rng(0)
for h in (4, 64):
    EXTRA["c"] = math.log(2) / h; ls = run(); EXTRA["c"] = 0.0; s = summary(ls)
    line = []
    for kname, mk in masks.items():
        rec = (sw[kname] - s[kname]) / (sw[kname] - si[kname])
        # bootstrap over the 12 source windows (4 segments each), per cell, sums so that cells with few tokens are weighted correctly
        num = np.array([((wipe - ls) * mk)[win_of == w].sum() for w in range(12)]); den = np.array([((wipe - base) * mk)[win_of == w].sum() for w in range(12)])
        bs = []
        for _ in range(2000):
            j = rs.integers(0, 12, 12); bs.append(num[j].sum() / den[j].sum())
        line.append(f"{kname} {rec:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
    print(f"[B] h={h}: recovered with a 12-window bootstrap interval per cell: " + "; ".join(line))
