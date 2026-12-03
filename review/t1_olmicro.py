"""Review test 1: Olmicro 275M. Usage: t1_olmicro.py [f32|bf16]"""
import sys, os, json, torch, torch.nn.functional as F
sys.path.insert(0, "src"); sys.path.insert(0, "review")
from common import random_tokens, token_losses
from rv_common import *
from transformers import AutoModelForCausalLM
torch.manual_seed(0)
dt = sys.argv[1] if len(sys.argv) > 1 else "f32"; dtype = torch.float32 if dt == "f32" else torch.bfloat16
m = AutoModelForCausalLM.from_pretrained("bulk/models/olmicro-275m-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
print("fla in sys.modules:", "fla" in sys.modules, "| kernels:", "kernels" in sys.modules, "| training:", m.training, "| use_cache cfg:", m.config.use_cache)
types = m.config.layer_types; ATT = [i for i, t in enumerate(types) if t == "full_attention"]; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
print("ATT", ATT, "GDN", GDN, "conv class", type(m.model.layers[3].linear_attn.v_conv1d).__name__, "kernel fn", m.model.layers[3].linear_attn.chunk_gated_delta_rule.__name__)
REF = snap(m); TOT = total(m)

# ---------- 1. tap convention, conv module level ----------
print("\n== 1. tap convention (perturb conv input at position 5 only; which output positions change)")
def changed(conv, C, T=14, p=5):
    x = torch.randn(1, T, C, device="cuda", dtype=dtype); x2 = x.clone(); x2[:, p] += torch.randn(C, device="cuda", dtype=dtype)
    with torch.no_grad(): y, y2 = conv(x)[0], conv(x2)[0]
    return (y != y2).any(-1)[0].nonzero().flatten().tolist()
for i in GDN:
    for c in "qkv":
        conv = getattr(m.model.layers[i].linear_attn, f"{c}_conv1d"); w = conv.weight; keep = w.detach().clone(); C = w.shape[0]
        r = {"intact": changed(conv, C)}
        with torch.no_grad(): w[:, :, :3] = 0
        r["zero[:3]"] = changed(conv, C)
        with torch.no_grad(): w.copy_(keep); w[:, :, :2] = 0
        r["zero[:2]"] = changed(conv, C)
        with torch.no_grad(): w.copy_(keep); w[:, :, [0, 1, 3]] = 0
        r["only tap2"] = changed(conv, C)
        with torch.no_grad(): w.copy_(keep)
        ok = r == {"intact": [5, 6, 7, 8], "zero[:3]": [5], "zero[:2]": [5, 6], "only tap2": [6]}
        if i == 3 or not ok: print(f"L{i}{c} shape {tuple(w.shape)}", r, "OK" if ok else "*** UNEXPECTED")
assert total(m) == TOT

# ---------- real layer inputs ----------
L = 256; seq = random_tokens(2, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1)
cap_in, cap_out = {}, {}
hs = []
for i in GDN:
    hs.append(m.model.layers[i].linear_attn.register_forward_hook(lambda mod, a, kw, o, i=i: (cap_in.__setitem__(i, kw["hidden_states"].detach().clone()), cap_out.__setitem__(i, o.detach().clone()))[0] and None, with_kwargs=True))
with torch.no_grad(): m.model(ids)
for h in hs: h.remove()

# ---------- 3. no memory ----------
print("\n== 3. 'no memory' (A_log = 20): perturb the layer INPUT at t0, see how far the change reaches in the layer OUTPUT")
T0 = [10, 62, 63, 64, 130, 255, 256, 300, 448]
def reach(la, h, t0):
    h2 = h.clone(); h2[:, t0] = h[:, (t0 + 37) % h.shape[1]]
    with torch.no_grad(): o, o2 = la(h), la(h2)
    d = (o.float() - o2.float()).abs().amax(-1).amax(0)  # per position
    return float(d[:t0].max()) if t0 else 0.0, float(d[t0:t0 + 4].max()), float(d[t0 + 4:].max()) if t0 + 4 < len(d) else 0.0, bool(torch.isfinite(o).all())
for i in GDN:
    la = m.model.layers[i].linear_attn; h = cap_in[i]; A = la.A_log.detach().clone()
    # the standalone call must match what the model computed in its own forward (cache path)
    with torch.no_grad(): same = float((la(h).float() - cap_out[i].float()).abs().max())
    intact_far = max(reach(la, h, t)[2] for t in T0)
    sp = F.softplus(la.a_proj(h).float() + la.dt_bias).detach()  # [B, T, H]
    with torch.no_grad(): la.A_log.fill_(20.0)
    rr = [reach(la, h, t) for t in T0]
    g = (-la.A_log.float().exp() * sp).transpose(1, 2)  # [B, H, T]
    gc = g.reshape(g.shape[0], g.shape[1], -1, 64).cumsum(-1)
    dm = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).tril().exp().tril().detach()
    offdiag = float((dm - torch.eye(64, device="cuda")).abs().max())
    # hooked whole-model run under the lesion: finite?
    with torch.no_grad(): hid = m.model(ids).last_hidden_state; fin = bool(torch.isfinite(hid).all()) and bool(torch.isfinite(m.lm_head(hid[:, -4:]).float()).all())
    with torch.no_grad(): la.A_log.copy_(A)
    print(f"L{i}: standalone==in-model maxdiff {same:.2e} | intact far-reach {intact_far:.3g} | A_log=20: before {max(r[0] for r in rr):.3g} local {max(r[1] for r in rr):.3g} FAR(>t0+3) {max(r[2] for r in rr):.3g} finite {all(r[3] for r in rr)} model-finite {fin} | softplus min {float(sp.min()):.3g} median {float(sp.median()):.3g} max {float(sp.max()):.3g} | A intact {[round(x, 3) for x in A.float().exp().tolist()]} | decay off-diag max {offdiag:.3g}")
assert total(m) == TOT

# explicit formula at the carrier
print("\n== 3b. explicit memoryless formula at L3 under A_log = 20")
la = m.model.layers[3].linear_attn; h = cap_in[3]; A = la.A_log.detach().clone(); st = {}
orig = la.chunk_gated_delta_rule
def wrap(q, k, v, **kw):
    o, s = orig(q, k, v, **kw); st.update(q=q, k=k, v=v, o=o, **{x: kw[x] for x in ("g", "beta")}); return o, s
la.chunk_gated_delta_rule = wrap
with torch.no_grad():
    la.A_log.fill_(20.0); la(h); la.A_log.copy_(A)
la.chunk_gated_delta_rule = orig
def l2(x): return x.float() * torch.rsqrt((x.float() ** 2).sum(-1, keepdim=True) + 1e-6)
q, k, v, beta = st["q"], st["k"], st["v"], st["beta"]
exp_o = (l2(q) * l2(k)).sum(-1, keepdim=True) / (q.shape[-1] ** 0.5) * beta.float()[..., None] * v.float()
print("q,k,v shapes", tuple(q.shape), tuple(k.shape), tuple(v.shape), "| max |kernel out - (q.k) beta v| =", float((st["o"].float() - exp_o).abs().max()), "| out scale", float(st["o"].float().abs().mean()))

# ---------- 9. per-head v layout ----------
print("\n== 9. per-head v-conv channel layout at L3 (lesion head-h block, which heads of the kernel's value input change)")
nvh, vd = m.config.linear_num_value_heads, m.config.linear_value_head_dim
def getv():
    st.clear(); la.chunk_gated_delta_rule = wrap
    with torch.no_grad(): la(h)
    la.chunk_gated_delta_rule = orig; return st["v"].clone(), st["q"].clone(), st["k"].clone()
v0, q0, k0 = getv(); w = la.v_conv1d.weight; keep = w.detach().clone(); okh = True
for hh in range(nvh):
    with torch.no_grad(): w[hh * vd:(hh + 1) * vd, :, :3] = 0
    v1, q1, k1 = getv()
    with torch.no_grad(): w.copy_(keep)
    ch = (v1 != v0).flatten(0, 1).any(-1).any(0).nonzero().flatten().tolist()
    okh &= (ch == [hh]) and bool((q1 == q0).all()) and bool((k1 == k0).all())
print("nvh", nvh, "vd", vd, "v weight", tuple(w.shape), "num_k_heads", m.config.linear_num_key_heads, "| each block changes only its own head:", okh)
assert total(m) == TOT

# ---------- 6. token_losses and the copy measure ----------
print("\n== 6. token_losses alignment")
with torch.no_grad():
    ls = token_losses(m, ids, chunk=256); lg = m(ids).logits.float()
    ref = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(ids.shape[0], -1)
print("shape", tuple(ls.shape), "max diff vs direct CE", float((ls.float() - ref).abs().max()), "| first-copy mean", float(ls[:, :L-1].mean()), "second-copy mean", float(ls[:, L:2*L-1].mean()), "| loss at index L-1 (predicts first token of copy 2)", float(ls[:, L-1].mean()))
# index t of ls predicts token t+1: check with a hand position
t = 300; print("ls[0,300] == CE(logits[0,300], ids[0,301]):", float(ls[0, t]), float(F.cross_entropy(lg[0, t][None], ids[0, t + 1][None])))

# ---------- 7. attentions ----------
print("\n== 7. attentions layout / alignment")
m.config._attn_implementation = "eager"
for a in ATT: m.model.layers[a].self_attn.config._attn_implementation = "eager"
L2 = 64; s2 = random_tokens(2, L2, seed=999).cuda(); ids2 = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
hk = {}; hs = [m.model.layers[a].self_attn.register_forward_hook(lambda mod, i, o, a=a: hk.__setitem__(a, o[1].detach())) for a in ATT]
with torch.no_grad(): raw = m.model(ids2, output_attentions=True).attentions
for h_ in hs: h_.remove()
As = [x for x in raw if x is not None]
print("len(attentions)", len(raw), "non-None", len(As), "len(ATT)", len(ATT))
for a, Aw in zip(ATT, As):
    Aw = Aw.float(); up = float(torch.triu(Aw, diagonal=1).abs().max()); rs = float((Aw.sum(-1) - 1).abs().max())
    ind = Aw[:, :, pos, pos - L2 + 1].mean((0, 2))
    # brute-force induction score
    bf = torch.stack([Aw[:, :, L2 + j, j + 1] for j in range(L2)], -1).mean((0, 2))
    print(f"L{a}: shape {tuple(Aw.shape)} matches hooked layer {bool((hk[a].float() == Aw).all())} | mass on future keys {up:.2g} | row-sum err {rs:.2g} | fancy-index == brute force {bool(torch.allclose(ind, bf))} | max ind {float(ind.max()):.3f} | key token == next-after-previous-occurrence {bool((ids2[:, pos - L2 + 1] == ids2[:, (pos + 1).clamp(max=2*L2-1)])[:, :-1].all())}")

# ---------- 5. path patching ----------
print("\n== 5. path patching hook (carrier 3 -> attention 4)")
carrier, tgt = 3, 4; w = m.model.layers[carrier].linear_attn.v_conv1d.weight; keep = w.detach().clone(); att = m.model.layers[tgt].self_attn
cap = {}; hc = m.model.layers[tgt].input_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
BS = 1; clean, corr = [], []
with torch.no_grad():
    for b in range(0, 2, BS): m.model(ids[b:b+BS]); clean.append(cap["x"])
    w[:, :, :3] = 0
    for b in range(0, 2, BS): m.model(ids[b:b+BS]); corr.append(cap["x"])
    w.copy_(keep)
hc.remove()
print("clean vs lesioned capture differ:", float((clean[0].float() - corr[0].float()).abs().max()), "| batches differ from each other:", float((corr[0].float() - corr[1].float()).abs().max()))
for proj in ["q_proj", "k_proj"]:
    st2 = {"j": 0}; h1 = getattr(att, proj).register_forward_pre_hook(lambda mod, a: (corr[st2["j"]],))
    seen = {}; obs = [getattr(att, p).register_forward_pre_hook(lambda mod, a, p=p: seen.__setitem__(p, a[0].detach())) for p in ["q_proj", "k_proj", "v_proj", "attn_gate"]]
    res = []
    with torch.no_grad():
        for j, b in enumerate(range(0, 2, BS)):
            st2["j"] = j; m.model(ids[b:b+BS])
            res.append({p: ("LESIONED" if torch.equal(seen[p], corr[j]) else "clean" if torch.allclose(seen[p].float(), clean[j].float(), atol=1e-5) else "OTHER") for p in seen})
    h1.remove(); [o.remove() for o in obs]
    print("patch", proj, "-> inputs seen per batch:", res)
print("hooks left on attention:", sum(len(getattr(att, p)._forward_pre_hooks) for p in ["q_proj", "k_proj", "v_proj", "attn_gate"]))
assert total(m) == TOT

# ---------- 4. restoration: the scripts' own context managers ----------
print("\n== 4. restoration (classes extracted verbatim from the scripts)")
def run_cm(tag, script, cls, make, seqs):
    ns = dict(torch=torch, m=m, name="275m", **make); src = extract(script, cls)
    for c in cls: exec(src[c], ns)
    bad = 0
    for label, build in seqs:
        cms = build(ns)
        import contextlib
        with contextlib.ExitStack() as es:
            for cm in cms: es.enter_context(cm)
            inside = diff_report(m, REF)
        after = diff_report(m, REF)
        if after:
            bad += 1
            with torch.no_grad(): [q_.copy_(REF[n_]) for n_, q_ in m.named_parameters() if n_ in REF]  # reviewer's reset so one leak does not contaminate the next check
        print(f"  [{tag}] {label}: inside -> { {k.replace('model.layers.', 'L').replace('.linear_attn', ''): v for k, v in list(inside.items())[:3]} }{' ...(%d tensors)' % len(inside) if len(inside) > 3 else ''} | leak after exit: {bool(after)}")
    return bad
H = slice(0, 3)
olm = dict(conv_rows=lambda i, c: (getattr(m.model.layers[i].linear_attn, f"{c}_conv1d").weight, slice(None)))
bad = run_cm("r16", "src/r16_cheng_probe.py", ["Lesion", "NoMemory"], olm, [
    ("all q", lambda ns: [ns["Lesion"]([(i, "q", H) for i in GDN])]),
    ("all qkv", lambda ns: [ns["Lesion"]([(i, c, H) for i in GDN for c in "qkv"])]),
    ("all keep t1", lambda ns: [ns["Lesion"]([(i, c, slice(0, 2)) for i in GDN for c in "qkv"])]),
    ("all no memory", lambda ns: [ns["NoMemory"](GDN)]),
    ("carrier v", lambda ns: [ns["Lesion"]([(3, "v", H)])]),
    ("carrier v keep t1", lambda ns: [ns["Lesion"]([(3, "v", slice(0, 2))])]),
    ("carrier no memory", lambda ns: [ns["NoMemory"]([3])]),
    ("all v except carrier", lambda ns: [ns["Lesion"]([(i, "v", H) for i in GDN if i != 3])]),
])
vr = dict(vrows=lambda i: (m.model.layers[i].linear_attn.v_conv1d.weight, slice(None)))
for s in ["src/r17_second_carrier.py", "src/r18_confirm_stages.py"]:
    bad += run_cm(os.path.basename(s)[:3], s, ["V"], vr, [("V([3])", lambda ns: [ns["V"]([3])]), ("V([3, 8])", lambda ns: [ns["V"]([3, 8])]), ("V([3, 3]) duplicate (not used by scripts)", lambda ns: [ns["V"]([3, 3])])])
print("leaks:", bad, "| total param checksum unchanged:", total(m) == TOT)
with torch.no_grad(): [p.copy_(REF[n]) for n, p in m.named_parameters() if n in REF]
