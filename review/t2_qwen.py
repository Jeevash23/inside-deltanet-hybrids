"""Review test 2: Qwen3.5-0.8B-Base. Usage: t2_qwen.py [f32|bf16]"""
import sys, os, json, contextlib, torch, torch.nn.functional as F
sys.path.insert(0, "src"); sys.path.insert(0, "review")
from common import random_tokens, token_losses
from rv_common import *
from transformers import AutoConfig, Qwen3_5ForCausalLM
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
torch.manual_seed(0)
dt = sys.argv[1] if len(sys.argv) > 1 else "f32"; dtype = torch.float32 if dt == "f32" else torch.bfloat16
size = "0.8B"; p = f"bulk/models/Qwen3.5-{size}-Base"
cfg = AutoConfig.from_pretrained(p); tcfg = getattr(cfg, "text_config", cfg)
m, info = Qwen3_5ForCausalLM.from_pretrained(p, config=tcfg, dtype=dtype, device_map="cuda", attn_implementation="eager",
                                             key_mapping={r"^model\.language_model\.": "model."}, output_loading_info=True)
m = m.eval()
print("loading info:", {k: (len(v), list(v)[:4]) for k, v in info.items() if isinstance(v, (list, set, tuple))})
print("lm_head is embeddings object:", m.lm_head.weight is m.model.embed_tokens.weight, "| gpu alloc GB", round(torch.cuda.memory_allocated() / 2**30, 2))
print("fla:", "fla" in sys.modules, "| kernels:", "kernels" in sys.modules, "| causal_conv1d:", "causal_conv1d" in sys.modules, "| training:", m.training, "| use_cache:", tcfg.use_cache)
types = tcfg.layer_types; ATT = [i for i, t in enumerate(types) if t == "full_attention"]; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
kd = tcfg.linear_key_head_dim * tcfg.linear_num_key_heads; vdim = tcfg.linear_value_head_dim * tcfg.linear_num_value_heads
SL = {"q": slice(0, kd), "k": slice(kd, 2 * kd), "v": slice(2 * kd, 2 * kd + vdim)}
def convw(i): return m.model.layers[i].linear_attn.conv1d.weight
print("ATT", ATT, "kd", kd, "vdim", vdim, "conv weight", tuple(convw(14).shape), "heads k/v", tcfg.linear_num_key_heads, tcfg.linear_num_value_heads, "kernel", tcfg.linear_conv_kernel_dim)
REF = snap(m); TOT = total(m)

# real layer inputs
L = 256; seq = random_tokens(2, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1)
cap_in, cap_out = {}, {}
def mk(i):
    def hook(mod, a, kw, o): cap_in[i] = kw["hidden_states"].detach().clone(); cap_out[i] = o.detach().clone()
    return hook
hs = [m.model.layers[i].linear_attn.register_forward_hook(mk(i), with_kwargs=True) for i in GDN]
with torch.no_grad(): m.model(ids)
for h in hs: h.remove()

# capture what the kernel receives
st = {}; orig = Q.torch_chunk_gated_delta_rule
def wrap(query, key, value, **kw):
    o, s = orig(query, key, value, **kw); st.update(q=query.detach().clone(), k=key.detach().clone(), v=value.detach().clone(), o=o.detach().clone(), g=kw["g"], beta=kw["beta"], n=st.get("n", 0) + 1); return o, s
def qkv(la, h):
    Q.torch_chunk_gated_delta_rule = wrap
    try:
        with torch.no_grad(): la(h)
    finally: Q.torch_chunk_gated_delta_rule = orig
    return st["q"], st["k"], st["v"]

print("\n== 1+2. tap convention and channel slices (perturb layer input at t0 = 40; which positions of the kernel's query/key/value change)")
t0 = 40
def pos_changed(a, b): return (a != b).flatten(2).any(-1).any(0).nonzero().flatten().tolist()
allok = True
for i in GDN:
    la = m.model.layers[i].linear_attn; h = cap_in[i]; h2 = h.clone(); h2[:, t0] = h[:, t0 + 37]; w = convw(i); keep = w.detach().clone()
    base = [x.clone() for x in qkv(la, h)]; pert = [x.clone() for x in qkv(la, h2)]
    r = {"intact": [pos_changed(a, b) for a, b in zip(base, pert)]}
    for c in "qkv":
        for tag, taps, want in [("hist", slice(0, 3), [t0]), ("keep_t1", slice(0, 2), [t0, t0 + 1])]:
            with torch.no_grad(): w[SL[c], :, taps] = 0
            b2 = [x.clone() for x in qkv(la, h)]; p2 = [x.clone() for x in qkv(la, h2)]
            with torch.no_grad(): w.copy_(keep)
            which = [bool((a != b).any()) for a, b in zip(base, b2)]           # which of q,k,v does the slice lesion alter at all
            reach = [pos_changed(a, b) for a, b in zip(b2, p2)]
            j = "qkv".index(c); ok = which == [x == c for x in "qkv"] and reach[j] == want and all(reach[x] == [t0, t0 + 1, t0 + 2, t0 + 3] for x in range(3) if x != j)
            allok &= ok
            if i == 14 or not ok: print(f"L{i} lesion {c}/{tag}: alters (q,k,v) = {which} | perturbation reach q {reach[0]} k {reach[1]} v {reach[2]}", "OK" if ok else "*** UNEXPECTED")
    allok &= r["intact"] == [[t0, t0 + 1, t0 + 2, t0 + 3]] * 3
print("kernel wrapper calls:", st["n"], "| q,k,v shapes", tuple(st["q"].shape), tuple(st["k"].shape), tuple(st["v"].shape), "| ALL GDN layers as expected:", allok)
assert total(m) == TOT

print("\n== 3. 'no memory' (A_log = 20)")
T0 = [10, 62, 63, 64, 130, 255, 256, 300, 448]
def reach(la, h, t0):
    h2 = h.clone(); h2[:, t0] = h[:, (t0 + 37) % h.shape[1]]
    with torch.no_grad(): o, o2 = la(h), la(h2)
    d = (o.float() - o2.float()).abs().amax(-1).amax(0)
    return float(d[:t0].max()), float(d[t0:t0 + 4].max()), float(d[t0 + 4:].max()), bool(torch.isfinite(o).all())
worst = dict(far=0.0, off=0.0, spmin=9.0, fin=True, same=0.0)
for i in GDN:
    la = m.model.layers[i].linear_attn; h = cap_in[i]; A = la.A_log.detach().clone()
    with torch.no_grad(): same = float((la(h).float() - cap_out[i].float()).abs().max())
    intact_far = max(reach(la, h, t)[2] for t in T0)
    with torch.no_grad(): sp = F.softplus(la.in_proj_a(h).float() + la.dt_bias)
    with torch.no_grad(): la.A_log.fill_(20.0)
    rr = [reach(la, h, t) for t in T0]
    qq, kk, vv = qkv(la, h)
    def l2(x): return x.float() * torch.rsqrt((x.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    exp_o = (l2(qq) * l2(kk)).sum(-1, keepdim=True) / (qq.shape[-1] ** 0.5) * st["beta"].float()[..., None] * vv.float()
    ferr = float((st["o"].float() - exp_o).abs().max()); osc = float(st["o"].float().abs().max())
    g = (-la.A_log.float().exp() * sp).transpose(1, 2); gc = g.reshape(g.shape[0], g.shape[1], -1, 64).cumsum(-1)
    dm = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).tril().exp().tril(); off = float((dm - torch.eye(64, device="cuda")).abs().max())
    with torch.no_grad(): hid = m.model(ids).last_hidden_state; fin = bool(torch.isfinite(hid).all())
    with torch.no_grad(): la.A_log.copy_(A)
    far = max(r[2] for r in rr); worst.update(far=max(worst["far"], far), off=max(worst["off"], off), spmin=min(worst["spmin"], float(sp.min())), fin=worst["fin"] and fin and all(r[3] for r in rr), same=max(worst["same"], same))
    if i in (10, 14) or far > 0 or off > 0:
        print(f"L{i}: standalone==in-model {same:.1e} | intact far-reach {intact_far:.3g} | A_log=20: before {max(r[0] for r in rr):.3g} local {max(r[1] for r in rr):.3g} FAR {far:.3g} | formula err {ferr:.2g} (out max {osc:.3g}) | softplus min {float(sp.min()):.3g} med {float(sp.median()):.3g} max {float(sp.max()):.3g} | A intact min/max {float(A.float().exp().min()):.3g}/{float(A.float().exp().max()):.3g} | decay off-diag {off:.3g} | model finite {fin}")
print("worst over all GDN layers:", worst)
assert total(m) == TOT

print("\n== 6. token_losses alignment")
with torch.no_grad():
    ls = token_losses(m, ids[:1], chunk=256); hid = m.model(ids[:1]).last_hidden_state
    sel = torch.tensor([0, 1, 100, 254, 255, 256, 257, 400, 510], device="cuda")
    ref = F.cross_entropy(m.lm_head(hid[0, sel]).float(), ids[0, sel + 1], reduction="none")
print("shape", tuple(ls.shape), "max diff vs direct CE at 9 probe positions", float((ls[0, sel].float() - ref).abs().max()), "| first", float(ls[:, :L-1].mean()), "second", float(ls[:, L:2*L-1].mean()))
del hid, ref; torch.cuda.empty_cache()

print("\n== 7. attentions layout / alignment")
L2 = 64; s2 = random_tokens(2, L2, seed=999).cuda(); x = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
hk = {}; hs = [m.model.layers[a].self_attn.register_forward_hook(lambda mod, i, o, a=a: hk.__setitem__(a, o[1].detach())) for a in ATT]
with torch.no_grad(): raw = m(x[:, :], output_attentions=True, logits_to_keep=1).attentions; raw2 = m.model(x, output_attentions=True).attentions
for h_ in hs: h_.remove()
As = [a for a in raw if a is not None]; As2 = [a for a in raw2 if a is not None]
print("len(attentions)", len(raw), "non-None", len(As), "len(ATT)", len(ATT), "| m() vs m.model() same:", all(torch.equal(a, b) for a, b in zip(As, As2)))
for a, Aw in zip(ATT, As):
    Aw = Aw.float(); bf = torch.stack([Aw[:, :, L2 + j, j + 1] for j in range(L2)], -1).mean((0, 2)); ind = Aw[:, :, pos, pos - L2 + 1].mean((0, 2))
    print(f"L{a}: shape {tuple(Aw.shape)} matches hooked {bool((hk[a].float() == Aw).all())} | future mass {float(torch.triu(Aw, 1).abs().max()):.2g} | row-sum err {float((Aw.sum(-1) - 1).abs().max()):.2g} | fancy == brute {bool(torch.allclose(ind, bf))} | max ind {float(ind.max()):.3f}")

print("\n== 5. path patching hook (carrier 14 -> attention 15)")
car, tgt = 14, 15; w = convw(car); keep = w.detach().clone(); att = m.model.layers[tgt].self_attn
cap = {}; hc = m.model.layers[tgt].input_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
clean, corr = [], []
with torch.no_grad():
    for b in range(2): m.model(ids[b:b+1]); clean.append(cap["x"])
    w[SL["v"], :, :3] = 0
    for b in range(2): m.model(ids[b:b+1]); corr.append(cap["x"])
    w.copy_(keep)
hc.remove()
for proj in ["q_proj", "k_proj", "v_proj"]:
    st2 = {"j": 0}; h1 = getattr(att, proj).register_forward_pre_hook(lambda mod, a: (corr[st2["j"]],))
    seen = {}; obs = [getattr(att, pp).register_forward_pre_hook(lambda mod, a, pp=pp: seen.__setitem__(pp, a[0].detach())) for pp in ["q_proj", "k_proj", "v_proj"]]
    res = []
    with torch.no_grad():
        for j in range(2):
            st2["j"] = j; m.model(ids[j:j+1])
            res.append({pp: ("LESIONED" if torch.equal(seen[pp], corr[j]) else "clean" if torch.allclose(seen[pp].float(), clean[j].float(), atol=1e-5) else "OTHER") for pp in seen})
    h1.remove(); [o.remove() for o in obs]
    print("patch", proj, "->", res)
print("q_proj out features", att.q_proj.out_features, "= 2 x heads x head_dim", 2 * tcfg.num_attention_heads * att.head_dim, "(second half of each head's block is the output gate) | modules in attention:", [n for n, _ in att.named_children()])
assert total(m) == TOT

print("\n== 4. restoration (classes extracted verbatim from the scripts)")
def run_cm(tag, script, cls, make, seqs):
    ns = dict(torch=torch, m=m, **make); src = extract(script, cls)
    for c in cls: exec(src[c], ns)
    bad = 0
    for label, build in seqs:
        with contextlib.ExitStack() as es:
            for cm in build(ns): es.enter_context(cm)
            inside = diff_report(m, REF)
        after = diff_report(m, REF)
        if after:
            bad += 1
            with torch.no_grad(): [q_.copy_(REF[n_]) for n_, q_ in m.named_parameters() if n_ in REF]
        short = {k.replace("model.layers.", "L").replace(".linear_attn", ""): (v["ch"][:2], v["taps"], v["block_fully_changed"], v["now_zero"]) if "ch" in v else v for k, v in inside.items()}
        ks = list(short)[:2]
        print(f"  [{tag}] {label}: inside -> { {k: short[k] for k in ks} }{' ...(%d tensors, all same pattern: %s)' % (len(short), len(set(map(str, short.values()))) == 1) if len(short) > 2 else ''} | leak after exit: {bool(after)}")
    return bad
H = slice(0, 3); C = 14
seqs15 = [
    ("all conv history", lambda ns: [ns["Lesion"]([(i, c, H) for i in GDN for c in "qkv"])]),
    ("all no memory", lambda ns: [ns["NoMemory"](GDN)]),
    ("all q", lambda ns: [ns["Lesion"]([(i, "q", H) for i in GDN])]),
    ("all k", lambda ns: [ns["Lesion"]([(i, "k", H) for i in GDN])]),
    ("all v", lambda ns: [ns["Lesion"]([(i, "v", H) for i in GDN])]),
    ("L14 q", lambda ns: [ns["Lesion"]([(C, "q", H)])]),
    ("carrier v history", lambda ns: [ns["Lesion"]([(C, "v", H)])]),
    ("carrier keep t1", lambda ns: [ns["Lesion"]([(C, "v", slice(0, 2))])]),
    ("carrier no memory", lambda ns: [ns["NoMemory"]([C])]),
    ("carrier history + no memory", lambda ns: [ns["Lesion"]([(C, "v", H)]), ns["NoMemory"]([C])]),
]
bad = run_cm("r15", "src/r15_qwen.py", ["Lesion", "NoMemory"], dict(convw=convw, SL=SL), seqs15)
seqs16 = seqs15[:5] + [
    ("all keep t1", lambda ns: [ns["Lesion"]([(i, c, slice(0, 2)) for i in GDN for c in "qkv"])]),
    ("carrier v", lambda ns: [ns["Lesion"]([(C, "v", H)])]),
    ("carrier v keep t1", lambda ns: [ns["Lesion"]([(C, "v", slice(0, 2))])]),
    ("carrier no memory", lambda ns: [ns["NoMemory"]([C])]),
    ("all v except carrier", lambda ns: [ns["Lesion"]([(i, "v", H) for i in GDN if i != C])]),
    ("single L14 k", lambda ns: [ns["Lesion"]([(C, "k", H)])]),
]
bad += run_cm("r16", "src/r16_cheng_probe.py", ["Lesion", "NoMemory"], dict(name="qwen-0.8B", conv_rows=lambda i, c: (m.model.layers[i].linear_attn.conv1d.weight, SL[c])), seqs16)
vr = dict(vrows=lambda i: (m.model.layers[i].linear_attn.conv1d.weight, slice(2 * kd, None)))
for s in ["src/r17_second_carrier.py", "src/r18_confirm_stages.py"]:
    bad += run_cm(os.path.basename(s)[:3], s, ["V"], vr, [("V([14])", lambda ns: [ns["V"]([14])]), ("V([14, 10])", lambda ns: [ns["V"]([14, 10])]), ("V([10, 14])", lambda ns: [ns["V"]([10, 14])])])
print("leaks:", bad, "| total param checksum unchanged:", total(m) == TOT)
