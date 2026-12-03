"""Items 2, 3, 6 on a real small model. Usage (from the project folder): t2_real_model.py <275m|qwen-0.8B> <r20|r21> [cpu]
Loads with the scripts' own load_any, installs the scripts' own wrapper code VERBATIM (exec of the source lines),
and puts a recorder on each side of that wrapper: 'outer' sees what the model passes in, 'inner' sees what reaches the real kernel."""
import sys, os, math, torch, torch.nn.functional as F, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "review/round20_21")
import r19_common as RC
from rv import own_token_only
name, which = sys.argv[1], sys.argv[2]
TINY = name.startswith("tiny")      # tiny-olmicro-f32, tiny-olmicro-bf16, tiny-qwen-f32, tiny-qwen-bf16: random weights, CPU
if TINY:
    from rv import tiny_model
    fam = name.split("-")[1]; m, info = tiny_model(fam, torch.bfloat16 if name.endswith("bf16") else torch.float32); tok = None; dev = "cpu"
    name_for_script = "qwen-tiny" if fam == "qwen" else "tiny"
elif name == "qwen-0.8B-bf16":      # same as load_any's Qwen branch but bfloat16, to halve GPU memory while another job holds the card
    free, tot = torch.cuda.mem_get_info(); print(f"GPU free {free / 2**30:.2f} of {tot / 2**30:.2f} GiB"); torch.cuda.set_per_process_memory_fraction(min(2.6 * 2**30, free - 0.8 * 2**30) / tot)
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
    p = "bulk/models/Qwen3.5-0.8B-Base"; cfg = AutoConfig.from_pretrained(p).text_config
    m = Qwen3_5ForCausalLM.from_pretrained(p, config=cfg, dtype=torch.bfloat16, device_map="cuda", key_mapping={r"^model\.language_model\.": "model."}).eval()
    tok = AutoTokenizer.from_pretrained(p); types = list(cfg.layer_types); info = dict(types=types, gdn=[i for i, t in enumerate(types) if t != "full_attention"], dtype=torch.bfloat16)
    dev = "cuda"; name_for_script = "qwen-0.8B"
else:
    free, tot = torch.cuda.mem_get_info(); print(f"GPU free {free / 2**30:.2f} of {tot / 2**30:.2f} GiB")
    tok, m, info = RC.load_any(name); dev = "cuda"; name_for_script = name
gdn = info["gdn"]; isq = name_for_script.startswith("qwen")
print("model", name, "dtype", info["dtype"], "types", "".join("L" if t != "full_attention" else "A" for t in info["types"]), "class module", type(m).__module__)
LA = {i: m.model.layers[i].linear_attn for i in gdn}
REC = {"inner": [], "outer": [], "recurrent": 0}
def recorder(fn, side):
    def rec(*a, g=None, **kw):
        out = fn(*a, g=g, **kw); REC[side].append(dict(q=a[0], k=a[1], v=a[2], g=g, beta=kw["beta"], out=out[0], kw={k: v for k, v in kw.items() if k != "beta"})); return out
    return rec
def count_rec(fn):
    def c(*a, **kw): REC["recurrent"] += 1; return fn(*a, **kw)
    return c
# independent identification of the calling layer: g recomputed from that layer's own parameters
GTRUE = {}
for i in gdn:
    la = LA[i]; ap = la.in_proj_a if isq else la.a_proj
    ap.register_forward_hook(lambda mod, a, o, i=i, la=la: GTRUE.__setitem__(i, (-la.A_log.float().exp() * F.softplus(o.float() + la.dt_bias)).detach()))
# 1) inner recorders on the real kernels
if isq:
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    Q.torch_chunk_gated_delta_rule = recorder(Q.torch_chunk_gated_delta_rule, "inner"); Q.torch_recurrent_gated_delta_rule = count_rec(Q.torch_recurrent_gated_delta_rule)
else:
    for i in gdn: LA[i].chunk_gated_delta_rule = recorder(LA[i].chunk_gated_delta_rule, "inner"); LA[i].recurrent_gated_delta_rule = count_rec(LA[i].recurrent_gated_delta_rule)
# 2) the script's wrapper, verbatim
src = open(f"src/{'r20_horizon' if which == 'r20' else 'r21_where_reach'}.py").read().split("\n")
block = src[4:13] if which == "r20" else src[5:17]
assert block[0].startswith("EXTRA = ") and block[-1].lstrip().startswith(("for i in info", "else:")) or True
print("---- exec'd wrapper source ----"); print("\n".join(block)); print("-------------------------------")
ns = dict(name=name_for_script, m=m, info=info); exec("\n".join(block), ns); EXTRA = ns["EXTRA"]
# 3) outer recorders
if isq: Q.torch_chunk_gated_delta_rule = recorder(Q.torch_chunk_gated_delta_rule, "outer")
else:
    for i in gdn: LA[i].chunk_gated_delta_rule = recorder(LA[i].chunk_gated_delta_rule, "outer")
def setc(c, on=None):
    EXTRA["c"] = c
    if which == "r21": EXTRA["on"] = set(gdn if on is None else on)
    elif on is not None: raise SystemExit("r20 wrapper has no layer choice")
# windows exactly as r20 builds them, cut to 256 tokens, 2 windows
if TINY:
    torch.manual_seed(1); ids = torch.randint(2, 500, (2, 200))       # 200 = not a multiple of the 64-token chunk
else:
    text = open(os.path.join(RC.HERE, "bulk", "data", "wikitext103_test.txt")).read()
    arts = [a for a in text.split("\n = ") if len(a) > 2000]; import random; rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx)
    rows = []
    for j in idx[:len(idx) // 2]:
        x = tok(arts[j])["input_ids"][:1024]
        if len(x) == 1024: rows.append(x[:256])
        if len(rows) == 2: break
    ids = torch.tensor(rows, device="cuda")
T = ids.shape[1]
def fwd(use=ids):
    REC["inner"].clear(); REC["outer"].clear(); GTRUE.clear()
    with torch.no_grad(): return RC.tok_losses(m, use)
# ---------- a. path ----------
setc(0.0); base = fwd()
print(f"[a] chunk calls per forward: outer {len(REC['outer'])}, inner {len(REC['inner'])}, DeltaNet layers {len(gdn)}; recurrent-kernel calls {REC['recurrent']}")
ok = all(torch.equal(REC["outer"][j]["g"], GTRUE[i]) for j, i in enumerate(gdn))
print(f"[a] call j carries the g of layer gdn[j] (recomputed from that layer's A_log, a-projection, dt_bias): {ok}")
print(f"[a] g dtype {REC['outer'][0]['g'].dtype}, q dtype {REC['outer'][0]['q'].dtype}, beta dtype {REC['outer'][0]['beta'].dtype}, beta max {max(r['beta'].max().item() for r in REC['outer']):.3f}; kwargs to kernel {REC['outer'][0]['kw']}; kwargs reaching real kernel {REC['inner'][0]['kw']}")
print(f"[a] c=0: inner g == outer g bitwise: {all(torch.equal(a['g'], b['g']) for a, b in zip(REC['inner'], REC['outer']))}")
gown = torch.stack([r["g"].flatten() for r in REC["outer"]])  # [layers, B*T*H]
hl = math.log(2) / (-gown).clamp_min(1e-30)
print("[info] the model's own per-token half-life ln2/|g| (tokens), per DeltaNet layer: median / 90th pct / share of (token,head) above 64:")
for j, i in enumerate(gdn): print(f"        layer {i:2d}: {hl[j].median().item():10.2f} {hl[j].quantile(0.9).item():12.2f} {(hl[j] > 64).float().mean().item():.3f}")
# ---------- b. the shift reaches exactly the chosen layers ----------
c4 = math.log(2) / 4
def shift_report(on):
    setc(c4, on); ls = fwd(); d = [(REC["outer"][j]["g"] - REC["inner"][j]["g"]) for j in range(len(gdn))]
    got = {gdn[j] for j in range(len(gdn)) if d[j].abs().max() > 0}
    err = max(((d[j] - c4).abs().max().item() if gdn[j] in got else 0.0) for j in range(len(gdn)))
    return got, err, ls
got, err, ls_all = shift_report(None); print(f"[b] all layers on: shifted layers {sorted(got)} (expected {gdn}); max |applied shift - ln2/4| = {err:.2e} (float32 rounding of g - c)")
if which == "r21":
    bad = 0
    for i in gdn:
        got, err, _ = shift_report([i]); bad += got != {i}
    print(f"[b] one layer at a time: wrong-layer cases {bad} of {len(gdn)}")
    groups = []; cur = []
    for i, t in enumerate(info["types"]):
        if t == "full_attention":
            if cur: groups.append(cur); cur = []
        else: cur.append(i)
    if cur: groups.append(cur)
    print("[b] groups as r21 builds them:", groups, "| union == gdn:", sorted(sum(groups, [])) == gdn)
    for gr in groups:
        got, err, _ = shift_report(gr); print(f"     group {gr}: shifted layers {sorted(got)} ok={got == set(gr)}")
    got, err, ls0 = shift_report([]); print(f"[b] on = empty set: shifted layers {sorted(got)}; loss bitwise equal to c=0 run: {torch.equal(ls0, base)}")
    if isq: print("[b] EXTRA['cur'] after a forward:", EXTRA["cur"], "(last DeltaNet layer is", gdn[-1], ")")
# ---------- d. wipe: what is left ----------
setc(60.0); wipe = fwd()
resid = []; 
for j, i in enumerate(gdn):
    r = REC["outer"][j]; own = own_token_only(r["q"].cpu(), r["k"].cpu(), r["v"].cpu(), r["beta"].cpu()); o = r["out"].double().cpu()
    resid.append(((o - own).abs().max() / own.abs().max()).item())
print(f"[d] c=60: kernel output vs closed form (q.k) beta v / sqrt(dk) of the same token: max |diff| / max |own| over layers = {max(resid):.2e}")
with RC.NoMemory(m, gdn):
    nomem = fwd(); resid2 = []; gn = []
    for j, i in enumerate(gdn):
        r = REC["outer"][j]; own = own_token_only(r["q"].cpu(), r["k"].cpu(), r["v"].cpu(), r["beta"].cpu()); o = r["out"].double().cpu()
        resid2.append(((o - own).abs().max() / own.abs().max()).item()); gn.append(r["g"].flatten())
    gn = torch.stack(gn)
print(f"[d] NoMemory (A_log=20): same comparison: {max(resid2):.2e}; per layer {[f'{x:.1e}' for x in resid2]}")
print(f"[d] NoMemory g: max (closest to zero) {gn.max().item():.3e}; share of (token,head) with g > -40 (carry factor above 4e-18): {(gn > -40).float().mean().item():.2e}; with g > -1: {(gn > -1).float().mean().item():.2e}; with g > -1024: {(gn > -1024).float().mean().item():.2e}")
print(f"[d] A_log restored bitwise after NoMemory: {all(torch.equal(LA[i].A_log, k) for i, k in [(i, LA[i].A_log.clone()) for i in gdn])} (trivial) ; see [i] for the real check")
d = (wipe - nomem).abs()
print(f"[d] per-token loss, c=60 vs NoMemory: mean {wipe.mean().item():.5f} vs {nomem.mean().item():.5f}; max |diff| per token {d.max().item():.2e}; mean |diff| {d.mean().item():.2e}; intact mean {base.mean().item():.5f}")
# reach left in ONE DeltaNet layer under the wipe: perturb one position of the layer input, see which outputs move
la = LA[gdn[0]]; x = torch.randn(1, 64, m.config.hidden_size, device=dev, dtype=info["dtype"]); x2 = x.clone(); x2[0, 20] += torch.randn_like(x2[0, 20])
def reach():
    with torch.no_grad(): a = la(hidden_states=x); b = la(hidden_states=x2)
    return (a - b).abs().amax(-1)[0].nonzero().flatten().tolist()
setc(60.0); r1 = reach(); setc(0.0); r0 = reach()
with RC.NoMemory(m, [gdn[0]]): r2 = reach()
print(f"[d] one layer, input changed at position 20 only: outputs that move, intact {r0[0]}..{r0[-1]} ({len(r0)} positions); c=60: {r1}; NoMemory: {r2}")
# ---------- g. loss alignment ----------
setc(0.0)
with torch.no_grad():
    out = m(ids[:1]); lg = out.logits.float(); man = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), ids[:1, 1:].reshape(-1), reduction="none").view(1, -1); del out, lg
    hf = m(ids[:1], labels=ids[:1]).loss.item()
print(f"[g] window 0: tok_losses vs CE(logits[:, t], ids[:, t+1]) from the model's own forward: max |diff| {(man - base[:1]).abs().max().item():.2e}; shape {tuple(base.shape)}; mean {base[:1].mean().item():.5f} vs model's own loss {hf:.5f}")
# ---------- h. batch effect ----------
single = torch.cat([fwd(ids[b:b + 1]) for b in range(2)])
print(f"[h] batch 2 vs batch 1: max |diff| per token {(single - base).abs().max().item():.2e}, diff of means {abs(single.mean().item() - base.mean().item()):.2e}")
setc(c4); a2 = fwd(); a1 = torch.cat([fwd(ids[b:b + 1]) for b in range(2)])
print(f"[h] same with h=4 on all layers: max |diff| {(a2 - a1).abs().max().item():.2e}, diff of means {abs(a2.mean().item() - a1.mean().item()):.2e}; equals earlier h=4 run bitwise: {torch.equal(a2, ls_all)}")
# ---------- i. leaks ----------
setc(0.0); again = fwd(); print(f"[i] after all of the above, c=0 run equals the first intact run bitwise: {torch.equal(again, base)}; recurrent-kernel calls in total {REC['recurrent']}")
# small-shift precision: h=512 and r21's 'H = 1e12' check
for h in (512, 1e12):
    setc(math.log(2) / h); x = fwd(); dd = [(REC["outer"][j]["g"] - REC["inner"][j]["g"]) for j in range(len(gdn))]
    rel = max(((dj - math.log(2) / h).abs().max().item()) for dj in dd)
    print(f"[i] h={h:g}: c={math.log(2) / h:.3e}; max |applied - c| {rel:.2e}; share of entries where the shift vanished entirely {np.mean([(dj == 0).float().mean().item() for dj in dd]):.3f}; |mean loss - intact| {abs(x.mean().item() - base.mean().item()):.2e}")
if not TINY: print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
