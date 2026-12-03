"""Round 28. Transplant of the DeltaNet recurrent state, on new text, with two additions to round 27b.
(1) A made-up convention ("tilde": every comma written as ' ~') next to the wikitext one ("spaced").
(2) Cross-document transplants: the state comes from a different novel's prefix written in the convention (and, as a control, from that
    novel's plain prefix).
Prompt A = K-token prefix in the convention + ending C. Prompt B = the same text in ordinary punctuation + C. In the run of B, chosen DeltaNet
layers read C from a state captured elsewhere (initial_state for the C positions). Outputs at prefix positions are untouched.
Measure = log P(convention token) - log P(ordinary token) for the token after C, as a share of the gap between unpatched A and unpatched B.
Usage: r28_transplant.py <name> <rehearse|explore|confirm>"""
import sys, os, re, json, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "src"); from r19_common import *
from r25_wikify import wikify
name, mode = sys.argv[1], sys.argv[2]
key, tfile = ("fiction_r28", "r28_texts.json") if mode == "confirm" else ("fiction_new", "r25_texts.json")
tok, m, info = load_any(name); K = 384
ST = {"mode": None, "cap": {}, "init": {}, "cur": -1}   # mode: None | "capture" | "patch"; init: layer -> [rows, H, dk, dv] state to read C from
def wrap(fn, layer=None):
    def inner(q, k, v, g=None, beta=None, **kw):
        i = ST["cur"] if layer is None else layer
        if ST["mode"] == "capture":
            kw2 = dict(kw); kw2["output_final_state"] = True; out, st = fn(q, k, v, g=g, beta=beta, **kw2); ST["cap"][i] = st.detach().clone().cpu() if name == "2.7b" else st.detach().clone()
            return out, (st if kw.get("output_final_state") else None)
        out, st = fn(q, k, v, g=g, beta=beta, **kw)
        if ST["mode"] == "patch":                       # every row reads C from a given state (its own prefix's state unless transplanted)
            kw2 = dict(kw); kw2["initial_state"] = ST["init"][i]; kw2["output_final_state"] = False
            out2, _ = fn(q[:, K:], k[:, K:], v[:, K:], g=g[:, K:], beta=beta[:, K:], **kw2); out = torch.cat([out[:, :K], out2], 1)
        return out, st
    return inner
if name.startswith("qwen"):
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    Q.torch_chunk_gated_delta_rule = wrap(Q.torch_chunk_gated_delta_rule)
    for i in info["gdn"]: m.model.layers[i].linear_attn.register_forward_pre_hook(lambda mod, a, i=i: ST.__setitem__("cur", i))
else:
    for i in info["gdn"]: la = m.model.layers[i].linear_attn; la.chunk_gated_delta_rule = wrap(la.chunk_gated_delta_rule, i)
GDN = info["gdn"]; groups = []; cur = []
for i, t in enumerate(info["types"]):
    if t == "full_attention":
        if cur: groups.append(cur); cur = []
    else: cur.append(i)
if cur: groups.append(cur)
last, first = groups[-1], groups[0]
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
bos = tok("a")["input_ids"][:-len(enc("a"))]
tid = {s: enc(s)[0] for s in [" ,", ",", " .", ".", " ~"]}
for s in tid: assert len(enc(s)) == 1, s
COMMA = ["However", "In the morning", "After a while", "At last", "On the other hand", "Meanwhile", "For a moment", "Of course"]
STOP = ["He said nothing", "It was late", "She did not answer", "Nobody came"]
tilde = lambda s: s.replace(",", " ~")
# convention -> (rewrite, [(ending text, convention token, ordinary token, kind)])
CONV = {"spaced": (wikify, [(" " + o, " ,", ",", "comma") for o in COMMA] + [(" " + o, " .", ".", "stop") for o in STOP]),
        "tilde": (tilde, [(" " + o, " ~", ",", "comma") for o in COMMA])}
P = json.load(open(os.path.join(HERE, "bulk", "data", tfile)))[key]; NP = len(P)
if mode == "rehearse": P = P[:6]; NP = 6; CONV = {c: (f, e[:1] + e[-1:]) for c, (f, e) in CONV.items()}
def cut(s):
    """Character position of a sentence end such that the plain prefix has at least K tokens."""
    cuts = [mm.end() for mm in re.finditer(r"[a-z]\.(?= [A-Z])", s) if mm.end() < 0.9 * len(s)]
    for c in reversed(cuts):
        b = enc(s[:c])
        if len(b) >= K - len(bos) and b[-1] == tid["."] and enc(wikify(s[:c]))[-1] == tid[" ."]: return c
    return None
CUT = [cut(s) for s in P]
def prefix(pi, form):
    f = {"plain": lambda s: s, "spaced": wikify, "tilde": tilde}[form]; return bos + enc(f(P[pi][:CUT[pi]]))[-(K - len(bos)):]
PAD = enc(" the")[0]; BS = int(os.environ.get("R28_BS", {"1.4b": 8, "qwen-2B": 4, "2.7b": 2}.get(name, 24)))
def capture(ids):
    ST["mode"], ST["cap"] = "capture", {}
    with torch.no_grad(): m.model(torch.tensor([ids], device="cuda"), use_cache=False)
    cap = ST["cap"]; ST["mode"], ST["cap"] = None, {}; return cap
def batch(rows):
    """rows = [(prefix ids, C ids, own state dict, spec dict or None)]. None = truly unpatched. Returns log-probs after C, one row each."""
    out = [None] * len(rows); L = K + max(len(r[1]) for r in rows)
    for patched in (False, True):
        idx = [n for n, r in enumerate(rows) if (r[3] is not None) == patched]
        for b in range(0, len(idx), BS):
            ix = idx[b:b + BS]; ids = torch.tensor([rows[n][0] + rows[n][1] + [PAD] * (L - K - len(rows[n][1])) for n in ix], device="cuda")
            if patched: ST["mode"] = "patch"; ST["init"] = {i: torch.cat([rows[n][3].get(i, rows[n][2][i]) for n in ix], 0).to("cuda") for i in GDN}
            with torch.no_grad():
                h = m.model(ids, use_cache=False).last_hidden_state
                hs = torch.stack([h[r, K + len(rows[n][1]) - 1] for r, n in enumerate(ix)]); lp = F.log_softmax(m.lm_head(hs).float(), -1)
            ST["mode"], ST["init"] = None, {}
            for r, n in enumerate(ix): out[n] = lp[r]
    return out
L1 = json.load(open(f"results/r27_locate_{name}.json")); top = L1["top_layer"]; base = [np.mean(x) for x in L1["cond"]["intact"]]
hd = {h: sum(base[j] - np.mean(L1["cond"][f"layer{top}_head{h}"][j]) for j in (0, 1)) for h in range(L1["n_heads"])}
topheads = sorted(hd, key=lambda h: -hd[h])[:max(1, L1["n_heads"] // 4)]
step = 1 if mode == "rehearse" else 4                   # partner passage: the same position in the next novel (4 passages per novel)
rows = []; ok = [i for i in range(NP) if CUT[i] is not None]
for pi in ok:
    pj = (pi + step) % NP
    while CUT[pj] is None: pj = (pj + step) % NP
    pb = prefix(pi, "plain"); SB = capture(pb); XB = capture(prefix(pj, "plain"))
    for cv, (f, ends) in CONV.items():
        pa = prefix(pi, cv); SA = capture(pa); XA = capture(prefix(pj, cv))
        c = {f"layer{i}": {i: SA[i]} for i in last}
        c["last_group"] = {i: SA[i] for i in last}; c["first_group"] = {i: SA[i] for i in first}
        c["all_gdn"] = {i: SA[i] for i in GDN}; c["all_but_last"] = {i: SA[i] for i in GDN if i not in last}
        mix = SB[top].clone(); mix[:, topheads] = SA[top][:, topheads]; c["top_layer_top_heads"] = {top: mix}
        mix = SA[top].clone(); mix[:, topheads] = SB[top][:, topheads]; c["top_layer_other_heads"] = {top: mix}
        c["identity"] = {}                              # B reading its own state through the patch path. Must reproduce unpatched B.
        c["cross last_group"] = {i: XA[i] for i in last}; c["cross all_gdn"] = {i: XA[i] for i in GDN}
        c["cross_plain last_group"] = {i: XB[i] for i in last}   # control: another document's plain state
        rev = {"last_group": {i: SB[i] for i in last}, "all_gdn": {i: SB[i] for i in GDN}}
        jobs, tags = [], []
        for e, (ctext, tc, to, kind) in enumerate(ends):
            C = enc(ctext); jobs += [(pa, C, SA, None), (pb, C, SB, None)]; tags += [(e, "A"), (e, "B")]
            for cn, spec in c.items(): jobs.append((pb, C, SB, spec)); tags.append((e, f"B<-A {cn}"))
            for cn, spec in rev.items(): jobs.append((pa, C, SA, spec)); tags.append((e, f"A<-B {cn}"))
        lps = dict(zip(tags, batch(jobs)))
        for e, (ctext, tc, to, kind) in enumerate(ends):
            mg = lambda lp: float(lp[tid[tc]] - lp[tid[to]]); lpA, lpB = lps[(e, "A")], lps[(e, "B")]
            r = {"conv": cv, "passage": pi, "partner": pj, "end": e, "kind": kind, "A": mg(lpA), "B": mg(lpB),
                 "p_conv_A": float(lpA[tid[tc]].exp()), "p_conv_B": float(lpB[tid[tc]].exp())}
            for cn in c:
                lp = lps[(e, f"B<-A {cn}")]; r[f"B<-A {cn}"] = mg(lp)
                if cn == "identity": r["identity_maxdiff"] = float((lpB - lp).abs().max())
                if cn in ("last_group", "all_gdn", "cross last_group"): r[f"p_conv {cn}"] = float(lp[tid[tc]].exp())
            for cn in rev: r[f"A<-B {cn}"] = mg(lps[(e, f"A<-B {cn}")])
            rows.append(r)
    print(name, "passage", pi, "done", flush=True)
summ = {"model": name, "mode": mode, "K": K, "n_passages": len(ok), "top_layer": top, "top_heads": topheads, "last_group": last, "first_group": first,
        "identity_maxdiff": float(max(r["identity_maxdiff"] for r in rows)), "conv": {}}
for cv in CONV:
    R = [r for r in rows if r["conv"] == cv]; A = np.array([r["A"] for r in R]); B = np.array([r["B"] for r in R]); pas = np.array([r["passage"] for r in R])
    s = {"n_items": len(R), "margin_A": float(A.mean()), "margin_B": float(B.mean()), "share": {}, "per_passage": {}}
    for pk in [k for k in R[0] if k.startswith("p_conv")]: s[pk] = float(np.mean([r[pk] for r in R]))
    for cn in [k for k in R[0] if k.startswith(("B<-A", "A<-B"))]:
        X = np.array([r[cn] for r in R]); mv = (X - B) if cn.startswith("B<-A") else (A - X)
        s["share"][cn] = float(mv.mean() / (A - B).mean())
        s["per_passage"][cn] = [float(mv[pas == p].mean() / (A - B)[pas == p].mean()) for p in ok]
    summ["conv"][cv] = s
    print(name, cv, json.dumps({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in s.items() if k not in ("share", "per_passage")}), flush=True)
    print(name, cv, "share of the A-B gap moved:", {k: round(v, 3) for k, v in s["share"].items()}, flush=True)
print(name, "identity max diff", f"{summ['identity_maxdiff']:.2e}", flush=True)
if mode != "rehearse": json.dump({"summary": summ, "rows": rows}, open(f"results/r28_transplant_{name}_{mode}.json", "w"))
print(name, "R28_MODEL_DONE", flush=True)
