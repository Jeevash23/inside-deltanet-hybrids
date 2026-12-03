"""Round 27b (exploration). Transplant of the DeltaNet recurrent state.
Two prompts share an ending C (a sentence opening that stops just before its comma or full stop). Prompt A has a K-token prefix in the spaced
convention, prompt B the same text in ordinary punctuation. In the run of B, chosen DeltaNet layers read C from the state that A's prefix left
behind (initial_state for the C positions). Outputs at the prefix positions are untouched, so attention still sees B's ordinary prefix.
Measure = log P(' ,') - log P(',') (or the full-stop pair) for the token after C, as a share of the gap between unpatched A and unpatched B.
Usage: r27b_transplant.py <name> [rehearse] [texts_key texts_file out_tag]"""
import sys, os, re, json, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "src"); from r19_common import *
from r25_wikify import wikify
name = sys.argv[1]; rehearse = len(sys.argv) > 2 and sys.argv[2] == "rehearse"
key, tfile, tag = (sys.argv[3], sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ("fiction_new", "r25_texts.json", "explore")
tok, m, info = load_any(name); K = 384
ST = {"mode": None, "cap": {}, "spec": {}, "cur": -1}   # mode: None | "capture" | "patch"; spec: layer -> state to read C from
def wrap(fn, layer=None):
    def inner(q, k, v, g=None, beta=None, **kw):
        i = ST["cur"] if layer is None else layer
        if ST["mode"] == "capture":
            kw2 = dict(kw); kw2["output_final_state"] = True; out, st = fn(q, k, v, g=g, beta=beta, **kw2); ST["cap"][i] = st.detach().clone()
            return out, (st if kw.get("output_final_state") else None)
        out, st = fn(q, k, v, g=g, beta=beta, **kw)
        if ST["mode"] == "patch" and i in ST["spec"]:
            kw2 = dict(kw); kw2["initial_state"] = ST["spec"][i]; kw2["output_final_state"] = False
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
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
bos = tok("a")["input_ids"][:-len(enc("a"))]            # whatever the tokenizer puts in front (often nothing)
cand = [enc(s)[0] for s in [" ,", ",", " .", "."]]
COMMA = ["However", "In the morning", "After a while", "At last", "On the other hand", "Meanwhile", "For a moment", "Of course"]
STOP = ["He said nothing", "It was late", "She did not answer", "Nobody came"]
ENDS = [(" " + o, 0, 1) for o in COMMA] + [(" " + o, 2, 3) for o in STOP]
P = json.load(open(os.path.join(HERE, "bulk", "data", tfile)))[key]
if rehearse: P, ENDS = P[:2], [ENDS[0], ENDS[8]]
def prefixes(s):
    """Plain and spaced versions of the same text, both ending at the same sentence end, both exactly K tokens (cut from the left)."""
    cuts = [mm.end() - 1 for mm in re.finditer(r"[a-z]\.(?= [A-Z])", s) if mm.end() < 0.9 * len(s)]
    for c in reversed(cuts):
        plain = s[:c + 1]; a, b = enc(wikify(plain)), enc(plain)
        if len(b) >= K - len(bos) and a[-1] == cand[2] and b[-1] == cand[3]: return bos + a[-(K - len(bos)):], bos + b[-(K - len(bos)):]
    return None
def fwd(ids, mode=None, spec=None):
    ST["mode"], ST["spec"], ST["cap"] = mode, spec or {}, {}
    with torch.no_grad():
        h = m.model(torch.tensor([ids], device="cuda"), use_cache=False).last_hidden_state[0, -1]; lp = F.log_softmax(m.lm_head(h).float(), -1)
    cap = ST["cap"]; ST["mode"], ST["spec"], ST["cap"] = None, {}, {}
    return lp, cap
L1 = json.load(open(f"results/r27_locate_{name}.json")); top = L1["top_layer"]; base = [np.mean(x) for x in L1["cond"]["intact"]]
hd = {h: sum(base[j] - np.mean(L1["cond"][f"layer{top}_head{h}"][j]) for j in (0, 1)) for h in range(L1["n_heads"])}
topheads = sorted(hd, key=lambda h: -hd[h])[:max(1, L1["n_heads"] // 4)]
last, first = groups[-1], groups[0]
def conds(SA, SB):
    c = {f"layer{i}": {i: SA[i]} for i in last}
    c["last_group"] = {i: SA[i] for i in last}; c["first_group"] = {i: SA[i] for i in first}
    c["all_gdn"] = {i: SA[i] for i in GDN}; c["all_but_last"] = {i: SA[i] for i in GDN if i not in last}
    mix = SB[top].clone(); mix[:, topheads] = SA[top][:, topheads]; c["top_layer_top_heads"] = {top: mix}
    mix = SA[top].clone(); mix[:, topheads] = SB[top][:, topheads]; c["top_layer_other_heads"] = {top: mix}
    c["identity"] = {i: SB[i] for i in GDN}             # B reading its own state. Must reproduce unpatched B.
    return c
rows = []; skipped = 0
for pi, s in enumerate(P):
    pr = prefixes(s)
    if pr is None: skipped += 1; continue
    pa, pb = pr; _, SA = fwd(pa, "capture"); _, SB = fwd(pb, "capture"); cA, cB = conds(SA, SB), conds(SB, SA)
    for e, (ctext, j, k) in enumerate(ENDS):
        C = enc(ctext); mg = lambda lp: float(lp[cand[j]] - lp[cand[k]])
        lpA, lpB = fwd(pa + C)[0], fwd(pb + C)[0]; r = {"passage": pi, "end": e, "kind": "comma" if j == 0 else "stop", "A": mg(lpA), "B": mg(lpB)}
        r["p_spaced_A"], r["p_spaced_B"] = float(lpA[cand[j]].exp()), float(lpB[cand[j]].exp())
        for cn, spec in cA.items():
            lp = fwd(pb + C, "patch", spec)[0]; r[f"B<-A {cn}"] = mg(lp)
            if cn == "identity": r["identity_maxdiff"] = float((lpB - lp).abs().max())
            if cn in ("last_group", "all_gdn"): r[f"p_spaced_{cn}"] = float(lp[cand[j]].exp())
        for cn in ("last_group", "all_gdn", "first_group"): r[f"A<-B {cn}"] = mg(fwd(pa + C, "patch", cB[cn])[0])
        rows.append(r)
    print(name, "passage", pi, "done", flush=True)
A = np.array([r["A"] for r in rows]); B = np.array([r["B"] for r in rows]); gap = A - B
summ = {"model": name, "K": K, "n_items": len(rows), "skipped_passages": skipped, "top_layer": top, "top_heads": topheads, "last_group": last, "first_group": first,
        "margin_A": float(A.mean()), "margin_B": float(B.mean()), "identity_maxdiff": float(max(r["identity_maxdiff"] for r in rows)), "share": {}}
for cn in [c for c in rows[0] if c.startswith("B<-A")]: summ["share"][cn] = float((np.array([r[cn] for r in rows]) - B).mean() / gap.mean())
for cn in [c for c in rows[0] if c.startswith("A<-B")]: summ["share"][cn] = float((A - np.array([r[cn] for r in rows])).mean() / gap.mean())
for kd in ("comma", "stop"):
    ix = np.array([r["kind"] == kd for r in rows])
    summ[f"share_{kd}"] = {cn: float((np.array([r[cn] for r in rows])[ix] - B[ix]).mean() / gap[ix].mean()) for cn in rows[0] if cn.startswith("B<-A")}
for pk in ("p_spaced_A", "p_spaced_B", "p_spaced_last_group", "p_spaced_all_gdn"): summ[pk] = float(np.mean([r[pk] for r in rows]))
# per-passage shares, for intervals later
summ["per_passage"] = {cn: [float((np.mean([r[cn] for r in rows if r["passage"] == p]) - np.mean([r["B"] for r in rows if r["passage"] == p])) /
                               (np.mean([r["A"] for r in rows if r["passage"] == p]) - np.mean([r["B"] for r in rows if r["passage"] == p])))
                         for p in sorted({r["passage"] for r in rows})] for cn in rows[0] if cn.startswith("B<-A")}
print(name, json.dumps({k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in summ.items() if k not in ("share", "share_comma", "share_stop", "per_passage")}), flush=True)
print(name, "share of the A-B gap moved:", {k: round(v, 3) for k, v in summ["share"].items()}, flush=True)
if not rehearse: json.dump({"summary": summ, "rows": rows}, open(f"results/r27b_transplant_{name}_{tag}.json", "w"))
print(name, "R27B_MODEL_DONE", flush=True)
