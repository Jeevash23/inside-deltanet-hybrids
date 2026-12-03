"""Review test 7 (275M on CPU). Runs the real src/r28_transplant.py in rehearse mode (it saves nothing in that mode; round 25 passages 0-5)
through the CPU shim, then recomputes every number in its rows by an independent route: plain forwards for A and B, and the model's own
cached continuation with recurrent states swapped for every transplant. Also recomputes the shares in its summary from the rows."""
import sys, copy, runpy, time
sys.path.insert(0, "review/round28_29"); import rv28
import torch, numpy as np, torch.nn.functional as F, r19_common
r19_common.load_any = rv28.cpu_load_any
sys.argv = ["src/r28_transplant.py", "275m", "rehearse"]; t0 = time.time()
G = runpy.run_path("src/r28_transplant.py", run_name="__main__"); print("script finished in", round(time.time() - t0), "s", flush=True)
m, rows, prefix, CONV, last, first, GDN, top, topheads, tid, enc, summ = [G[k] for k in ("m", "rows", "prefix", "CONV", "last", "first", "GDN", "top", "topheads", "tid", "enc", "summ")]
print("top layer", top, "top heads", topheads, "last", last, "first", first, "| passages and partners:", sorted({(r["passage"], r["partner"]) for r in rows}))
CACHE = {}
def pre(pi, form):
    if (pi, form) not in CACHE:
        with torch.no_grad(): c = m.model(torch.tensor([prefix(pi, form)]), use_cache=True).past_key_values
        CACHE[pi, form] = (c, {i: c.recurrent_states[i].clone() for i in GDN})
    return CACHE[pi, form]
def cont(pi, form, C, swap):
    c = copy.deepcopy(pre(pi, form)[0])
    for i, st in swap.items(): c.recurrent_states[i] = st.clone()
    with torch.no_grad(): h = m.model(torch.tensor([C]), past_key_values=c, use_cache=True).last_hidden_state[0, -1]; return F.log_softmax(m.lm_head(h).float(), -1)
worst = {}; nchk = 0
for r in rows:
    pi, pj, cv = r["passage"], r["partner"], r["conv"]; ctext, tc, to, kind = CONV[cv][1][r["end"]]; C = enc(ctext); mg = lambda lp: float(lp[tid[tc]] - lp[tid[to]])
    SA, SB, XA, XB = pre(pi, cv)[1], pre(pi, "plain")[1], pre(pj, cv)[1], pre(pj, "plain")[1]
    with torch.no_grad():
        dA = F.log_softmax(m.lm_head(m.model(torch.tensor([prefix(pi, cv) + C]), use_cache=False).last_hidden_state[0, -1]).float(), -1)
        dB = F.log_softmax(m.lm_head(m.model(torch.tensor([prefix(pi, "plain") + C]), use_cache=False).last_hidden_state[0, -1]).float(), -1)
    mine = {"A": mg(dA), "B": mg(dB), "p_conv_A": float(dA[tid[tc]].exp()), "p_conv_B": float(dB[tid[tc]].exp())}
    c = {f"layer{i}": {i: SA[i]} for i in last}; c["last_group"] = {i: SA[i] for i in last}; c["first_group"] = {i: SA[i] for i in first}; c["all_gdn"] = {i: SA[i] for i in GDN}
    c["all_but_last"] = {i: SA[i] for i in GDN if i not in last}
    mix = SB[top].clone(); mix[:, topheads] = SA[top][:, topheads]; c["top_layer_top_heads"] = {top: mix}
    mix = SA[top].clone(); mix[:, topheads] = SB[top][:, topheads]; c["top_layer_other_heads"] = {top: mix}
    c["identity"] = {}; c["cross last_group"] = {i: XA[i] for i in last}; c["cross all_gdn"] = {i: XA[i] for i in GDN}; c["cross_plain last_group"] = {i: XB[i] for i in last}
    for cn, sp in c.items():
        lp = cont(pi, "plain", C, sp); mine[f"B<-A {cn}"] = mg(lp)
        if cn in ("last_group", "all_gdn", "cross last_group"): mine[f"p_conv {cn}"] = float(lp[tid[tc]].exp())
    mine["A<-B last_group"] = mg(cont(pi, cv, C, {i: SB[i] for i in last})); mine["A<-B all_gdn"] = mg(cont(pi, cv, C, {i: SB[i] for i in GDN}))
    missing = [k for k in r if k not in mine and k not in ("conv", "passage", "partner", "end", "kind", "identity_maxdiff")]; assert not missing, missing
    for k, v in mine.items(): worst[k] = max(worst.get(k, 0.0), abs(v - r[k])); nchk += 1
print("rows", len(rows), "numbers checked", nchk, "| identity_maxdiff reported by the script", summ["identity_maxdiff"])
print("largest |script - independent| per quantity (margins in nats, p as probability):"); [print(f"   {v:.1e}  {k}") for k, v in worst.items()]
bad = 0
for cv in CONV:
    R = [r for r in rows if r["conv"] == cv]; A = np.array([r["A"] for r in R]); B = np.array([r["B"] for r in R])
    for cn, v in summ["conv"][cv]["share"].items():
        X = np.array([r[cn] for r in R]); mv = (X - B) if cn.startswith("B<-A") else (A - X); mine = float(mv.sum() / (A - B).sum()); bad += abs(mine - v) > 1e-9
    print(cv, "shares in the script's summary:", {k: round(v, 3) for k, v in summ["conv"][cv]["share"].items()})
print("summary shares that differ from my recomputation from the rows:", bad)
