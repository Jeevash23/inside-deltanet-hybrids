"""Review test 3 (275M on CPU, float32, round 25 passages only). The real batch()/capture()/wrapper of r29_common (same text as r28) against
independent routes.
 A. Unpatched batch() with right padding and mixed batch-mates vs a plain single-row forward with no padding.
 B. Identity through the patch path, and whether the identity check has power: own state replaced by the state after K-1 tokens,
    by zeros, by another passage's state, and states handed to the wrong rows.
 C. Transplant computed by an independent route: the model's own cache. Run B's prefix with use_cache, overwrite recurrent_states of the
    chosen layers with A's, feed C through the cached path (conv history and attention keys stay B's). Compare with batch().
"""
import sys, copy, time, json
sys.path.insert(0, "review/round28_29"); import rv28
import torch, torch.nn.functional as F
from r29_common import K, FORMS, texts
X = rv28.setup("275m"); m = X.m; P = texts("fiction_new", "r25_texts.json"); GDN = X.GDN; last, first = X.last, X.first
print("groups", X.groups, "last", last, "first", first)
PI = [0, 4]; CUT = {pi: X.cut(P[pi]) for pi in PI}; pre = {(pi, f): X.prefix(P[pi], CUT[pi], f) for pi in PI for f in FORMS}
t0 = time.time(); S = {key: X.capture(ids) for key, ids in pre.items()}; print("6 captures", round(time.time() - t0, 1), "s; state keys", sorted(S[0, "plain"]), "shape", tuple(S[0, "plain"][last[0]].shape))
ENDS = [" However", " On the other hand", " He said nothing"]; C = [X.enc(e) for e in ENDS]
def direct(ids):
    with torch.no_grad(): h = m.model(torch.tensor([ids]), use_cache=False).last_hidden_state[0, -1]; return F.log_softmax(m.lm_head(h).float(), -1)
md = lambda a, b: float((a - b).abs().max())
# A. padding and batch-mates
rows = [(pre[pi, f], c, S[pi, f], None) for pi in PI for f in ("plain", "spaced") for c in C]
t0 = time.time(); out = X.batch(rows); print("unpatched batch of", len(rows), "rows", round(time.time() - t0, 1), "s")
dA = [md(out[n], direct(r[0] + r[1])) for n, r in enumerate(rows)]; print("A. batch() unpatched vs single-row unpadded forward, max |dlogp| per row:", [f"{x:.1e}" for x in dA])
UNP = {(pi, f, e): out[n] for n, (pi, f, e) in enumerate([(pi, f, e) for pi in PI for f in ("plain", "spaced") for e in range(len(C))])}
# B. identity and its power
pb, SB, SA = pre[0, "plain"], S[0, "plain"], S[0, "spaced"]
Skm1 = X.capture(pb[:-1]); zero = {i: torch.zeros_like(SB[i]) for i in GDN}
jobs = [(pb, c, SB, {}) for c in C] + [(pb, c, Skm1, {}) for c in C] + [(pb, c, zero, {}) for c in C] + [(pb, c, S[4, "plain"], {}) for c in C]
o = X.batch(jobs); n = len(C); ref = [UNP[0, "plain", e] for e in range(n)]
print("B. identity (own state through the patch path) max |dlogp|:", [f"{md(o[e], ref[e]):.1e}" for e in range(n)])
print("B. power: state after K-1 tokens:", [f"{md(o[n + e], ref[e]):.2e}" for e in range(n)], "| zero state:", [f"{md(o[2 * n + e], ref[e]):.2e}" for e in range(n)],
      "| other passage's plain state:", [f"{md(o[3 * n + e], ref[e]):.2e}" for e in range(n)])
# rows in one batch with different prefixes and states: identity must hold row by row, and fail when the own-state dicts are swapped between rows
mixed = [(pre[0, "plain"], C[0], S[0, "plain"], {}), (pre[4, "plain"], C[1], S[4, "plain"], {}), (pre[0, "spaced"], C[2], S[0, "spaced"], {}), (pre[4, "spaced"], C[0], S[4, "spaced"], {})]
refm = [UNP[0, "plain", 0], UNP[4, "plain", 1], UNP[0, "spaced", 2], UNP[4, "spaced", 0]]; o = X.batch(mixed)
print("B. identity, four different prefixes in one patched batch:", [f"{md(a, b):.1e}" for a, b in zip(o, refm)])
sw = [(r[0], r[1], mixed[(n + 1) % 4][2], {}) for n, r in enumerate(mixed)]; o = X.batch(sw)
print("B. power: same batch, states shifted by one row:", [f"{md(a, b):.2e}" for a, b in zip(o, refm)])
# C. independent route through the model's own cache
def cached(prefix_ids, c_ids, swap):
    with torch.no_grad():
        r = m.model(torch.tensor([prefix_ids]), use_cache=True); cache = r.past_key_values
        for i, st in swap.items(): cache.recurrent_states[i] = st.clone()
        h = m.model(torch.tensor([c_ids]), past_key_values=cache, use_cache=True).last_hidden_state[0, -1]
        return F.log_softmax(m.lm_head(h).float(), -1)
with torch.no_grad(): r = m.model(torch.tensor([pb]), use_cache=True)
print("C. cache recurrent state after B's prefix vs capture():", max(md(r.past_key_values.recurrent_states[i], SB[i]) / float(SB[i].abs().max()) for i in GDN), "(relative)")
tid = X.tid; mg = lambda lp: float(lp[tid[" ,"]] - lp[tid[","]])
specs = {"identity": {}, "last_group": {i: SA[i] for i in last}, "first_group": {i: SA[i] for i in first}, "all_gdn": {i: SA[i] for i in GDN}, "one layer": {last[-1]: SA[last[-1]]},
         "cross last_group": {i: S[4, "spaced"][i] for i in last}, "cross_plain last_group": {i: S[4, "plain"][i] for i in last}}
jobs = [(pb, c, SB, sp) for sp in specs.values() for c in C]; o = X.batch(jobs)
for sn, (name, sp) in enumerate(specs.items()):
    d = []; mm = []
    for e, c in enumerate(C): ind = cached(pb, c, sp); d.append(md(o[sn * n + e], ind)); mm.append((round(mg(o[sn * n + e]), 3), round(mg(ind), 3)))
    print(f"C. {name:24s} batch() vs cache route, max |dlogp| {[f'{x:.1e}' for x in d]}  comma margin (batch, cache) {mm}  [plain B {[round(mg(x), 2) for x in ref]}, true A {[round(mg(UNP[0, 'spaced', e]), 2) for e in range(n)]}]")
