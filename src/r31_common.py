"""Helpers shared by the two closing rounds (31 and 32): shares of the A-B gap with bootstrap intervals over passages, and free writing."""
import numpy as np
def shares(rows, conds, seed=0):
    """Share of the gap between unpatched A and unpatched B that each condition moves. 'B<-...' rows are measured from B, 'A<-...' from A.
    Interval = 2.5 to 97.5 percentiles of 2000 resamples of passages."""
    col = lambda k: np.array([r[k] for r in rows]); pas = col("passage"); A, B = col("A"), col("B"); gap = A - B
    ps = sorted(set(pas.tolist())); rng = np.random.default_rng(seed); draws = rng.integers(0, len(ps), (2000, len(ps))); out = {}
    pg = np.array([gap[pas == p].mean() for p in ps])
    for cn in conds:
        mv = (col(cn) - B) if cn.startswith("B") else (A - col(cn)); pm = np.array([mv[pas == p].mean() for p in ps])
        bs = pm[draws].mean(1) / pg[draws].mean(1)
        out[cn] = {"share": float(mv.mean() / gap.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "per_passage": (pm / pg).tolist()}
    return out
def generate(X, pending, seed_ids, N, each=None):
    """Greedy writing of N tokens for every row in pending (dicts with pre, own, spec). each(row, logprobs) is called at every step."""
    for r in pending: r["gen"] = []
    for s in range(N):
        lps = X.batch([(r["pre"], seed_ids + r["gen"], r["own"], r["spec"]) for r in pending])
        for r, lp in zip(pending, lps):
            if each: each(r, lp)
            r["gen"].append(int(lp.argmax()))
    for r in pending:
        for k in ("pre", "own", "spec"): r.pop(k, None)
        r["text"] = X.tok.decode(r["gen"]); r["pieces"] = [X.tok.decode([x]) for x in r["gen"]]
    return pending
