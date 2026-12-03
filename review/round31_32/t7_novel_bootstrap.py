"""CPU only. How wide are the intervals if novels (4 passages each) are resampled instead of passages? Explore files only."""
import json, numpy as np
def boot(rows, cn, unit):
    A = np.array([r["A"] for r in rows]); B = np.array([r["B"] for r in rows]); x = np.array([r[cn] for r in rows]); u = np.array([unit(r["passage"]) for r in rows])
    mv = (x - B) if cn.startswith("B") else (A - x); us = sorted(set(u.tolist())); rng = np.random.default_rng(0); d = rng.integers(0, len(us), (2000, len(us)))
    num = np.array([mv[u == k].sum() for k in us]); den = np.array([(A - B)[u == k].sum() for k in us]); bs = num[d].sum(1) / den[d].sum(1)
    return round(float(mv.sum() / (A - B).sum()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), len(us)
rows = json.load(open("results/r31_groups_2.7b_explore.json"))["rows"]
for cn in ("B<-A last1", "B<-A last2", "B<-cross last2", "A<-B last2"):
    print("r31 2.7b", cn, "by passage", boot(rows, cn, lambda p: p), "by novel", boot(rows, cn, lambda p: p // 4))
for m in ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]:
    rows = json.load(open(f"results/r32_quotes_{m}_explore.json"))["rows"]
    print("r32", m, "B<-A last_group by passage", boot(rows, "B<-A last_group", lambda p: p), "by novel", boot(rows, "B<-A last_group", lambda p: p // 4))
