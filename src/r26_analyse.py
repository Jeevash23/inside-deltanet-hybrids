"""Round 26 analysis. Cost of shortening the last and the first group on the tokens that express each convention (from position 64 on)."""
import os, json, numpy as np
from transformers import AutoTokenizer
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = [m for m in ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"] if os.path.exists(f"results/r26_conventions_{m}.npz")]
TOK = {"olmicro": AutoTokenizer.from_pretrained("bulk/models/olmicro-275m-base/main", trust_remote_code=True), "qwen": AutoTokenizer.from_pretrained("bulk/models/Qwen3.5-0.8B-Base")}
CLASS = {"fic_curly": ("quote", lambda s: any(c in s for c in "“”’‘")), "fic_straight": ("quote", lambda s: '"' in s or "'" in s),
         "fic_wrapped": ("line break", lambda s: "\n" in s and "\n\n" not in s),
         "code_4sp": ("indent", lambda s: s.strip(" \t\n") == "" and (" " in s or "\t" in s)), "code_tab": ("indent", lambda s: s.strip(" \t\n") == "" and (" " in s or "\t" in s)),
         "code_2sp": ("indent", lambda s: s.strip(" \t\n") == "" and (" " in s or "\t" in s))}
res = {}
for mname in MODELS:
    tok = TOK["qwen" if mname.startswith("qwen") else "olmicro"]; Z = np.load(f"results/r26_conventions_{mname}.npz"); res[mname] = {}; cache = {}
    def dec(t):
        if t not in cache: cache[t] = tok.decode([t])
        return cache[t]
    for s, (cname, fn) in CLASS.items():
        ids = Z[f"{s}__ids"]; tgt = ids[:, 1:]; pos = np.tile(np.arange(1, ids.shape[1]), (ids.shape[0], 1)); ok = pos >= 64
        cls = np.vectorize(lambda t: bool(fn(dec(int(t)))))(tgt) & ok; a = Z[f"{s}__intact"].astype(np.float64); L = Z[f"{s}__last_h4"] - a; F_ = Z[f"{s}__first_h4"] - a
        r = dict(cls=cname, n=int(cls.sum()), share=float(cls.sum() / ok.sum()), intact_cls=float(a[cls].mean()), last_cls=float(L[cls].mean()), first_cls=float(F_[cls].mean()),
                 last_other=float(L[ok & ~cls].mean()), first_other=float(F_[ok & ~cls].mean()), last_all=float(L.mean()), first_all=float(F_.mean()))
        res[mname][s] = r
    print(mname)
    for s, r in res[mname].items(): print(f"   {s:13s} {r['cls']:10s} n={r['n']:5d} ({r['share']:.2f}) intact {r['intact_cls']:.2f} | last group +{r['last_cls']:.2f} first +{r['first_cls']:.2f} | other tokens last +{r['last_other']:.2f} first +{r['first_other']:.2f}")
json.dump(res, open("results/r26_summary.json", "w"), indent=1)
