import sys, json, glob, random, torch, numpy as np
sys.path.insert(0, "src"); from common import *
tok, m = load()
GDN = [0, 1, 2, 3, 5, 6, 7, 8]
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/transformers/models/*/modeling_*.py")); random.Random(11).shuffle(files)
code = []
for f in files:
    ids = tok(open(f).read()[2000:30000])["input_ids"][:1024]
    if len(ids) == 1024: code.append(ids)
    if len(code) == 24: break
CLOSE = {i for i in range(len(tok)) if False}
close_ids = set()
for s in [")", "]", "}", "))", "])", ")]", "})", ")}", "),", "),\n", ")\n", "]\n", "}\n", "):", ").", ")[", "]:", "],", "})\n"]:
    t = tok(s)["input_ids"]
    if len(t) == 1: close_ids.add(t[0])
rng = random.Random(5)
def bracket_string(n_tok=512):
    pairs = {"(": ")", "[": "]", "{": "}"}; stack, out = [], []
    while len(out) < n_tok:
        if stack and (len(stack) >= 8 or rng.random() < 0.45): out.append(pairs[stack.pop()])
        else: o = rng.choice("([{"); stack.append(o); out.append(o)
    return " ".join(out)
br = []
for _ in range(24):
    ids = tok(bracket_string())["input_ids"][:512]; br.append(ids)
bclose = {tok(" " + c)["input_ids"][0] for c in ")]}"} | {tok(c)["input_ids"][0] for c in ")]}"}
def hooks():
    return [m.model.layers[i].linear_attn.b_proj.register_forward_hook(lambda mod, a, o: o.clamp(max=0.0)) for i in GDN]
def run(seqs, closeset):
    per = []
    for s in seqs:
        ids = torch.tensor([s]).cuda()
        with torch.no_grad(): l0 = token_losses(m, ids)[0].cpu()
        hs = hooks()
        with torch.no_grad(): l1 = token_losses(m, ids)[0].cpu()
        for h in hs: h.remove()
        tgt = torch.tensor(s[1:]); mask = torch.tensor([t in closeset for t in tgt.tolist()])
        d = l1 - l0
        per.append(dict(base=l0.mean().item(), all=d.mean().item(), close=d[mask].mean().item() if mask.any() else float("nan"),
                        other=d[~mask].mean().item(), base_close=l0[mask].mean().item() if mask.any() else float("nan"), n_close=int(mask.sum())))
    return per
rng2 = np.random.default_rng(0)
def ci(x): x = np.array(x); b = [x[rng2.integers(0, len(x), len(x))].mean() for _ in range(2000)]; return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
res = {}
for name, seqs, cs in [("code", code, close_ids), ("brackets", br, bclose)]:
    per = run(seqs, cs)
    res[name] = {k: dict(mean=float(np.nanmean([p[k] for p in per])), ci=ci([p[k] for p in per])) for k in ["base", "all", "close", "other", "base_close"]}
    res[name]["n_close_tokens"] = sum(p["n_close"] for p in per)
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open("results/r9_negeig_code.json", "w"), indent=1)
