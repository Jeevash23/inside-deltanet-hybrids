"""Shared machinery for state transplants (rounds 29 on). Same wrapper as r28_transplant.py, as an importable module.
setup(name) loads the model and returns a namespace with capture(ids), batch(rows) and helpers. K is the prefix length in tokens."""
import sys, os, re, json, types, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "src"); from r19_common import *
from r25_wikify import wikify
K = 384
tilde = lambda s: s.replace(",", " ~")
FORMS = {"plain": lambda s: s, "spaced": wikify, "tilde": tilde}
COMMA = ["However", "In the morning", "After a while", "At last", "On the other hand", "Meanwhile", "For a moment", "Of course"]
STOP = ["He said nothing", "It was late", "She did not answer", "Nobody came"]
def setup(name):
    tok, m, info = load_any(name); ST = {"mode": None, "cap": {}, "init": {}, "cur": -1, "g": None}
    def wrap(fn, layer=None):
        def inner(q, k, v, g=None, beta=None, **kw):
            i = ST["cur"] if layer is None else layer
            if ST["g"] is not None:                         # mean log decay per head, over all positions and from position 64 on
                ST["g"][i] = g.detach().float().mean((0, 1)).cpu(); ST["g"][i, "from64"] = g.detach().float()[:, 64:].mean((0, 1)).cpu()
            if ST["mode"] == "capture":
                kw2 = dict(kw); kw2["output_final_state"] = True; out, st = fn(q, k, v, g=g, beta=beta, **kw2); ST["cap"][i] = st.detach().clone().cpu() if name == "2.7b" else st.detach().clone()
                return out, (st if kw.get("output_final_state") else None)
            out, st = fn(q, k, v, g=g, beta=beta, **kw)
            if ST["mode"] == "patch" and i in ST["init"]:   # layers without a given state run as normal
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
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    bos = tok("a")["input_ids"][:-len(enc("a"))]; tid = {s: enc(s)[0] for s in [" ,", ",", " .", ".", " ~"]}
    for s in tid: assert len(enc(s)) == 1, s
    PAD = enc(" the")[0]; BS = int(os.environ.get("R28_BS", {"1.4b": 8, "qwen-2B": 4, "2.7b": 2}.get(name, 24)))
    def cut(s):
        for c in reversed([mm.end() for mm in re.finditer(r"[a-z]\.(?= [A-Z])", s) if mm.end() < 0.9 * len(s)]):
            b = enc(s[:c])
            if len(b) >= K - len(bos) and b[-1] == tid["."] and enc(wikify(s[:c]))[-1] == tid[" ."]: return c
        return None
    def prefix(s, c, form): return bos + enc(FORMS[form](s[:c]))[-(K - len(bos)):]
    def capture(ids, want_g=False):
        ST["mode"], ST["cap"] = "capture", {}
        if want_g: ST["g"] = {}
        with torch.no_grad(): m.model(torch.tensor([ids], device="cuda"), use_cache=False)
        cap, g = ST["cap"], ST["g"]; ST["mode"], ST["cap"], ST["g"] = None, {}, None
        return (cap, g) if want_g else cap
    def batch(rows):
        """rows = [(prefix ids, C ids, own state dict, spec dict or None)]. None = truly unpatched. Returns log-probs after C, one per row."""
        out = [None] * len(rows); L = K + max(len(r[1]) for r in rows)
        for patched in (False, True):
            idx = [n for n, r in enumerate(rows) if (r[3] is not None) == patched]
            for b in range(0, len(idx), BS):
                ix = idx[b:b + BS]; ids = torch.tensor([rows[n][0] + rows[n][1] + [PAD] * (L - K - len(rows[n][1])) for n in ix], device="cuda")
                if patched: ST["mode"] = "patch"; ST["init"] = {i: torch.cat([rows[n][3].get(i, rows[n][2][i]) for n in ix], 0).to("cuda") for i in rows[ix[0]][2]}
                with torch.no_grad():
                    h = m.model(ids, use_cache=False).last_hidden_state
                    hs = torch.stack([h[r, K + len(rows[n][1]) - 1] for r, n in enumerate(ix)]); lp = F.log_softmax(m.lm_head(hs).float(), -1)
                ST["mode"], ST["init"] = None, {}
                for r, n in enumerate(ix): out[n] = lp[r]
        return out
    return types.SimpleNamespace(tok=tok, m=m, info=info, GDN=GDN, groups=groups, last=groups[-1], first=groups[0], enc=enc, tid=tid, cut=cut,
                                 prefix=prefix, capture=capture, batch=batch, name=name)
def texts(key, tfile): return json.load(open(os.path.join(HERE, "bulk", "data", tfile)))[key]
