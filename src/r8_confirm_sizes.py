import sys, json, torch, numpy as np
sys.path.insert(0, "src"); from common import *
from transformers import AutoModelForCausalLM
size = sys.argv[1]; CARRIER = {"450m": 8, "810m": 8, "1.4b": 13, "275m": 3}.get(size) or carrier_of(size)
dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{size}-base/main", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
types = m.config.layer_types; ATT = [i for i, t in enumerate(types) if t == "full_attention"]; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
TGT = min(a for a in ATT if a > CARRIER)
rng = np.random.default_rng(0)
def boot(x): x = np.asarray(x); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
res = {"size": size, "carrier": CARRIER, "target": TGT}
def conv(i, c): return getattr(m.model.layers[i].linear_attn, f"{c}_conv1d").weight
LENS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [256, 1024]
for L in LENS:
    N = 16; seq = random_tokens(N, L, seed=70000 + L).cuda(); ids = torch.cat([seq, seq], 1)
    BS = (4 if L == 256 else 2) if dtype == torch.float32 else (2 if L == 256 else 1)
    def drops(pre=None):
        out = []
        with torch.no_grad():
            for j, b in enumerate(range(0, N, BS)):
                if pre: pre(j)
                out.append(token_losses(m, ids[b:b+BS], chunk=256))
        ls = torch.cat(out); return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).float().cpu().numpy()
    base = drops(); res[f"{L}|intact"] = float(base.mean())
    def frac(k, d): res[f"{L}|{k}"] = dict(frac=float(d.mean() / base.mean()), ci=boot(d / base.mean())); print(size, L, k, round(float(d.mean() / base.mean()), 3), flush=True)
    w = conv(CARRIER, "v"); keep = w.detach().clone()
    with torch.no_grad(): w[:, :, :3] = 0
    frac("carrier_vnow", drops())
    with torch.no_grad(): w.copy_(keep); w[:, :, :2] = 0
    frac("carrier_keep_t1", drops())
    with torch.no_grad(): w.copy_(keep)
    la = m.model.layers[CARRIER].linear_attn; A = la.A_log.detach().clone()
    with torch.no_grad(): la.A_log.fill_(20.0)
    frac("carrier_no_memory", drops())
    with torch.no_grad(): la.A_log.copy_(A)
    # path patching
    with torch.no_grad(): w[:, :, :3] = 0
    cap = {}; hc = m.model.layers[TGT].input_layernorm.register_forward_hook(lambda mod, i, o: cap.__setitem__("x", o.detach()))
    corr = []
    with torch.no_grad():
        for b in range(0, N, BS): m.model(ids[b:b+BS]); corr.append(cap["x"])
    hc.remove()
    with torch.no_grad(): w.copy_(keep)
    att = m.model.layers[TGT].self_attn
    for proj in ["q_proj", "k_proj"]:
        st = {"j": 0}; h = getattr(att, proj).register_forward_pre_hook(lambda mod, a: (corr[st["j"]],))
        frac(f"patch_{proj}_only", drops(pre=lambda j: st.__setitem__("j", j))); h.remove()
    del corr; torch.cuda.empty_cache()
    if L == 256:
        worst_v, worst_qk = 9.0, 9.0
        for i in GDN:
            for c in "qkv":
                if i == CARRIER and c == "v": continue
                ww = conv(i, c); kk = ww.detach().clone()
                with torch.no_grad(): ww[:, :, :3] = 0
                f = float(drops().mean() / base.mean())
                with torch.no_grad(): ww.copy_(kk)
                if c == "v": worst_v = min(worst_v, f)
                else: worst_qk = min(worst_qk, f)
        res["256|min_other_v"] = worst_v; res["256|min_qk"] = worst_qk; print(size, "min other v", round(worst_v, 3), "min qk", round(worst_qk, 3), flush=True)
json.dump(res, open(f"results/r8_confirm_{size}" + ("" if len(sys.argv) <= 2 else "_L" + sys.argv[2].replace(",", "_")) + ".json", "w"), indent=1)
