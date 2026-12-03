"""Wiring map: for each DeltaNet layer, remove its v conv past taps and record each attention layer's best induction score.
Also mean-ablate each attention layer and record the share of copying kept."""
import sys, json, torch
sys.path.insert(0, "src"); from common import *
from transformers import AutoModelForCausalLM, AutoTokenizer
size = sys.argv[1]; rev = sys.argv[2] if len(sys.argv) > 2 else "main"
dtype = torch.float32 if size in ("275m", "450m") else torch.bfloat16
p = f"bulk/models/olmicro-{size}-base/{rev}"
tok = AutoTokenizer.from_pretrained(f"bulk/models/olmicro-{size}-base/main", trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
types = m.config.layer_types; ATT = [i for i, t in enumerate(types) if t == "full_attention"]; GDN = [i for i, t in enumerate(types) if t != "full_attention"]
nat = natural_batches(tok, "explore", T=512, nb=2, bs=2)
means, _ = compute_means(m, nat)
L = 256; seq = random_tokens(16, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4 if dtype == torch.float32 else 2
def drop():
    with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS]) for b in range(0, 16, BS)])
    return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item()
res = {"size": size, "rev": rev, "attn_layers": ATT}
base = drop(); res["intact"] = base
for a in ATT:
    with Ablate(m, {a: "mean"}, means): res[f"frac_ablate_attn_L{a}"] = drop() / base
with Ablate(m, {a: "mean" for a in ATT}, means): res["frac_ablate_all_attn"] = drop() / base
m.config._attn_implementation = "eager"
for a in ATT: m.model.layers[a].self_attn.config._attn_implementation = "eager"
L2 = 64; s2 = random_tokens(8, L2, seed=999).cuda(); ids2 = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
def ind():
    with torch.no_grad(): As = [x for x in m(ids2, output_attentions=True).attentions if x is not None]
    return {a: Aw.float()[:, :, pos, pos - L2 + 1].mean((0, 2)).tolist() for a, Aw in zip(ATT, As)}
I0 = ind(); res["ind_intact"] = {a: [round(x, 3) for x in v] for a, v in I0.items()}
best = {a: max(range(len(v)), key=lambda h: v[h]) for a, v in I0.items()}; res["best_head"] = best
wiring = {}
for i in GDN:
    w = m.model.layers[i].linear_attn.v_conv1d.weight; keep = w.detach().clone()
    with torch.no_grad(): w[:, :, :3] = 0
    I1 = ind(); wiring[i] = {a: round(I1[a][best[a]], 3) for a in ATT}
    with torch.no_grad(): w.copy_(keep)
res["wiring_best_head_score_when_vconv_removed"] = wiring
print(json.dumps({k: v for k, v in res.items()}, indent=None))
for i in GDN: print(size, f"GDN{i} v-conv removed ->", {f"attn{a}H{best[a]}": wiring[i][a] for a in ATT}, flush=True)
print(size, "intact best", {f"attn{a}H{best[a]}": round(I0[a][best[a]], 3) for a in ATT}, "ablate attn:", {k: round(v, 3) for k, v in res.items() if k.startswith("frac_ablate")})
json.dump(res, open(f"results/r7b_wiring_{size}_{rev}.json", "w"), indent=1)
