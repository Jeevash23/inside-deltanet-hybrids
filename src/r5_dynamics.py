import sys, os, json, glob, torch
sys.path.insert(0, "src"); from common import *
OUT = "results/r5_dynamics.jsonl"
done = set()
if os.path.exists(OUT): done = {json.loads(l)["rev"] for l in open(OUT)}
revs = sorted(os.path.basename(d) for d in glob.glob("bulk/models/olmicro-275m-base/*") if os.path.exists(d + "/.done") or d.endswith("main"))
tok = None
L = 256; seq = random_tokens(16, L, seed=L).cuda(); ids = torch.cat([seq, seq], 1); BS = 4
GDN = [0, 1, 2, 3, 5, 6, 7, 8]
for rev in revs:
    if rev in done: continue
    tok, m = load(rev=rev)
    nat = natural_batches(tok, "explore", T=512, nb=2, bs=4)
    means, _ = compute_means(m, nat)
    with torch.no_grad(): natloss = torch.cat([token_losses(m, b) for b in nat]).mean().item()
    def drop():
        with torch.no_grad(): ls = torch.cat([token_losses(m, ids[b:b+BS]) for b in range(0, 16, BS)])
        return (ls[:, :L-1].mean(1) - ls[:, L:2*L-1].mean(1)).mean().item()
    r = {"rev": rev, "nat_loss": natloss, "drop": drop()}
    with Ablate(m, {4: "mean", 9: "mean"}, means): r["drop_noattn"] = drop()
    for i in GDN:
        la = m.model.layers[i].linear_attn
        for c in "qkv":
            w = getattr(la, f"{c}_conv1d").weight; keep = w.detach().clone()
            with torch.no_grad(): w[:, :, :3] = 0
            r[f"drop_L{i}{c}now"] = drop()
            with torch.no_grad(): w.copy_(keep)
    la = m.model.layers[3].linear_attn; w = la.v_conv1d.weight; keep = w.detach().clone()
    with torch.no_grad(): w[:, :, :2] = 0
    r["drop_L3v_t1only"] = drop()
    with torch.no_grad(): w.copy_(keep)
    m.config._attn_implementation = "eager"
    for i in ATTN: m.model.layers[i].self_attn.config._attn_implementation = "eager"
    L2 = 64; s2 = random_tokens(8, L2, seed=999).cuda(); ids2 = torch.cat([s2, s2], 1); pos = torch.arange(L2, 2 * L2).cuda()
    with torch.no_grad(): As = [a for a in m(ids2, output_attentions=True).attentions if a is not None]
    for i, A in zip(ATTN, As):
        ind = A.float()[:, :, pos, pos - L2 + 1].mean((0, 2))
        r[f"ind_L{i}"] = [round(x, 4) for x in ind.tolist()]
    print(rev, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("drop_L") or k in ("drop_L3vnow", "drop_L3qnow", "drop_L3know", "drop_L3v_t1only")}, flush=True)
    open(OUT, "a").write(json.dumps(r) + "\n")
    del m; torch.cuda.empty_cache()
