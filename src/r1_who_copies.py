import sys, json, time, torch
sys.path.insert(0, "src"); from common import *
tok, m = load()
nat = natural_batches(tok, "explore", T=512, nb=6, bs=4)
means, head_means = compute_means(m, nat)
torch.save({"means": means, "head_means": head_means}, "results/means_275m_main.pt")
specs = {"none": {}}
for i in range(10): specs[f"L{i}"] = {i: "mean"}
specs["attn4+9"] = {4: "mean", 9: "mean"}
res = {}
for L in [16, 64, 256, 1024]:
    seq = random_tokens(16, L, seed=L).cuda()
    ids = torch.cat([seq, seq], 1)
    bs = 16 if L <= 64 else (4 if L <= 256 else 2)
    for name, spec in specs.items():
        ls = []
        with torch.no_grad(), Ablate(m, spec, means):
            for b in range(0, 16, bs): ls.append(token_losses(m, ids[b:b+bs]))
        ls = torch.cat(ls)
        first = ls[:, 0:L-1].mean(1)       # predicting tokens 2..L of copy 1
        second = ls[:, L:2*L-1].mean(1)    # predicting tokens 2..L of copy 2
        res[f"{L}|{name}"] = dict(first=first.mean().item(), second=second.mean().item(), drop=(first-second).mean().item(),
                                  drop_sd=(first-second).std().item())
        print(L, name, {k: round(v, 3) for k, v in res[f'{L}|{name}'].items()}, flush=True)
# natural-text loss under each ablation for context
for name, spec in specs.items():
    with torch.no_grad(), Ablate(m, spec, means):
        nl = torch.cat([token_losses(m, b) for b in nat[:3]]).mean().item()
    res[f"nat|{name}"] = nl; print("nat", name, round(nl, 3), flush=True)
json.dump(res, open("results/r1_who_copies.json", "w"), indent=1)
