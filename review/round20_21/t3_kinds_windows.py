"""Items 4 and 5 (text side). Tokenisers only, CPU. Rebuilds the windows the way r20/r21 do, runs the scripts' own
`kind` code VERBATIM (exec of the source lines) and compares with a brute-force labelling written from the stated meaning."""
import sys, os, random, numpy as np, torch
from transformers import AutoTokenizer
HERE = "."; os.chdir(HERE)
toks = {"olmicro": AutoTokenizer.from_pretrained("bulk/models/olmicro-275m-base/main", trust_remote_code=True), "qwen": AutoTokenizer.from_pretrained("bulk/models/Qwen3.5-0.8B-Base")}
r20 = open("src/r20_horizon.py").read().split("\n"); r21 = open("src/r21_where_reach.py").read().split("\n")
kind_src = {"r20": "\n".join(r20[22:27]), "r21": "\n".join(r21[26:31])}
assert kind_src["r20"].startswith("kind = np.zeros") and kind_src["r21"].startswith("kind = np.zeros")
print("kind code identical in r20 and r21:", kind_src["r20"] == kind_src["r21"])
def pieces(fn):
    text = open(os.path.join(HERE, "bulk", "data", fn)).read(); parts = text.split("\n = ")
    art = []; cur = -1
    for a in parts:
        if not a.startswith("= "): cur += 1
        art.append(cur)
    keep = [(a, art[i]) for i, a in enumerate(parts) if len(a) > 2000]
    return [a for a, _ in keep], [x for _, x in keep]
def brute(seq):
    out = []
    for t in range(len(seq) - 1):
        prev, nxt = seq[t], seq[t + 1]
        if any(seq[u] == prev and seq[u + 1] == nxt for u in range(t)): out.append(2)
        elif nxt in seq[:t + 1]: out.append(1)
        else: out.append(0)
    return out
for fam, tok in toks.items():
    probe = " Hello world , this is a test ."
    print(f"\n[{fam}] special tokens added by tok(text): {tok(probe)['input_ids'] != tok(probe, add_special_tokens=False)['input_ids']}; first ids {tok(probe)['input_ids'][:4]}")
    sets = {}
    for label, fn, seed, sel, nw in (("r20 explore = r21", "wikitext103_test.txt", 1201, "first", 12), ("r20 confirm", "wikitext103_test.txt", 1201, "second", 12), ("r21b confirm", "wikitext103_validation.txt", 2102, "all", 16)):
        arts, art_id = pieces(fn); rng = random.Random(seed); idx = list(range(len(arts))); rng.shuffle(idx)
        use = idx[:len(idx) // 2] if sel == "first" else idx[len(idx) // 2:] if sel == "second" else idx
        rows = []; src = []; tried = 0
        for j in use:
            tried += 1; x = tok(arts[j])["input_ids"][:1024]
            if len(x) == 1024: rows.append(x); src.append(art_id[j])
            if len(rows) == nw: break
        ids = torch.tensor(rows); N, T = ids.shape; sets[label] = (rows, src)
        ns = dict(np=np, ids=ids, N=N, T=T); exec(kind_src["r20"], ns); kind = ns["kind"]
        bf = np.array([brute(r) for r in rows]); pos = np.tile(np.arange(1, T), (N, 1))
        print(f"[{fam}] {label}: windows {N} (pieces tried {tried} of {len(use)}), from true articles {src} -> {len(set(src))} distinct")
        print(f"      kind == brute force: {bool((kind == bf).all())}; shares new/seen/copy = {[(round(float((kind == c).mean()), 3)) for c in (0, 1, 2)]}; counts {[int((kind == c).sum()) for c in (0, 1, 2)]}")
        for name, mk in (("pos 1-15", pos < 16), ("pos 16-255", (pos >= 16) & (pos < 256)), ("pos 256-1023", pos >= 256)):
            print(f"      {name}: n per window {int(mk[0].sum())}; shares new/seen/copy {[(round(float((kind[mk] == c).mean()), 3)) for c in (0, 1, 2)]}")
        print(f"      per-window copy count min/max {int((kind == 2).sum(1).min())}/{int((kind == 2).sum(1).max())}; new count min/max {int((kind == 0).sum(1).min())}/{int((kind == 0).sum(1).max())}")
        print(f"      first window starts: {tok.decode(rows[0][:14])!r}")
    a, b = set(sets["r20 explore = r21"][1]), set(sets["r20 confirm"][1])
    print(f"[{fam}] true articles used by BOTH the explore and the confirm windows of r20: {sorted(a & b)} ({len(a & b)} articles; explore windows touching them {sum(x in b for x in sets['r20 explore = r21'][1])}/12, confirm windows {sum(x in a for x in sets['r20 confirm'][1])}/12)")
    ex = {tuple(r) for r in sets["r20 explore = r21"][0]}; co = {tuple(r) for r in sets["r20 confirm"][0]}; print(f"      identical windows in both: {len(ex & co)}")
