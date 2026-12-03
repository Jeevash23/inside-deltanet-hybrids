"""How r20/r21 cut the text into 'articles'. Pure text, no model."""
import os, random, re, sys
HERE = "."
for fn, seed in (("wikitext103_test.txt", 1201), ("wikitext103_validation.txt", 2102)):
    text = open(os.path.join(HERE, "bulk", "data", fn)).read()
    parts = text.split("\n = ")
    arts = [a for a in parts if len(a) > 2000]
    n_sub = sum(1 for a in parts if a.startswith("= "))          # piece starts at a ' = = Section = = ' header
    n_top = len(parts) - n_sub
    true_titles = re.findall(r"(?m)^ = [^=\n]+ = $", text)
    print(fn, "pieces", len(parts), "of which start at a sub-header", n_sub, "top-level", n_top, "| true article titles in file", len(true_titles), "| pieces > 2000 chars", len(arts))
    # map each kept piece to its true article
    art_of = []; cur = -1
    for a in parts:
        if not a.startswith("= "): cur += 1
        art_of.append(cur)
    keep = [i for i, a in enumerate(parts) if len(a) > 2000]
    rng = random.Random(seed); idx = list(range(len(arts))); rng.shuffle(idx)
    print("  first 80 chars of first 3 kept pieces:", [arts[j][:60].replace("\n", "|") for j in idx[:3]])
    if seed == 1201:
        ex, co = idx[:len(idx) // 2], idx[len(idx) // 2:]
        A = {art_of[keep[j]] for j in ex}; B = {art_of[keep[j]] for j in co}
        print("  explore pieces", len(ex), "from", len(A), "true articles; confirm pieces", len(co), "from", len(B), "; articles in BOTH halves:", len(A & B))
        print("  kept-piece -> true article index, explore first 40:", [art_of[keep[j]] for j in ex[:40]])
        print("  confirm first 40:", [art_of[keep[j]] for j in co[:40]])
    else:
        print("  kept-piece -> true article index, first 40:", [art_of[keep[j]] for j in idx[:40]])
