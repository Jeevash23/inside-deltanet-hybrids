"""CPU-only: do the 24 new passages overlap any earlier passage file or earlier raw book? Text only, no tokenizer."""
import json, re, os, glob, hashlib
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower().replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")))
def sh(s, n=8):
    w = norm(s).split(); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
D = json.load(open("bulk/data/r31_texts.json")); new = D["fiction_r31"]; win = D["windows"]
for f, h in D["sha256"].items():
    raw = open("bulk/data/r31_raw/" + f, "rb").read(); t = raw.decode("utf-8")
    mt = re.search(r"Title:\s*(.*)", t); title = mt.group(1).strip() if mt else t[:90].replace("\n", " "); print(f, "sha matches file:", hashlib.sha256(raw).hexdigest() == h, "| title:", title, "| chars", len(t))
old = {}
for f in ["r22_texts.json", "r25_texts.json", "r28_texts.json"]:
    d = json.load(open("bulk/data/" + f))
    for k, v in d.items():
        if isinstance(v, list) and v and isinstance(v[0], str): old[f + ":" + k] = v
print("earlier passage sets:", {k: len(v) for k, v in old.items()})
NS = [sh(s) for s in new]
print("shingles per new passage (8 words):", [len(x) for x in NS][:6], "...")
hit = 0
for k, v in old.items():
    for j, s in enumerate(v):
        o = sh(s)
        for i, n in enumerate(NS):
            c = len(n & o)
            if c: hit += 1; print("  OVERLAP new", i, win[i], "with", k, j, "shared 8-word runs:", c, list(n & o)[:3])
print("passage-to-passage overlaps with earlier files:", hit)
# against the full earlier raw books
raws = glob.glob("bulk/data/r25_raw/*.txt") + glob.glob("bulk/data/r28_raw/*.txt") + glob.glob("bulk/data/r22_raw/gutenberg/**/*.txt", recursive=True) + glob.glob("bulk/data/r22_raw/gutenberg/*")
raws = sorted({r for r in raws if os.path.isfile(r)})
for r in raws:
    t = open(r, "rb").read().decode("utf-8", "replace"); o = sh(t); title = re.search(r"Title: (.*)", t)
    c = [(i, len(n & o)) for i, n in enumerate(NS) if n & o]
    print("  raw", r, "|", title.group(1).strip() if title else "?", "| new passages sharing an 8-word run:", c)
    for i, _ in c[:3]: print("      e.g.", list(NS[i] & o)[:3])
# within the new set
w = [(i, j, len(NS[i] & NS[j])) for i in range(24) for j in range(i + 1, 24) if NS[i] & NS[j]]
print("overlaps among the 24 new passages:", w)
print("exact duplicates of a 200-char span in the wikitext files:", sum(norm(s)[300:500] in norm(open("bulk/data/wikitext103_test.txt").read()[:0] or "") for s in new), "(not tested, wikitext is not fiction)")
# does the prep script reproduce the saved passages?
fic = []
for bid in [145, 110, 45, 2641, 1695, 514]:
    s = open(f"bulk/data/r31_raw/pg{bid}.txt", "rb").read().decode("utf-8").replace("\r\n", "\n"); body = s[s.index("\n", s.index("*** START OF")):s.index("*** END OF")]
    for frac in (0.2, 0.4, 0.6, 0.8):
        a = body.index("\n\n", int(len(body) * frac)) + 2; chunk = body[a:a + 9000]
        fic.append("\n\n".join(re.sub(r"\s*\n\s*", " ", p).strip() for p in chunk.split("\n\n") if p.strip()))
print("prep rule reproduces the saved passages:", fic == new, "| lengths", sorted(len(s) for s in new)[:3], "to", max(len(s) for s in new))
print("marks per passage (curly double, curly single, straight):", [(sum(s.count(c) for c in "“”"), sum(s.count(c) for c in "‘’"), sum(s.count(c) for c in "\"'")) for s in new])
print("passages with underscores / brackets / chapter headings:", [(i, s.count("_"), len(re.findall(r"CHAPTER|Chapter [IVXL0-9]", s))) for i, s in enumerate(new) if s.count("_") or re.search(r"CHAPTER|Chapter [IVXL0-9]", s)])
