"""Review test 2 (CPU, tokenizers only, no model). Prefix construction, endings, partner passages, fit and test sets.
The cut() and prefix() below are re-typed from r28_transplant.py lines 53-62, and compared with r29_common's own text by eye."""
import os, re, sys, json, hashlib, collections
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = "."; os.chdir(HERE); sys.path.insert(0, "src")
from r25_wikify import wikify
from transformers import AutoTokenizer
K = 384; tilde = lambda s: s.replace(",", " ~"); FORMS = {"plain": lambda s: s, "spaced": wikify, "tilde": tilde}
COMMA = ["However", "In the morning", "After a while", "At last", "On the other hand", "Meanwhile", "For a moment", "Of course"]
STOP = ["He said nothing", "It was late", "She did not answer", "Nobody came"]
d25 = json.load(open("bulk/data/r25_texts.json")); d28 = json.load(open("bulk/data/r28_texts.json"))
SETS = {"explore": (d25["fiction_new"], d25["windows"]), "confirm": (d28["fiction_r28"], d28["windows"])}
print("r25 novels", sorted({w[0] for w in d25["windows"]}), "r28 novels", sorted({w[0] for w in d28["windows"]}),
      "shared:", sorted({w[0] for w in d25["windows"]} & {w[0] for w in d28["windows"]}))
allp = d25["fiction_new"] + d28["fiction_r28"]; print("passages", len(d25["fiction_new"]), len(d28["fiction_r28"]), "distinct", len(set(allp)))
# overlap between any two passages (shared 200-character windows)
grams = [set(s[i:i + 200] for i in range(0, len(s) - 200, 50)) for s in allp]
print("pairs of passages sharing a 200-char window:", [(i, j) for i in range(len(allp)) for j in range(i) if grams[i] & {s for s in grams[j]}])
th = {}
for n in ["275m", "450m", "810m", "1.4b", "2.7b"]:
    for f in ("tokenizer.json",):
        p = f"bulk/models/olmicro-{n}-base/main/{f}"; th[n] = hashlib.md5(open(p, "rb").read()).hexdigest()[:10] if os.path.exists(p) else None
for n in ["0.8B", "2B"]:
    p = f"bulk/models/Qwen3.5-{n}-Base/tokenizer.json"; th["qwen-" + n] = hashlib.md5(open(p, "rb").read()).hexdigest()[:10] if os.path.exists(p) else None
print("tokenizer.json md5:", th)
for tname, tp in (("olmicro", "bulk/models/olmicro-275m-base/main"), ("qwen", "bulk/models/Qwen3.5-0.8B-Base")):
    tok = AutoTokenizer.from_pretrained(tp, trust_remote_code=True)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    bos = tok("a")["input_ids"][:-len(enc("a"))]; tid = {s: enc(s)[0] for s in [" ,", ",", " .", ".", " ~"]}
    print(f"\n== {tname}: tok('a') = {tok('a')['input_ids']}, enc('a') = {enc('a')}, bos = {bos}, single-token checks {[len(enc(s)) for s in tid]}, PAD ' the' = {enc(' the')}")
    def cut(s):
        cuts = [mm.end() for mm in re.finditer(r"[a-z]\.(?= [A-Z])", s) if mm.end() < 0.9 * len(s)]
        for c in reversed(cuts):
            b = enc(s[:c])
            if len(b) >= K - len(bos) and b[-1] == tid["."] and enc(wikify(s[:c]))[-1] == tid[" ."]: return c
        return None
    for mode, (P, W) in SETS.items():
        NP = len(P); CUT = [cut(s) for s in P]; ok = [i for i in range(NP) if CUT[i] is not None]
        print(f"-- {mode}: {NP} passages, usable {len(ok)}, novels in order {[w[0] for w in W]}")
        pre = lambda pi, form: bos + enc(FORMS[form](P[pi][:CUT[pi]]))[-(K - len(bos)):]
        bad = collections.Counter(); stats = collections.defaultdict(list); same_novel = []
        for pi in ok:
            pj = (pi + 4) % NP
            while CUT[pj] is None: pj = (pj + 4) % NP
            if W[pi][0] == W[pj][0]: same_novel.append((pi, pj))
            txt = P[pi][:CUT[pi]]; p = {f: pre(pi, f) for f in FORMS}
            for f in FORMS:
                if len(p[f]) != K: bad[f"{f} prefix length != K"] += 1
                full = enc(FORMS[f](txt)); stats[f"{f} tokens before left cut"].append(len(full))
                # how much of the text each form covers: decode the kept tokens and count characters of the original it corresponds to
                kept = tok.decode(p[f][len(bos):]); stats[f"{f} kept chars"].append(len(kept))
                stats[f"{f} n ' ,' tok"].append(p[f].count(tid[" ,"])); stats[f"{f} n ',' tok"].append(p[f].count(tid[","])); stats[f"{f} n ' ~' tok"].append(p[f].count(tid[" ~"]))
                stats[f"{f} n ' .' tok"].append(p[f].count(tid[" ."])); stats[f"{f} n '.' tok"].append(p[f].count(tid["."]))
                stats[f"{f} tokens containing a comma char"].append(sum("," in tok.decode([t]) for t in p[f])); stats[f"{f} tokens containing ~"].append(sum("~" in tok.decode([t]) for t in p[f]))
                # distance (tokens) from the last convention mark to the end of the prefix
                marks = [n for n, t in enumerate(p[f]) if t in ((tid[" ,"], tid[" ."]) if f == "spaced" else (tid[" ~"],) if f == "tilde" else (tid[","], tid["."]))]
                stats[f"{f} last mark distance from end"].append(K - 1 - marks[-1] if marks else None)
                # natural tokenization of prefix text + ending equals prefix tokens + ending tokens?
                for o in COMMA + STOP:
                    if enc(FORMS[f](txt) + " " + o) != full + enc(" " + o): bad[f"{f}: enc(text + ending) != enc(text) + enc(ending)"] += 1
            if p["plain"][-1] != tid["."]: bad["plain last token not '.'"] += 1
            if p["spaced"][-1] != tid[" ."]: bad["spaced last token not ' .'"] += 1
            if p["tilde"][-1] != tid["."]: bad["tilde last token not '.'"] += 1
            # do the three prefixes cover the same span of text? compare the first words kept
            words = {f: len(re.sub(r"[^A-Za-z]+", " ", tok.decode(p[f][len(bos):])).split()) for f in FORMS}
            stats["words kept: spaced / plain"].append(round(words["spaced"] / words["plain"], 3)); stats["words kept: tilde / plain"].append(round(words["tilde"] / words["plain"], 3))
        print("   problems:", dict(bad) or "none", "| partner in the same novel:", same_novel or "none", "| CUT None:", [i for i in range(NP) if CUT[i] is None])
        for k_, v_ in stats.items():
            vv = [x for x in v_ if x is not None]; print(f"   {k_:42s} min {min(vv):7.3f} mean {sum(vv) / len(vv):8.3f} max {max(vv):7.3f}" + ("" if len(vv) == len(v_) else f" (missing in {len(v_) - len(vv)})"))
    for o in COMMA + STOP: print("   ending", repr(" " + o), enc(" " + o), end=";")
    print()
