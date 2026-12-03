"""Round 22, step 0. Build the three sets of 16 passages (text only, no model). CPU, tokenizers only.
wiki: wikitext validation passages not used by round 21b. code: CPython 3.13.0 Lib/*.py. fiction: four Project Gutenberg novels."""
import os, re, json, random, tarfile, hashlib, glob
from transformers import AutoTokenizer
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = "bulk/data/r22_raw"; N = 16; T = 1024
toks = {k: AutoTokenizer.from_pretrained(p, trust_remote_code=True) for k, p in
        [("olmicro", "bulk/models/olmicro-275m-base/main"), ("olmicro_big", "bulk/models/olmicro-2.7b-base/main"),
         ("qwen", "bulk/models/Qwen3.5-0.8B-Base"), ("qwen_big", "bulk/models/Qwen3.5-2B-Base")]}
probe = open("bulk/data/wikitext103_validation.txt").read()[:20000]
assert toks["olmicro"](probe)["input_ids"] == toks["olmicro_big"](probe)["input_ids"] and toks["qwen"](probe)["input_ids"] == toks["qwen_big"](probe)["input_ids"]
def n_tok(s): return min(len(toks["olmicro"](s)["input_ids"]), len(toks["qwen"](s)["input_ids"]))
out = {"T": T, "sources": {}}
# wiki
arts = [a for a in open("bulk/data/wikitext103_validation.txt").read().split("\n = ") if len(a) > 2000]
idx = list(range(len(arts))); random.Random(2102).shuffle(idx)
used = set()
for k in ("olmicro", "qwen"):
    q = [j for j in idx if len(toks[k](arts[j])["input_ids"]) >= T]; used |= set(q[:16])
free = [j for j in idx if j not in used and n_tok(arts[j]) >= T]
assert len(free) >= N, len(free); pick = free[-N:]; assert not (set(pick) & used)
out["wiki"] = [arts[j] for j in pick]; out["sources"]["wiki"] = {"file": "wikitext103_validation.txt", "passage_index": pick, "used_by_r21b": sorted(used)}
# code
dst = f"{RAW}/cpython"
if not glob.glob(f"{dst}/*.py"):
    with tarfile.open(f"{RAW}/cpython-3.13.0.tar.gz") as tf:
        for mem in tf:
            parts = mem.name.split("/")
            if mem.isfile() and len(parts) == 3 and parts[1] == "Lib" and parts[2].endswith(".py"):
                open(f"{dst}/{parts[2]}", "wb").write(tf.extractfile(mem).read())
files = sorted(glob.glob(f"{dst}/*.py")); random.Random(2201).shuffle(files); code, names = [], []
for f in files:
    s = open(f, encoding="utf-8", errors="replace").read()[2000:14000]
    if n_tok(s) >= T: code.append(s); names.append(os.path.basename(f))
    if len(code) == N: break
assert len(code) == N; out["code"] = code; out["sources"]["code"] = {"archive": "cpython v3.13.0, Lib/*.py, characters 2000 to 14000", "files": names}
# fiction
fic, where = [], []
for bid in [1342, 98, 76, 345]:
    s = open(f"{RAW}/gutenberg/pg{bid}.txt", encoding="utf-8").read().replace("\r\n", "\n")
    body = s[s.index("\n", s.index("*** START OF")):s.index("*** END OF")]
    for frac in (0.2, 0.4, 0.6, 0.8):
        a = body.index("\n\n", int(len(body) * frac)) + 2; chunk = body[a:a + 9000]
        chunk = "\n\n".join(re.sub(r"\s*\n\s*", " ", p).strip() for p in chunk.split("\n\n") if p.strip())  # undo hard line wraps
        assert n_tok(chunk) >= T, (bid, frac); fic.append(chunk); where.append([bid, frac])
out["fiction"] = fic; out["sources"]["fiction"] = {"gutenberg_ids": [1342, 98, 76, 345], "windows": where, "note": "hard line wraps joined, paragraph breaks kept"}
for k in ("wiki", "code", "fiction"): assert len(out[k]) == N
out["sha256"] = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in [f"{RAW}/cpython-3.13.0.tar.gz"] + sorted(glob.glob(f"{RAW}/gutenberg/*.txt"))}
json.dump(out, open("bulk/data/r22_texts.json", "w"), indent=1)
print({k: [n_tok(x) for x in out[k]][:4] for k in ("wiki", "code", "fiction")}); print(out["sources"]["code"]["files"]); print("wiki picked", pick, "free", len(free))
