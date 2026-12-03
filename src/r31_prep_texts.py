"""Round 31, step 0. 24 new fiction passages (six more novels not used before, all with curly quote marks), text only."""
import os, re, json, hashlib, sys
sys.path.insert(0, "src"); from r25_wikify import wikify
from transformers import AutoTokenizer
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
toks = [AutoTokenizer.from_pretrained(p, trust_remote_code=True) for p in ["bulk/models/olmicro-275m-base/main", "bulk/models/Qwen3.5-0.8B-Base"]]
fic, where, sha = [], [], {}
for bid in [145, 110, 45, 2641, 1695, 514]:
    raw = open(f"bulk/data/r31_raw/pg{bid}.txt", "rb").read(); sha[f"pg{bid}.txt"] = hashlib.sha256(raw).hexdigest()
    s = raw.decode("utf-8").replace("\r\n", "\n"); body = s[s.index("\n", s.index("*** START OF")):s.index("*** END OF")]
    for frac in (0.2, 0.4, 0.6, 0.8):
        a = body.index("\n\n", int(len(body) * frac)) + 2; chunk = body[a:a + 9000]
        chunk = "\n\n".join(re.sub(r"\s*\n\s*", " ", p).strip() for p in chunk.split("\n\n") if p.strip())
        for t in toks: assert min(len(t(chunk)["input_ids"]), len(t(wikify(chunk))["input_ids"])) >= 896, (bid, frac)
        fic.append(chunk); where.append([bid, frac])
json.dump({"fiction_r31": fic, "windows": where, "sha256": sha}, open("bulk/data/r31_texts.json", "w"), indent=1)
print(len(fic)); print(repr(fic[5][:200])); print([(sum(s.count(c) for c in "“”"), sum(s.count(c) for c in "‘’")) for s in fic])
