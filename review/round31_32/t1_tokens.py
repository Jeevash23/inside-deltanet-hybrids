"""CPU-only tokenizer checks for r32_quotes.py / r31_groups.py. No model is loaded."""
import re, json, sys
from transformers import AutoTokenizer
TOKS = {"olmicro": AutoTokenizer.from_pretrained("bulk/models/olmicro-275m-base/main", trust_remote_code=True),
        "qwen": AutoTokenizer.from_pretrained("bulk/models/Qwen3.5-0.8B-Base")}
OPEN = ["He said", "She turned to him and said", "Then he asked", "At last she replied", "He looked up and cried", "She whispered"]
APOS = ["I don", "It wasn", "She couldn", "He didn"]
COMMA = ["However", "In the morning", "After a while", "At last", "On the other hand", "Meanwhile", "For a moment", "Of course"]
STOP = ["He said nothing", "It was late", "She did not answer", "Nobody came"]
for nm, tok in TOKS.items():
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    bos = tok("a")["input_ids"][:-len(enc("a"))]
    print("=====", nm, "bos", bos, "tok('a')", tok("a")["input_ids"], "enc('a')", enc("a"))
    t = {}
    for s in [" “", ' "', "’t", "'t", " ‘", " '", " ,", ",", " .", ".", " ~"]:
        e = enc(s); t[s] = e[0]; print("  single", repr(s), e, "decode->", repr(tok.decode(e)), "OK" if len(e) == 1 and tok.decode(e) == s else "!!")
    pc = lambda ids: [tok.decode([x]) for x in ids]
    print("  -- open endings: is the mark token the natural continuation?")
    for o in OPEN:
        ct = " " + o + ","; C = enc(ct)
        for word in ["I", "You", "Come", "What", "No", "Oh"]:
            for mark, key in (("“", " “"), ('"', ' "')):
                full = enc("It was late." + ct + " " + mark + word)
                base = enc("It was late.") + C
                natural = full[:len(base)] == base and full[len(base)] == t[key]
                if not natural: print("    NOT NATURAL", repr(ct + " " + mark + word), pc(full))
        print("   ", repr(ct), pc(C))
    print("  -- apos endings")
    for o in APOS:
        ct = " " + o; C = enc(ct)
        for mark, key in (("’", "’t"), ("'", "'t")):
            for tail in ["", " know", " think so.", " like it,"]:
                full = enc("It was late." + ct + mark + "t" + tail); base = enc("It was late.") + C
                natural = full[:len(base)] == base and full[len(base)] == t[key]
                print("    ", "natural" if natural else "NOT NATURAL", repr(ct + mark + "t" + tail), pc(full[len(enc("It was late.")):]))
        # paragraph-start context and after a closing quote
        for pre in ["”", '"', "\n\n"]:
            for mark in ("’", "'"):
                full = enc("It was late." + pre + ct + mark + "t"); print("       ctx", repr(pre), pc(full[-5:]))
    print("  -- context join: prefix ends '.', then C: does enc(prefix)+enc(C) == enc(prefix+C)?")
    for ct in [" " + o + "," for o in OPEN] + [" " + o for o in APOS] + [" " + o for o in COMMA + STOP] + [" The"]:
        a = enc("He went home.") + enc(ct); b = enc("He went home." + ct)
        if a != b: print("    JOIN DIFFERS", repr(ct), pc(a), pc(b))
    print("  -- r31 endings: natural next token ' ,' / ','")
    for o in COMMA[:3] + STOP[:2]:
        print("    ", repr(o), pc(enc("It was late . " + o + " , he")), pc(enc("It was late. " + o + ", he")), pc(enc("It was late . " + o + " . He")), pc(enc("It was late. " + o + ". He")))
    print("  -- single-token decode keeps leading space:", repr(tok.decode([t[" ,"]])), repr(tok.decode([t[" ."]])), repr(tok.decode([t[" “"]])))
    print("  -- tokens that contain marks, vocabulary scan")
    V = tok.get_vocab(); inv = {v: k for k, v in V.items()}
    cur = [i for i in range(len(inv)) if i in inv and any(ch in "“”‘’" for ch in tok.decode([i]))]
    stt = [i for i in range(len(inv)) if i in inv and any(ch in "\"'" for ch in tok.decode([i]))]
    print("     tokens with a curly mark:", len(cur), " with a straight mark:", len(stt))
    print("     curly starting with space+open:", [repr(tok.decode([i])) for i in cur if tok.decode([i]).startswith((" “", " ‘"))][:40])
    print("     straight starting with space:", [repr(tok.decode([i])) for i in stt if tok.decode([i]).startswith((' "', " '"))][:40])
    print("     curly apostrophe pieces:", [repr(tok.decode([i])) for i in cur if tok.decode([i]).startswith("’")][:40])
    print("     straight apostrophe pieces:", [repr(tok.decode([i])) for i in stt if tok.decode([i]).startswith("'")][:40])
    print("     n’t style:", [repr(tok.decode([i])) for i in cur + stt if "n’t" in tok.decode([i]) or "n't" in tok.decode([i])][:40])
