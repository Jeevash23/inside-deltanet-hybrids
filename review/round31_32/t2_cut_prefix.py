"""CPU-only replica of r32_quotes.cut / r29_common.cut / prefix / partner. Compares against the saved explore summaries where possible."""
import re, json, sys, difflib
sys.path.insert(0, "src"); from r25_wikify import wikify
from transformers import AutoTokenizer
K = 384; MINQ = 8; CURLY = "“”‘’"
straight = lambda s: s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
TOKS = {"olmicro": AutoTokenizer.from_pretrained("bulk/models/olmicro-275m-base/main", trust_remote_code=True),
        "qwen": AutoTokenizer.from_pretrained("bulk/models/Qwen3.5-0.8B-Base")}
SETS = {"explore": json.load(open("bulk/data/r25_texts.json"))["fiction_new"], "confirm": json.load(open("bulk/data/r31_texts.json"))["fiction_r31"]}
def partner(pi, CUT, n, step=4):
    pj = (pi + step) % n
    while CUT[pj] is None or pj == pi: pj = (pj + 1) % n
    return pj
for mode, P in SETS.items():
    print("\n########", mode, len(P), "passages; straight marks already in the printed text per passage:", [sum(ch in "\"'" for ch in s) for s in P])
    for nm, tok in TOKS.items():
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]; dot, sdot = enc(".")[0], enc(" .")[0]
        # ---- r32 cut
        def cut32(s):
            for c in reversed([mm.end() for mm in re.finditer(r"[a-z]\.(?= [A-Z])", s) if mm.end() < 0.9 * len(s)]):
                b = enc(s[:c])
                if len(b) < K or b[-1] != dot or enc(straight(s[:c]))[-1] != dot: continue
                if sum(ch in CURLY for ch in tok.decode(b[-K:])) >= MINQ: return c
            return None
        def cut31(s):
            for c in reversed([mm.end() for mm in re.finditer(r"[a-z]\.(?= [A-Z])", s) if mm.end() < 0.9 * len(s)]):
                b = enc(s[:c])
                if len(b) >= K and b[-1] == dot and enc(wikify(s[:c]))[-1] == sdot: return c
            return None
        CUT = [cut32(s) for s in P]; ok = [i for i in range(len(P)) if CUT[i] is not None]
        print(f"\n== r32 {mode} {nm}: used {len(ok)} of {len(P)}, skipped {[i for i in range(len(P)) if CUT[i] is None]}; free-writing passages (even index) {[i for i in ok if i % 2 == 0]}")
        same = [(pi, partner(pi, CUT, len(P))) for pi in ok if pi // 4 == partner(pi, CUT, len(P)) // 4]
        print("   partners:", [(pi, partner(pi, CUT, len(P))) for pi in ok], " SAME-NOVEL pairs:", same)
        nq = {}
        for pi in ok:
            s = P[pi]; c = CUT[pi]; ea, eb = enc(s[:c]), enc(straight(s[:c])); pa, pb = ea[-K:], eb[-K:]
            assert len(pa) == K and len(pb) == K, (pi, len(ea), len(eb))
            ta, tb = tok.decode(pa), tok.decode(pb); nq[pi] = sum(ch in CURLY for ch in ta)
            sa = straight(ta)
            # how the two prefixes differ once the marks are made the same: one is a suffix of the other
            if sa == tb: d = "identical text"
            elif sa.endswith(tb): d = f"A has {len(sa) - len(tb)} extra chars at the start: {sa[:len(sa) - len(tb)]!r}"
            elif tb.endswith(sa): d = f"B has {len(tb) - len(sa)} extra chars at the start: {tb[:len(tb) - len(sa)]!r}"
            else: d = "NOT SUFFIXES OF EACH OTHER " + repr(sa[:60]) + " | " + repr(tb[:60])
            nstr_in_A = sum(ch in "\"'" for ch in ta); ncur_in_B = sum(ch in CURLY for ch in tb)
            last_open = max(ta.rfind("“"), -1) > ta.rfind("”")
            # how many tokens differ in count between forms over the same char span
            print(f"   p{pi:2d} cut {c} of {len(s)}  tokens curly {len(ea)} straight {len(eb)}  curly marks in A prefix {nq[pi]} (double {sum(ch in '“”' for ch in ta)}, single {sum(ch in '‘’' for ch in ta)})"
                  f"  straight marks in A {nstr_in_A}  curly in B {ncur_in_B}  prefix ends inside open speech: {last_open}  | {d}")
            print(f"        A ends {ta[-50:]!r}")
        saved = None
        for m in (["275m", "450m", "810m", "1.4b", "2.7b"] if nm == "olmicro" else ["qwen-0.8B", "qwen-2B"]):
            try: S = json.load(open(f"results/r32_quotes_{m}_{mode}.json"))["summary"]
            except FileNotFoundError: continue
            if mode != "explore": continue
            sv = {int(k): v for k, v in S["curly_marks_in_prefix"].items()}
            print(f"   saved {m}: skipped {S['skipped']} match={S['skipped'] == [i for i in range(len(P)) if CUT[i] is None]}  curly_marks_in_prefix match={sv == nq}")
        if nm == "olmicro":
            C31 = [cut31(s) for s in P]; ok31 = [i for i in range(len(P)) if C31[i] is not None]
            print(f"== r31 {mode} olmicro: used {len(ok31)} of {len(P)}; skipped {[i for i in range(len(P)) if C31[i] is None]}; free-writing passages {[i for i in ok31 if i % 2 == 0]}")
            pr = [(pi, partner(pi, C31, len(P))) for pi in ok31]; print("   partners:", pr, " SAME-NOVEL:", [x for x in pr if x[0] // 4 == x[1] // 4])
            for pi in ok31:
                s = P[pi]; c = C31[pi]; ea, eb = enc(wikify(s[:c])), enc(s[:c]); assert len(ea) >= K and len(eb) >= K
                ta, tb = tok.decode(ea[-K:]), tok.decode(eb[-K:])
                print(f"   p{pi:2d} cut {c}  tokens spaced {len(ea)} plain {len(eb)}  chars in prefix spaced {len(ta)} plain {len(tb)}  same cut as r32: {c == CUT[pi]}")
