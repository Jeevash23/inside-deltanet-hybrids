"""CPU-only checks on the saved explore files: partners, item counts, shares recomputed, mark counts recomputed, judge dry run."""
import json, re, sys, numpy as np, io, contextlib
sys.path.insert(0, "src"); from r31_common import shares
MODELS = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]
files = {"r31 2.7b": "results/r31_groups_2.7b_explore.json", **{"r32 " + m: f"results/r32_quotes_{m}_explore.json" for m in MODELS}}
for nm, f in files.items():
    D = json.load(open(f)); S, rows, gen = D["summary"], D["rows"], D["writing_rows"]
    pairs = sorted({(r["passage"], r["partner"]) for r in rows} | {(r["passage"], r["partner"]) for r in gen})
    same = [p for p in pairs if p[0] // 4 == p[1] // 4]
    cnt = {}
    for r in rows: cnt[r["passage"]] = cnt.get(r["passage"], 0) + 1
    print(f"\n== {nm}: {len(rows)} rows, {len(cnt)} passages, items per passage {sorted(set(cnt.values()))}, same-novel pairs {same}")
    print("   pairs", pairs)
    # one partner per passage?
    assert len({p[0] for p in pairs}) == len(pairs)
    conds = [k for k in rows[0] if k.startswith(("B<-", "A<-"))]
    kinds = ["all"] if nm.startswith("r31") else ["all", "open", "apos"]
    worst = 0
    for kind in kinds:
        R = [r for r in rows if kind == "all" or r.get("kind") == kind]; saved = S["share"] if nm.startswith("r31") else S[kind]["share"]
        A = np.array([r["A"] for r in R]); B = np.array([r["B"] for r in R]); pas = np.array([r["passage"] for r in R]); ps = sorted(set(pas.tolist()))
        for cn in conds:
            x = np.array([r[cn] for r in R]); mv = (x - B) if cn.startswith("B<-") else (A - x)
            item = mv.sum() / (A - B).sum(); perp = np.mean([mv[pas == p].mean() for p in ps]) / np.mean([(A - B)[pas == p].mean() for p in ps])
            worst = max(worst, abs(item - saved[cn]["share"]), abs(item - perp))
            assert saved[cn]["lo"] <= saved[cn]["hi"]
        # gap sign per item and per passage
        gp = np.array([(A - B)[pas == p].mean() for p in ps])
        print(f"   [{kind}] items with A-B gap <= 0: {(A - B <= 0).sum()} of {len(A)}; smallest passage gap {gp.min():.2f}, mean gap {gp.mean():.2f}; passages with gap < 1: {[int(p) for p, g in zip(ps, gp) if g < 1]}")
        again = shares(R, conds)
        assert all(abs(again[c]["share"] - saved[c]["share"]) < 1e-12 and abs(again[c]["lo"] - saved[c]["lo"]) < 1e-12 for c in conds)
    print(f"   shares recomputed: largest difference from saved / from per-passage form {worst:.2e}; identity share {(S['share'] if nm.startswith('r31') else S['all']['share'])['B<-A identity']['share']:.4f}, identity maxdiff {S['identity_maxdiff']:.3f}")
    # writing rows
    wc = {}
    for r in gen: wc.setdefault(r["cond"], []).append(r["passage"])
    print("   writing: passages per cond", {c: len(v) for c, v in wc.items()}, "lengths", sorted({len(r["gen"]) for r in gen}), "passages", sorted(set(gen[0]["passage"] for _ in [0]) | {r["passage"] for r in gen}))
    bad = 0
    for r in gen:
        if nm.startswith("r31"):
            a = sum(bool(re.match(r"^ [,.;:!?]", q)) for q in r["pieces"]); b = sum(bool(re.match(r"^[,.;:!?]", q)) for q in r["pieces"]); bad += (a != r["n_spaced"]) + (b != r["n_ordinary"])
        else:
            a = sum(ch in "“”‘’" for ch in r["text"]); b = sum(ch in "\"'" for ch in r["text"]); bad += (a != r["n_curly"]) + (b != r["n_straight"])
            if "".join(r["pieces"]) != r["text"]: print("     pieces != text", r["cond"], r["passage"])
            if "�" in r["text"]: print("     replacement char in text", r["cond"], r["passage"], repr(r["text"][-20:]))
    print("   mark counts recomputed, mismatches:", bad)
    if nm.startswith("r31"):
        # marks that the two regexes miss: a spaced mark not at token start, or a mark after a space in two tokens
        odd = [(r["cond"], r["passage"], q) for r in gen for i, q in enumerate(r["pieces"]) if re.search(r"[,.;:!?]", q) and not re.match(r"^ ?[,.;:!?]", q)]
        sp2 = [(r["cond"], r["passage"]) for r in gen for i, q in enumerate(r["pieces"][1:]) if re.match(r"^[,.;:!?]", q) and r["pieces"][i].endswith(" ")]
        print("   r31 pieces with a mark not at the start:", len(odd), odd[:12], " ordinary-counted marks that follow a token ending in a space:", len(sp2))
    else:
        for cn in ("B", "B<-A last_group", "A<-B last_group", "B<-cross_straight last_group", "A"):
            R = [r for r in gen if r["cond"] == cn]
            print(f"   {cn:30s} curly {[r['n_curly'] for r in R]} straight {[r['n_straight'] for r in R]}  of which apostrophes inside words (straight) {[len(re.findall(r'(?<=[A-Za-z])[’\x27](?=[A-Za-z])', r['text'])) for r in R]}")
# same generated text between rows that should be unpatched duplicates? A and B rows are unpatched; check first tokens exist
print("\n== judge dry run on explore files (same code, paths switched, nothing written)")
src = open("src/r31_32_judge.py").read().replace("_confirm.json", "_explore.json").replace('json.dump(out, open("results/r31_32_judgement.json", "w"), indent=1)', "pass")
assert "r31_32_judgement" not in src.replace("Writes results/r31_32_judgement.json", "")
exec(compile(src, "judge_dry", "exec"), {})
