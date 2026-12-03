"""Tables for the closing rounds 31 and 32, from the saved result files. Usage: r31_32_tables.py <explore|confirm>"""
import sys, json, os
mode = sys.argv[1]; MODELS = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]
f = f"results/r31_groups_2.7b_{mode}.json"
if os.path.exists(f):
    S = json.load(open(f))["summary"]; print(f"ROUND 31, Olmicro 2.7B, {mode}, {S['n_passages']} passages. margin A {S['margin_A']:.2f}, B {S['margin_B']:.2f}, identity max diff {S['identity_maxdiff']:.2e}")
    print(f"  p(spaced token) A {S['p_conv']['A']:.3f}  B {S['p_conv']['B']:.1e}")
    for cn, s in S["share"].items(): print(f"  {cn:26s} {s['share']:6.3f} [{s['lo']:.2f}, {s['hi']:.2f}]   p {S['p_conv'][cn]:.4f}   passages above 0.5: {sum(x > 0.5 for x in s['per_passage'])}/{len(s['per_passage'])}")
    print("  free writing (spaced marks, ordinary marks, passages mostly spaced / mostly ordinary / all)")
    for cn, w in S["writing"].items(): print(f"  {cn:26s} {w['spaced']:4d} {w['ordinary']:4d}   {w['passages_mostly_spaced']}/{w['passages_mostly_ordinary']}/{w['passages']}")
R = {m: json.load(open(f"results/r32_quotes_{m}_{mode}.json"))["summary"] for m in MODELS if os.path.exists(f"results/r32_quotes_{m}_{mode}.json")}
if R:
    print(f"\nROUND 32, curly against straight quote marks, {mode}"); ms = list(R)
    print("  passages used      ", "  ".join(f"{m}:{R[m]['n_passages']}" for m in ms), "  identity max diff", "  ".join(f"{R[m]['identity_maxdiff']:.1e}" for m in ms))
    for kind in ("all", "open", "apos"):
        print(f"  [{kind}] margin A   ", "  ".join(f"{R[m][kind]['margin_A']:6.2f}" for m in ms)); print(f"  [{kind}] margin B   ", "  ".join(f"{R[m][kind]['margin_B']:6.2f}" for m in ms))
        print(f"  [{kind}] p(curly) A ", "  ".join(f"{R[m][kind]['p_curly']['A']:6.3f}" for m in ms)); print(f"  [{kind}] p(curly) B ", "  ".join(f"{R[m][kind]['p_curly']['B']:6.3f}" for m in ms))
        for cn in R[ms[0]][kind]["share"]:
            print(f"  [{kind}] {cn:30s}", "  ".join(f"{R[m][kind]['share'][cn]['share']:6.3f}" for m in ms))
            if kind == "all" and cn in ("B<-A last_group", "B<-A all_gdn", "B<-cross last_group", "A<-B last_group"):
                print(f"  [{kind}] {'  interval':30s}", "  ".join(f"{R[m][kind]['share'][cn]['lo']:.2f}-{R[m][kind]['share'][cn]['hi']:.2f}" for m in ms))
                print(f"  [{kind}] {'  p(curly)':30s}", "  ".join(f"{R[m][kind]['p_curly'][cn]:6.3f}" for m in ms))
                print(f"  [{kind}] {'  passages above 0.5':30s}", "  ".join(f"{sum(x > 0.5 for x in R[m][kind]['share'][cn]['per_passage']):3d}/{R[m]['n_passages']:<2d}" for m in ms))
    print("  free writing: curly marks / straight marks (passages mostly curly / mostly straight / all)")
    for cn in R[ms[0]]["writing"]:
        print(f"  {cn:30s}", "  ".join(f"{R[m]['writing'][cn]['curly']}/{R[m]['writing'][cn]['straight']} ({R[m]['writing'][cn]['passages_mostly_curly']}/{R[m]['writing'][cn]['passages_mostly_straight']}/{R[m]['writing'][cn]['passages']})" for m in ms))
    # which opening mark: mean probability of the four marks at the speech-tag endings, split by whether the donor and the host book use the same kind
    print("  opening mark at speech tags, mean P over items: [curly double, curly single, straight double, straight single]")
    for m in ms:
        rows = [r for r in json.load(open(f"results/r32_quotes_{m}_{mode}.json"))["rows"] if r["kind"] == "open"]
        for cn in ("A", "B", "B<-A last_group", "B<-cross last_group"):
            v = [sum(r["four"][cn][j] for r in rows) / len(rows) for j in range(4)]; print(f"    {m:10s} {cn:22s}", "  ".join(f"{x:.3f}" for x in v))
