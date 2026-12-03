"""Judges claims T1 to T9 (round 28) and U1 to U6 (round 29) from the confirmation summaries, exactly as written in prereg/round28_29_transplant.md."""
import json, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]; out = {}
def show(tag, per, text):
    ok = [n for n, v in per.items() if v[0]]; out[tag] = {"holds_in": ok, "n": len(per), "values": {n: v[1] for n, v in per.items()}}
    print(f"{tag}: {len(ok)} of {len(per)}  {text}\n    " + "  ".join(f"{n}={'Y' if v[0] else 'N'}:{v[1]}" for n, v in per.items()))
f28 = "results/r28_summary_confirm.json"
if os.path.exists(f28):
    S = {n: v for n, v in json.load(open(f28)).items()}; M = [n for n in N if n in S]; sp = lambda n: S[n]["spaced"]["share"]; ti = lambda n: S[n]["tilde"]["share"]; r = lambda x: round(x, 3)
    show("T1", {n: (sp(n)["B<-A last_group"] >= 0.60, r(sp(n)["B<-A last_group"])) for n in M}, "spaced, last group >= 0.60")
    show("T2", {n: (sp(n)["B<-A cross last_group"] >= 0.60 and abs(sp(n)["B<-A cross last_group"] - sp(n)["B<-A last_group"]) <= 0.08, (r(sp(n)["B<-A cross last_group"]), r(sp(n)["B<-A last_group"]))) for n in M}, "spaced, other novel >= 0.60 and within 0.08")
    show("T3", {n: (all(abs(x) <= 0.05 for x in (sp(n)["B<-A first_group"], sp(n)["B<-A cross_plain last_group"], ti(n)["B<-A first_group"], ti(n)["B<-A cross_plain last_group"])),
                   tuple(r(x) for x in (sp(n)["B<-A first_group"], sp(n)["B<-A cross_plain last_group"], ti(n)["B<-A first_group"], ti(n)["B<-A cross_plain last_group"]))) for n in M}, "controls within 0.05 (spaced first, spaced other-plain, tilde first, tilde other-plain)")
    show("T4", {n: (sp(n)["B<-A top_layer_top_heads"] >= 0.85 * sp(n)[f"B<-A layer{S[n]['top_layer']}"] and sp(n)["B<-A top_layer_other_heads"] <= 0.05,
                   (r(sp(n)["B<-A top_layer_top_heads"]), r(sp(n)[f"B<-A layer{S[n]['top_layer']}"]), r(sp(n)["B<-A top_layer_other_heads"]))) for n in M}, "top heads >= 0.85 of layer, others <= 0.05 (top heads, layer, others)")
    show("T5", {n: (S[n]["spaced"]["p_conv last_group"] >= 0.08 and S[n]["spaced"]["p_conv_B"] < 0.001, (r(S[n]["spaced"]["p_conv last_group"]), float(f"{S[n]['spaced']['p_conv_B']:.2g}"))) for n in M}, "P(convention token) >= 0.08 from < 0.001")
    lim = lambda n, v: v >= 0.20 and (v >= 0.55 if n in ("450m", "810m", "1.4b") else True) and (v < 0.45 if n in ("275m", "qwen-0.8B", "qwen-2B") else True)
    show("T6", {n: (lim(n, ti(n)["B<-A last_group"]), r(ti(n)["B<-A last_group"])) for n in M}, "tilde >= 0.20; >= 0.55 in 450M 810M 1.4B; < 0.45 in 275M and Qwen")
    show("T7", {n: (sp(n)["A<-B last_group"] >= 0.40, r(sp(n)["A<-B last_group"])) for n in M}, "reverse >= 0.40")
    others = [sp(n)["B<-A all_but_last"] for n in M if n != "2.7b"]
    show("T8", {n: ((sp(n)["B<-A all_but_last"] <= 0.10) if n != "2.7b" else (sp(n)["B<-A all_but_last"] >= 0.10 and sp(n)["B<-A all_but_last"] > max(others)), r(sp(n)["B<-A all_but_last"])) for n in M}, "all but last <= 0.10, except 2.7B >= 0.10 and the largest")
    show("T9", {n: (S[n]["identity_maxdiff"] < 0.001, (float(f"{S[n]['identity_maxdiff']:.2g}"), r(sp(n)["B<-A identity"]), r(ti(n)["B<-A identity"]))) for n in M}, "identity max difference < 0.001 (max difference, identity share spaced, tilde)")
f29 = "results/r29_summary_confirm.json"
if os.path.exists(f29):
    S = json.load(open(f29)); M = [n for n in N if n in S]; r = lambda x: round(x, 3); g = lambda n, cv, k: S[n][cv][k]["share"]
    show("U1", {n: (g(n, "spaced", "add spaced") >= 0.60, r(g(n, "spaced", "add spaced"))) for n in M}, "add spaced D >= 0.60")
    show("U2", {n: (g(n, "spaced", "add spaced rank4") >= 0.85 * g(n, "spaced", "add spaced") and g(n, "spaced", "add spaced rank1") < g(n, "spaced", "add spaced rank4"),
                   (r(g(n, "spaced", "add spaced rank1")), r(g(n, "spaced", "add spaced rank4")), r(g(n, "spaced", "add spaced")))) for n in M}, "rank 4 >= 0.85 of full, rank 1 < rank 4 (rank1, rank4, full)")
    show("U3", {n: (S[n]["spaced"]["p"]["add spaced"] >= 0.08 and S[n]["spaced"]["p"]["add tilde"] < 0.005 and S[n]["spaced"]["log_p_conv_change"]["add spaced"] >= 2.5 * S[n]["spaced"]["log_p_conv_change"]["add tilde"],
                   (r(S[n]["spaced"]["p"]["add spaced"]), float(f"{S[n]['spaced']['p']['add tilde']:.2g}"), r(S[n]["spaced"]["log_p_conv_change"]["add spaced"]), r(S[n]["spaced"]["log_p_conv_change"]["add tilde"]))) for n in M},
         "P >= 0.08 with spaced D, < 0.005 with tilde D, log rise ratio >= 2.5 (p own, p other, rise own, rise other)")
    show("U4", {n: (g(n, "spaced", "A spaced minus") >= 0.40, r(g(n, "spaced", "A spaced minus"))) for n in M}, "subtracting D removes >= 0.40")
    show("U5", {n: (g(n, "tilde", "add tilde") >= (0.55 if n in ("450m", "810m", "1.4b") else 0.20), r(g(n, "tilde", "add tilde"))) for n in M}, "add tilde D >= 0.20, >= 0.55 in 450M 810M 1.4B")
    show("U6", {n: (S[n]["top_head_half_life"] >= 150, (round(S[n]["top_head_half_life"]), round(S[n].get("top_head_half_life_from64", float("nan"))) if S[n].get("top_head_half_life_from64") else None)) for n in M}, "top head half-life >= 150 tokens (as claimed, and from position 64 on)")
json.dump(out, open("results/r28_29_judgement.json", "w"), indent=1)
