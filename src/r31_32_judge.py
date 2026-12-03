"""Judges the claims W1 to W6 and Q1 to Q8 of prereg/round31_32_closing.md from the confirmation files. Writes results/r31_32_judgement.json."""
import json
MODELS = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]; out = {}
S = json.load(open("results/r31_groups_2.7b_confirm.json"))["summary"]; sh, w, p = S["share"], S["writing"], S["p_conv"]
out["W1"] = {"pass": sh["B<-A last2"]["share"] >= 0.70 and sh["B<-A last2"]["lo"] > sh["B<-A last1"]["hi"], "last2": sh["B<-A last2"]["share"], "last2_lo": sh["B<-A last2"]["lo"], "last1": sh["B<-A last1"]["share"], "last1_hi": sh["B<-A last1"]["hi"]}
out["W2"] = {"pass": sh["B<-A last2"]["share"] >= 0.90 * sh["B<-A all_gdn"]["share"], "last2": sh["B<-A last2"]["share"], "all_gdn": sh["B<-A all_gdn"]["share"]}
out["W3"] = {"pass": sh["B<-cross last2"]["share"] >= 0.65 and abs(sh["B<-cross_plain last2"]["share"]) <= 0.05 and abs(sh["B<-A all_but_last2"]["share"]) <= 0.05,
             "cross": sh["B<-cross last2"]["share"], "cross_plain": sh["B<-cross_plain last2"]["share"], "all_but_last2": sh["B<-A all_but_last2"]["share"]}
out["W4"] = {"pass": p["B<-A last2"] >= 0.10, "p_last2": p["B<-A last2"], "p_A": p["A"], "p_B": p["B"]}
ms = lambda c: w[c]["passages_mostly_spaced"]; mo = lambda c: w[c]["passages_mostly_ordinary"]
out["W5"] = {"pass": ms("B<-A last2") >= 8 and ms("B<-cross last2") >= 8 and ms("B<-cross_plain all_gdn") <= 1 and ms("B<-A last1") <= 3,
             "mostly_spaced": {c: ms(c) for c in w}, "marks": {c: [w[c]["spaced"], w[c]["ordinary"]] for c in w}, "passages": w["A"]["passages"]}
out["W6"] = {"pass": sh["A<-B last2"]["share"] >= 0.60 and mo("A<-B last2") >= 10, "share": sh["A<-B last2"]["share"], "mostly_ordinary": mo("A<-B last2")}
R = {m: json.load(open(f"results/r32_quotes_{m}_confirm.json"))["summary"] for m in MODELS}
def each(f): v = {m: f(R[m]) for m in MODELS}; return {"pass": all(x[0] for x in v.values()), "n_pass": sum(x[0] for x in v.values()), "pass_by_model": {m: bool(x[0]) for m, x in v.items()}, "by_model": {m: x[1] for m, x in v.items()}}
g = lambda s, cn, kind="all": s[kind]["share"][cn]["share"]
out["Q1"] = each(lambda s: (g(s, "B<-A last_group") >= 0.65 and sum(x > 0.5 for x in s["all"]["share"]["B<-A last_group"]["per_passage"]) >= 0.8 * s["n_passages"],
                            [g(s, "B<-A last_group"), sum(x > 0.5 for x in s["all"]["share"]["B<-A last_group"]["per_passage"]), s["n_passages"]]))
out["Q2"] = each(lambda s: (g(s, "B<-cross last_group") >= 0.65, g(s, "B<-cross last_group")))
out["Q3"] = each(lambda s: (abs(g(s, "B<-cross_straight last_group")) <= 0.06 and abs(g(s, "B<-A first_group")) <= 0.03, [g(s, "B<-cross_straight last_group"), g(s, "B<-A first_group")]))
out["Q4"] = each(lambda s: (s["all"]["p_curly"]["B<-A last_group"] >= 0.6 * s["all"]["p_curly"]["A"], [s["all"]["p_curly"]["B<-A last_group"], s["all"]["p_curly"]["A"], s["all"]["p_curly"]["B"]]))
out["Q5"] = each(lambda s: (g(s, "A<-B last_group") >= 0.65, g(s, "A<-B last_group")))
out["Q6"] = each(lambda s: (g(s, "B<-A last_group", "open") >= 0.60 and g(s, "B<-A last_group", "apos") >= 0.60, [g(s, "B<-A last_group", "open"), g(s, "B<-A last_group", "apos")]))
def q7(s):
    w = s["writing"]; t = w["B<-A last_group"]; ok = t["curly"] >= 5 * t["straight"] and t["curly"] > 0 and t["passages_mostly_straight"] <= 1
    ok = ok and w["B<-cross_straight last_group"]["passages_mostly_curly"] == 0 and w["A<-B last_group"]["passages_mostly_curly"] == 0
    return ok, {c: [w[c]["curly"], w[c]["straight"], w[c]["passages_mostly_curly"], w[c]["passages_mostly_straight"]] for c in w}
out["Q7"] = each(q7)
out["Q8"] = {"pass": out["Q1"]["pass_by_model"]["2.7b"] and not (sh["B<-A last1"]["hi"] >= sh["B<-A last2"]["lo"]),   # both halves of Q1 (rule fixed after the review, before the confirmation was read)
             "quotes_last_group_2.7b": out["Q1"]["by_model"]["2.7b"][0], "spaced_last_group_2.7b": sh["B<-A last1"]["share"]}
out["identity_maxdiff"] = {"r31 2.7b": S["identity_maxdiff"], **{m: R[m]["identity_maxdiff"] for m in MODELS}}
out["identity_share"] = {"r31 2.7b": sh["B<-A identity"]["share"], **{m: g(R[m], "B<-A identity") for m in MODELS}}
json.dump(out, open("results/r31_32_judgement.json", "w"), indent=1)
rnd = lambda x: [rnd(y) for y in x] if isinstance(x, list) else ({k: rnd(v) for k, v in x.items()} if isinstance(x, dict) else (round(x, 3) if isinstance(x, float) else x))
for k, v in out.items():
    if k.startswith(("W", "Q")): print(k, "HELD" if v["pass"] else "FAILED", (f"in {v['n_pass']} of 7" if "n_pass" in v else ""), json.dumps(rnd({a: b for a, b in v.items() if a not in ("pass", "n_pass")}))[:2400])
print("identity max diff", rnd(out["identity_maxdiff"])); print("identity share", rnd(out["identity_share"]))
