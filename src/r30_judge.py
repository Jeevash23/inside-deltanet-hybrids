"""Judges claims V1 to V7 of round 30 from the confirmation files, as written in prereg/round28_29_transplant.md, and prints the table."""
import json, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]; L = {"275m": "275M", "450m": "450M", "810m": "810M", "1.4b": "1.4B", "2.7b": "2.7B", "qwen-0.8B": "Qwen 0.8B", "qwen-2B": "Qwen 2B"}
S = {n: json.load(open(f"results/r30_generate_{n}_confirm.json"))["summary"]["cond"] for n in N if os.path.exists(f"results/r30_generate_{n}_confirm.json")}
OL = ["275m", "450m", "810m", "1.4b"]; QW = ["qwen-0.8B", "qwen-2B"]; six = OL + QW; out = {}; sh = lambda n, c: S[n][c]["share_spaced"]; r = lambda x: round(x, 2)
def show(tag, per, text):
    ok = [n for n, v in per.items() if v[0]]; out[tag] = {"holds_in": ok, "n": len(per), "values": {n: v[1] for n, v in per.items()}}
    print(f"{tag}: {len(ok)} of {len(per)}  {text}\n    " + "  ".join(f"{n}={'Y' if v[0] else 'N'}:{v[1]}" for n, v in per.items()))
M = [n for n in N if n in S]
show("V1", {n: (sh(n, "B") <= 0.05 and sh(n, "A") >= 0.90, (r(sh(n, "B")), r(sh(n, "A")))) for n in M}, "plain <= 0.05 and spaced >= 0.90")
maj = lambda n, c: S[n][c]["passages_mostly_spaced"] > 0.5 * S[n][c]["passages_with_punct"]
show("V2", {n: (sh(n, "B<-A last_group") >= (0.85 if n in OL else 0.55) and maj(n, "B<-A last_group"), (r(sh(n, "B<-A last_group")), f"{S[n]['B<-A last_group']['passages_mostly_spaced']} of {S[n]['B<-A last_group']['passages_with_punct']}")) for n in M if n in six}, "transplant >= 0.85 (Olmicro to 1.4B), >= 0.55 (Qwen), majority of passages")
show("V3", {n: (sh(n, "B<-cross_plain last_group") <= 0.05, r(sh(n, "B<-cross_plain last_group"))) for n in M}, "control <= 0.05")
show("V4", {n: (sh(n, "B<-cross last_group") >= (0.50 if n in OL else 0.30), r(sh(n, "B<-cross last_group"))) for n in M if n in six}, "other novel >= 0.50 (Olmicro to 1.4B), >= 0.30 (Qwen)")
show("V5", {n: (sh(n, "A<-B last_group") <= 0.15, r(sh(n, "A<-B last_group"))) for n in M}, "reverse <= 0.15")
show("V6", {n: (sh(n, "B<-A last_group") <= 0.20, r(sh(n, "B<-A last_group"))) for n in M if n == "2.7b"}, "2.7B transplant <= 0.20")
show("V7", {n: (sh(n, "B+D last_group") >= (0.60 if n in OL else 0.40) and sh(n, "A-D last_group") <= 0.30, (r(sh(n, "B+D last_group")), r(sh(n, "A-D last_group")))) for n in M if n in six}, "add D >= 0.60 / 0.40, subtract D <= 0.30")
print("| Model | Spaced run | Plain run | Transplant | From another novel | Other novel's plain state | Reverse | Plain + D | Spaced − D |")
for n in M:
    c = S[n]; f = lambda k, p=True: f"{c[k]['spaced']} / {c[k]['ordinary']}" + (f" ({c[k]['passages_mostly_spaced']} of {c[k]['passages_with_punct']})" if p else "")
    print(f"| {L[n]} | {f('A', False)} | {f('B', False)} | {f('B<-A last_group')} | {f('B<-cross last_group')} | {f('B<-cross_plain last_group', False)} | {f('A<-B last_group', False)} | {f('B+D last_group')} | {f('A-D last_group', False)} |")
json.dump(out, open("results/r30_judgement.json", "w"), indent=1)
