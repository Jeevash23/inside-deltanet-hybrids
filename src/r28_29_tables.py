"""Prints the round 28 and 29 tables as markdown rows. Usage: r28_29_tables.py <explore|confirm>"""
import json, os, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); mode = sys.argv[1]
N = ["275m", "450m", "810m", "1.4b", "2.7b", "qwen-0.8B", "qwen-2B"]; L = {"275m": "275M", "450m": "450M", "810m": "810M", "1.4b": "1.4B", "2.7b": "2.7B", "qwen-0.8B": "Qwen 0.8B", "qwen-2B": "Qwen 2B"}
f = f"results/r28_summary_{mode}.json"
if os.path.exists(f):
    d = json.load(open(f)); print("R28 spaced: model | margin plain / spaced | last group (CI) | other novel | other novel plain | first group | all but last | all DeltaNet | reverse | top heads / top layer | P plain -> transplant (spaced run)")
    for n in [n for n in N if n in d]:
        s = d[n]["spaced"]; sh = s["share"]; ci = s["ci"]["B<-A last_group"]
        print(f"| {L[n]} | {s['margin_B']:.1f} / {s['margin_A']:.1f} | {sh['B<-A last_group']:.2f} ({ci[0]:.2f} to {ci[1]:.2f}) | {sh['B<-A cross last_group']:.2f} | {sh['B<-A cross_plain last_group']:.2f} | {sh['B<-A first_group']:.2f} | {sh['B<-A all_but_last']:.2f} | {sh['B<-A all_gdn']:.2f} | {sh['A<-B last_group']:.2f} | {sh['B<-A top_layer_top_heads']:.2f} / {sh['B<-A layer%d' % d[n]['top_layer']]:.2f} | {s['p_conv_B']:.5f} → {s['p_conv last_group']:.2f} ({s['p_conv_A']:.2f}) |".replace("-0.00", "0.00").replace("-", "−"))
    print("R28 tilde: model | margin plain / tilde | last group | other novel | other novel plain | first group | all DeltaNet | P after transplant (tilde run)")
    for n in [n for n in N if n in d]:
        s = d[n]["tilde"]; sh = s["share"]
        print(f"| {L[n]} | {s['margin_B']:.1f} / {s['margin_A']:.1f} | {sh['B<-A last_group']:.2f} | {sh['B<-A cross last_group']:.2f} | {sh['B<-A cross_plain last_group']:.2f} | {sh['B<-A first_group']:.2f} | {sh['B<-A all_gdn']:.2f} | {s['p_conv last_group']:.4f} ({s['p_conv_A']:.2f}) |".replace("-0.00", "0.00").replace("-", "−"))
    print("per-kind shares, last group (comma / stop):", {L[n]: (round(d[n]["spaced"]["share_comma"]["B<-A last_group"], 2), round(d[n]["spaced"]["share_stop"]["B<-A last_group"], 2)) for n in N if n in d})
f = f"results/r29_summary_{mode}.json"
if os.path.exists(f):
    e = json.load(open(f)); print("R29: model | add spaced D (CI) | rank 1 / 4 / 8 | subtract | P with spaced D / tilde D | log rise spaced D / tilde D | add tilde D | P(~) with tilde D | half-life, as claimed / from 64")
    for n in [n for n in N if n in e]:
        s = e[n]["spaced"]; t = e[n]["tilde"]; g = lambda c, k: c[k]["share"]; ci = s["add spaced"]["ci"]; h64 = e[n].get("top_head_half_life_from64")
        print(f"| {L[n]} | {g(s, 'add spaced'):.2f} ({ci[0]:.2f} to {ci[1]:.2f}) | {g(s, 'add spaced rank1'):.2f} / {g(s, 'add spaced rank4'):.2f} / {g(s, 'add spaced rank8'):.2f} | {g(s, 'A spaced minus'):.2f} | {s['p']['add spaced']:.2f} / {s['p']['add tilde']:.5f} | {s['log_p_conv_change']['add spaced']:.1f} / {s['log_p_conv_change']['add tilde']:.1f} | {g(t, 'add tilde'):.2f} | {t['p']['add tilde']:.4f} | {e[n]['top_head_half_life']:.0f} / {('%.0f' % h64) if h64 else 'n/a'} (rank {e[n]['top_head_half_life_rank']} of {len(e[n]['half_lives_top_layer'])}) |")
