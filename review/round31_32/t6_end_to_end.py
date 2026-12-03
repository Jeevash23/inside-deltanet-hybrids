"""Review test 6 (CPU only, random-weight small Qwen3_5ForCausalLM of the real class, real Qwen tokenizer).
Runs the REAL script (src/r31_groups.py or src/r32_quotes.py, unchanged, rehearse mode, which writes no file) and then checks every saved
row and every free-writing row against an independent route: the model's own cache (prefix run with use_cache, recurrent states of the
chosen layers swapped by hand, then the ending fed through the cache). The table "which condition = which host, donor and layers" below is
written by hand from the prereg text, not taken from the script. A swapped tag, a wrong donor, a missing layer or a wrong read position
would each show as a mismatch. Usage: t6_end_to_end.py <r31|r32> [batch size]"""
import sys, os, runpy, json, re
which = sys.argv[1]; os.environ["R28_BS"] = sys.argv[2] if len(sys.argv) > 2 else "5"
sys.path.insert(0, "review/round28_29"); import rv28
import torch, torch.nn.functional as F, r29_common
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
assert not torch.cuda.is_available()
NG = 4
def tiny_qwen(name, rev="main", eager=False):
    torch.manual_seed(0); p = "bulk/models/Qwen3.5-0.8B-Base"; cfg = AutoConfig.from_pretrained(p).text_config
    cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 3 * NG; cfg.layer_types = (["linear_attention"] * 2 + ["full_attention"]) * NG
    cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16; cfg.linear_num_key_heads = 4; cfg.linear_num_value_heads = 4
    m = Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        for i, t in enumerate(cfg.layer_types):
            if t == "linear_attention": m.model.layers[i].linear_attn.A_log.uniform_(-6.0, -1.0)     # slow decay, so that the state matters
        for n_, p_ in m.named_parameters():                                                          # large random weights: a default-initialised model barely reacts to the state,
            if p_.dim() >= 2: p_.normal_(0, 0.15)                                                    # which would leave the test without power (first run: all conditions wrote the same tokens)
    m = m.float().eval(); types = list(cfg.layer_types)
    return AutoTokenizer.from_pretrained(p), m, dict(types=types, gdn=[i for i, t in enumerate(types) if t != "full_attention"], dtype=torch.float32)
r29_common.load_any = tiny_qwen
sys.argv = ["script", "qwen-tiny", "rehearse"]
ns = runpy.run_path("src/r31_groups.py" if which == "r31" else "src/r32_quotes.py", run_name="__main__")
print("\n================ independent check ================")
X, rows, gen, m, tok = ns["X"], ns["rows"], ns["gen"], ns["X"].m, ns["X"].tok
K = 384; enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
P = json.load(open("bulk/data/r25_texts.json"))["fiction_new"][:6]
types = m.config.layer_types; groups = [[3 * g, 3 * g + 1] for g in range(NG)]; ALL = [i for g in groups for i in g]
assert [i for i, t in enumerate(types) if t == "linear_attention"] == ALL
from r25_wikify import wikify
straight = lambda s: s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
if which == "r31":
    conv, plain = wikify, (lambda s: s); CUT = ns["CUT"]; seed = enc(" The")
    LS = {"last1": groups[-1], "last2": groups[-2] + groups[-1], "last3": groups[-3] + groups[-2] + groups[-1], "second_last": groups[-2], "first_group": groups[0], "all_gdn": ALL, "all_but_last2": groups[0] + groups[1]}
    ENDS = [(" However", " ,", ","), (" Nobody came", " .", ".")]
    # cond -> (host form, donor passage (self/other), donor form, layers)
    COND = {f"B<-A {k}": ("plain", "self", "conv", v) for k, v in LS.items()}
    COND.update({"B<-A identity": ("plain", "self", "conv", []), "B<-cross last2": ("plain", "other", "conv", LS["last2"]), "B<-cross all_gdn": ("plain", "other", "conv", ALL),
                 "B<-cross_plain last2": ("plain", "other", "plain", LS["last2"]), "B<-cross_plain all_gdn": ("plain", "other", "plain", ALL),
                 "A<-B last1": ("conv", "self", "plain", LS["last1"]), "A<-B last2": ("conv", "self", "plain", LS["last2"]), "A<-B all_gdn": ("conv", "self", "plain", ALL)})
else:
    conv, plain = (lambda s: s), straight; CUT = ns["CUT"]; seed = enc(" He said,")
    LS = {"last_group": groups[-1], "last2": groups[-2] + groups[-1], "first_group": groups[0], "all_gdn": ALL}
    ENDS = [(" He said,", " “", ' "'), (" He didn", "’t", "'t")]
    COND = {f"B<-A {k}": ("plain", "self", "conv", v) for k, v in LS.items()}
    COND.update({"B<-A identity": ("plain", "self", "conv", []), "B<-cross last_group": ("plain", "other", "conv", LS["last_group"]), "B<-cross all_gdn": ("plain", "other", "conv", ALL),
                 "B<-cross_straight last_group": ("plain", "other", "plain", LS["last_group"]), "B<-cross_straight all_gdn": ("plain", "other", "plain", ALL),
                 "A<-B last_group": ("conv", "self", "plain", LS["last_group"]), "A<-B last2": ("conv", "self", "plain", LS["last2"]), "A<-B all_gdn": ("conv", "self", "plain", ALL),
                 "A<-cross_straight last_group": ("conv", "other", "plain", LS["last_group"])})
COND["A"] = ("conv", "self", "conv", []); COND["B"] = ("plain", "self", "plain", [])
FORM = {"conv": conv, "plain": plain}
pre = lambda pi, form: enc(FORM[form](P[pi][:CUT[pi]]))[-K:]
_state = {}
def state(pi, form):
    if (pi, form) not in _state:
        with torch.no_grad(): c = m.model(torch.tensor([pre(pi, form)]), use_cache=True).past_key_values
        _state[pi, form] = {i: c.layers[i].recurrent_states[0].clone() for i in ALL}
    return _state[pi, form]
def ref(pi, pj, cn, c_ids):
    host, who, dform, layers = COND[cn]; donor = state(pi if who == "self" else pj, dform)
    with torch.no_grad():
        cache = m.model(torch.tensor([pre(pi, host)]), use_cache=True).past_key_values
        for i in layers: cache.layers[i].recurrent_states[0] = donor[i].clone()
        h = m.model(torch.tensor([c_ids]), past_key_values=cache, use_cache=True).last_hidden_state[0, -1]
    return F.log_softmax(m.lm_head(h).float(), -1)
script_conds = [k for k in rows[0] if k in COND]; missing = [k for k in rows[0] if k.startswith(("A<-", "B<-")) and k not in COND]
print("conditions in the script's rows:", len(script_conds), "| not in my table:", missing, "| in my table but not in rows:", [k for k in COND if k not in rows[0]])
worst = 0.0; worst_at = None; moved = {}
for r in rows:
    ct, tc, to = ENDS[r["end"]]; C = enc(ct); refs = {}
    for cn in script_conds:
        lp = ref(r["passage"], r["partner"], cn, C); refs[cn] = float(lp[enc(tc)[0]] - lp[enc(to)[0]]); d = abs(refs[cn] - r[cn])
        dp = abs(float(lp[enc(tc)[0]].exp()) - r["p | " + cn]) / max(r["p | " + cn], 1e-30)
        if d > worst: worst, worst_at = d, (r["passage"], r["end"], cn)
        assert dp < 1e-2, (cn, dp)
    for cn in script_conds: moved.setdefault(cn, []).append(abs(refs[cn] - refs["B"]))
print(f"main rows: {len(rows)} rows x {len(script_conds)} conditions, largest |script - cache route| in the margin = {worst:.2e} at {worst_at}")
# power: how far apart are the conditions from each other? (smallest distance between two different conditions' reference margins, per row)
import itertools
close = []
for r in rows:
    ct, tc, to = ENDS[r["end"]]; C = enc(ct); v = {cn: r[cn] for cn in script_conds}
    for a, b in itertools.combinations(script_conds, 2):
        if abs(v[a] - v[b]) < 1e-3: close.append((r["passage"], r["end"], a, b))
from collections import Counter
cc = Counter((a, b) for _, _, a, b in close)
print("power: pairs of conditions with the same margin (within 1e-3) in EVERY row, so this test cannot tell them apart:", sorted(k for k, v in cc.items() if v == len(rows)))
print("       pairs equal in some rows only:", {k: v for k, v in cc.items() if v < len(rows)}, "of", len(rows), "rows")
print("       identity_maxdiff reported by the script:", max(r["identity_maxdiff"] for r in rows))
# free writing
bad = 0
for g in gen:
    ids = []
    for s in range(len(g["gen"])):
        ids.append(int(ref(g["passage"], g["partner"], g["cond"], seed + ids).argmax()))
    same = ids == g["gen"]; bad += not same
    if not same: print("   WRITING MISMATCH", g["passage"], g["cond"], g["gen"], ids)
print(f"free writing: {len(gen)} rows of {len(gen[0]['gen'])} tokens, mismatching rows vs cache-route greedy: {bad}; conditions {sorted({g['cond'] for g in gen})}; passages {sorted({g['passage'] for g in gen})}")
txt = {}
for g in gen: txt.setdefault(g["passage"], {})[g["cond"]] = tuple(g["gen"])
print("power: distinct token sequences among the conditions, per passage:", {p: len(set(v.values())) for p, v in txt.items()}, "of", len(next(iter(txt.values()))))
