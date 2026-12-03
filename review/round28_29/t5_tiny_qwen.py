"""Review test 5 (CPU, random-weight small Qwen3_5ForCausalLM of the real class). The Qwen branch of the wrapper replaces a module-global
kernel and learns the layer index from forward pre-hooks. Checks: capture() returns one state per DeltaNet layer under the right index,
identity holds, and a transplant through batch() equals the model's own cached continuation with the recurrent state of that layer swapped.
A wrong layer index, a hook that never fires or a kernel that is not replaced would each show here. Usage: t5_tiny_qwen.py <f32|bf16>"""
import sys, os, copy
sys.path.insert(0, "review/round28_29"); import rv28
import torch, torch.nn.functional as F, r29_common
from r29_common import K
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
dtype = torch.bfloat16 if sys.argv[1] == "bf16" else torch.float32
def tiny_qwen(name, rev="main", eager=False):
    torch.manual_seed(0); p = "bulk/models/Qwen3.5-0.8B-Base"; cfg = AutoConfig.from_pretrained(p).text_config
    cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 8; cfg.layer_types = ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]
    cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16; cfg.linear_num_key_heads = 4; cfg.linear_num_value_heads = 4; cfg.vocab_size = 500
    m = Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        for i, t in enumerate(cfg.layer_types):
            if t == "linear_attention": m.model.layers[i].linear_attn.A_log.uniform_(-6.0, -1.0)     # slow decay, so that the state matters
    m = m.to(dtype).eval(); types = list(cfg.layer_types)
    return AutoTokenizer.from_pretrained(p), m, dict(types=types, gdn=[i for i, t in enumerate(types) if t != "full_attention"], dtype=dtype)
r29_common.load_any = tiny_qwen
X = r29_common.setup("qwen-tiny"); m = X.m; GDN, last, first = X.GDN, X.last, X.first; print("dtype", dtype, "GDN", GDN, "last", last, "first", first)
g = torch.Generator().manual_seed(1); rnd = lambda n: torch.randint(2, 500, (n,), generator=g).tolist()
pa, pb, pc = rnd(K), rnd(K), rnd(K); Cs = [rnd(1), rnd(4), rnd(3)]
SA, SB, SC = X.capture(pa), X.capture(pb), X.capture(pc); print("capture keys", sorted(SA), "state dtype", SA[last[0]].dtype, tuple(SA[last[0]].shape))
assert sorted(SA) == GDN
md = lambda a, b: float((a - b).abs().max())
def direct(ids):
    with torch.no_grad(): h = m.model(torch.tensor([ids]), use_cache=False).last_hidden_state[0, -1]; return F.log_softmax(m.lm_head(h).float(), -1)
def cached(prefix_ids, c_ids, swap):
    with torch.no_grad():
        cache = m.model(torch.tensor([prefix_ids]), use_cache=True).past_key_values
        for i, st in swap.items(): cache.layers[i].recurrent_states[0] = st.clone().to(cache.layers[i].recurrent_states[0].dtype)
        h = m.model(torch.tensor([c_ids]), past_key_values=cache, use_cache=True).last_hidden_state[0, -1]; return F.log_softmax(m.lm_head(h).float(), -1)
with torch.no_grad(): cache = m.model(torch.tensor([pb]), use_cache=True).past_key_values
print("cache state vs capture(), per layer (relative):", [f"{md(cache.layers[i].recurrent_states[0].float(), SB[i].float()) / float(SB[i].abs().max()):.1e}" for i in GDN])
unp = X.batch([(pb, c, SB, None) for c in Cs] + [(pa, c, SA, None) for c in Cs])
print("unpatched batch() vs single-row unpadded forward:", [f"{md(unp[e], direct(pb + c)):.1e}" for e, c in enumerate(Cs)])
specs = {"identity": {}, "last_group": {i: SA[i] for i in last}, "first_group": {i: SA[i] for i in first}, "all_gdn": {i: SA[i] for i in GDN}}
for i in GDN: specs[f"layer{i}"] = {i: SA[i]}
o = X.batch([(pb, c, SB, sp) for sp in specs.values() for c in Cs] + [(pb, Cs[0], SB, {last[0]: SC[last[0]]}), (pa, Cs[1], SA, {first[1]: SB[first[1]]}), (pc, Cs[2], SC, {})]); n = len(Cs)
for sn, (name, sp) in enumerate(specs.items()):
    print(f"{name:12s} batch() vs cache route {[f'{md(o[sn * n + e], cached(pb, c, sp)):.1e}' for e, c in enumerate(Cs)]} | moved from plain B by {[f'{md(o[sn * n + e], unp[e]):.1e}' for e in range(n)]}")
b = len(specs) * n
print("mixed rows in one batch (different prefixes, layers, endings) vs cache route:", f"{md(o[b], cached(pb, Cs[0], {last[0]: SC[last[0]]})):.1e}", f"{md(o[b + 1], cached(pa, Cs[1], {first[1]: SB[first[1]]})):.1e}", f"{md(o[b + 2], cached(pc, Cs[2], {})):.1e}")
# power: the same transplant with the state put under a neighbouring layer index must differ from the cache route
wrong = X.batch([(pb, Cs[1], SB, {last[1]: SA[last[0]]})])[0]; print("power: state of layer", last[0], "given to layer", last[1], "vs right cache route:", f"{md(wrong, cached(pb, Cs[1], {last[0]: SA[last[0]]})):.1e}")
