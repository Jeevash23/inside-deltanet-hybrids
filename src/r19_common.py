"""Loading and lesion helpers shared by the round 19 pilots."""
import sys, os, json, random, torch, torch.nn.functional as F
sys.path.insert(0, "src"); from common import HERE
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

def load_any(name, rev="main", eager=False):
    """name = olmicro size ('275m', ...) or 'qwen-0.8B' / 'qwen-2B'. Returns tok, model, info dict."""
    if name.startswith("qwen"):
        size = name.split("-")[1]; p = f"bulk/models/Qwen3.5-{size}-Base"; cfg = AutoConfig.from_pretrained(p).text_config
        dtype = torch.float32 if size == "0.8B" else torch.bfloat16
        kw = dict(attn_implementation="eager") if eager else {}
        m = Qwen3_5ForCausalLM.from_pretrained(p, config=cfg, dtype=dtype, device_map="cuda", key_mapping={r"^model\.language_model\.": "model."}, **kw).eval()
        tok = AutoTokenizer.from_pretrained(p); kd = cfg.linear_key_head_dim * cfg.linear_num_key_heads
        convs = lambda i: [(m.model.layers[i].linear_attn.conv1d.weight, slice(None))]
        types = list(cfg.layer_types)
    else:
        dtype = torch.float32 if name in ("275m", "450m") else torch.bfloat16
        m = AutoModelForCausalLM.from_pretrained(f"bulk/models/olmicro-{name}-base/{rev}", trust_remote_code=True, dtype=dtype, device_map="cuda").eval()
        tok = AutoTokenizer.from_pretrained(f"bulk/models/olmicro-{name}-base/main", trust_remote_code=True)
        convs = lambda i: [(getattr(m.model.layers[i].linear_attn, f"{c}_conv1d").weight, slice(None)) for c in "qkv"]
        types = list(m.config.layer_types)
    gdn = [i for i, t in enumerate(types) if t != "full_attention"]; att = [i for i, t in enumerate(types) if t == "full_attention"]
    return tok, m, dict(types=types, gdn=gdn, att=att, convs=convs, dtype=dtype)

def tok_losses(m, ids, chunk=256):
    """[B, T-1] loss for predicting token t+1, no cache (safe when layers are reordered)."""
    h = m.model(ids, use_cache=False).last_hidden_state; rows = []
    for b in range(h.shape[0]):
        out = []
        for s in range(0, h.shape[1] - 1, chunk):
            e = min(s + chunk, h.shape[1] - 1)
            out.append(F.cross_entropy(m.lm_head(h[b, s:e]).float(), ids[b, s + 1:e + 1], reduction="none"))
        rows.append(torch.cat(out))
    return torch.stack(rows)

def explore_articles():
    text = open(os.path.join(HERE, "bulk", "data", "wikitext103_test.txt")).read()
    arts = [a for a in text.split("\n = ") if len(a) > 2000]
    rng = random.Random(1201); idx = list(range(len(arts))); rng.shuffle(idx)
    return [arts[j] for j in idx[:len(idx) // 2]]

def windows(tok, T, n):
    out = []
    for a in explore_articles():
        ids = tok(a)["input_ids"][:T]
        if len(ids) == T: out.append(ids)
        if len(out) == n: break
    return torch.tensor(out, device="cuda")

class NoMemory:
    def __init__(self, m, layers): self.m, self.layers, self.keep = m, layers, {}
    def __enter__(self):
        with torch.no_grad():
            for i in self.layers: la = self.m.model.layers[i].linear_attn; self.keep[i] = la.A_log.detach().clone(); la.A_log.fill_(20.0)
    def __exit__(self, *a):
        with torch.no_grad():
            for i, k in self.keep.items(): self.m.model.layers[i].linear_attn.A_log.copy_(k)

class NoConvHistory:
    def __init__(self, info, layers): self.info, self.layers, self.keep = info, layers, []
    def __enter__(self):
        with torch.no_grad():
            for i in self.layers:
                for w, sl in self.info["convs"](i): self.keep.append((w, w.detach().clone())); w[sl, :, :3] = 0
    def __exit__(self, *a):
        with torch.no_grad():
            for w, k in reversed(self.keep): w.copy_(k)
