"""Helpers for the round 20/21 review. Nothing here imports the scripts under review."""
import os, sys, importlib, torch
HERE = "."

def olmicro_module():
    """The modeling_olmicro module exactly as transformers loads it with trust_remote_code (no weights)."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cls = get_class_from_dynamic_module("modeling_olmicro.OlmicroForCausalLM", os.path.join(HERE, "bulk/models/olmicro-275m-base/main"))
    return sys.modules[cls.__module__], cls

def qwen_module():
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    return Q

def ref_recurrence(q, k, v, g, beta, extra=0.0, l2=True, dtype=torch.float64):
    """Plain token-by-token gated delta rule, written from the paper's recurrence, not from the model code.
    Shapes [B, T, H, D]; g, beta [B, T, H].  S_t = exp(g_t - extra) * S_{t-1};  S_t += k_t (v_t - S_t^T k_t) beta_t;  o_t = S_t^T q_t / sqrt(dk)."""
    q, k, v, g, beta = [x.to(dtype) for x in (q, k, v, g, beta)]
    if l2:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6); k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    B, T, H, dk = k.shape; dv = v.shape[-1]
    S = torch.zeros(B, H, dk, dv, dtype=dtype); out = torch.zeros(B, T, H, dv, dtype=dtype)
    for t in range(T):
        S = S * torch.exp(g[:, t] - extra)[..., None, None]
        pred = torch.einsum("bhkv,bhk->bhv", S, k[:, t])
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, t], (v[:, t] - pred) * beta[:, t, :, None])
        out[:, t] = torch.einsum("bhkv,bhk->bhv", S, q[:, t]) / dk ** 0.5
    return out

def own_token_only(q, k, v, beta, dtype=torch.float64):
    """What is left if nothing is carried: o_t = (q_t . k_t) beta_t v_t / sqrt(dk), with q, k l2-normalised."""
    q, k, v, beta = [x.to(dtype) for x in (q, k, v, beta)]
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6); k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    return (q * k).sum(-1, keepdim=True) * beta[..., None] * v / k.shape[-1] ** 0.5

def tiny_model(family, dtype, seed=0):
    """Small random-weight model of the real class on CPU, for path/dtype mechanics only. Returns m, info (same keys as load_any)."""
    from transformers import AutoConfig
    torch.manual_seed(seed)
    if family == "qwen":
        from transformers import Qwen3_5ForCausalLM
        cfg = AutoConfig.from_pretrained(os.path.join(HERE, "bulk/models/Qwen3.5-0.8B-Base")).text_config
        cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 8; cfg.layer_types = ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]
        cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16; cfg.linear_num_key_heads = 4; cfg.linear_num_value_heads = 4; cfg.vocab_size = 500
        m = Qwen3_5ForCausalLM(cfg)
    else:
        _, cls = olmicro_module()
        cfg = AutoConfig.from_pretrained(os.path.join(HERE, "bulk/models/olmicro-275m-base/main"), trust_remote_code=True)
        cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 6; cfg.layer_types = ["linear_attention"] * 2 + ["full_attention"] + ["linear_attention"] * 2 + ["full_attention"]
        cfg.num_attention_heads = 4; cfg.num_key_value_heads = 4; cfg.head_dim = 16; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16; cfg.linear_num_key_heads = 4; cfg.linear_num_value_heads = 4
        cfg.vocab_size = 500; cfg.pad_token_id = 0; cfg.eos_token_id = 1
        m = cls(cfg)
    m = m.to(dtype).eval(); types = list(cfg.layer_types)
    gdn = [i for i, t in enumerate(types) if t != "full_attention"]
    return m, dict(types=types, gdn=gdn, dtype=dtype)
