"""Review test 1 (CPU, random tensors). Does passing initial_state for positions K onward equal continuing the recurrence?
Reference = my own token-by-token gated delta rule in float64, written from the maths, not from the kernel code.
Checks, for the Olmicro kernel and the Qwen kernel:
 a. kernel(full) vs reference, outputs and final state, when T is not a multiple of 64
 b. state returned after exactly K tokens (K = 384, 100, 37, 1) vs reference state after K tokens
 c. split run: kernel(suffix, initial_state=S_K) vs full run at positions K.., suffix length 1..7, with K a multiple of 64 or not
 d. right padding of the suffix with arbitrary tokens leaves earlier positions unchanged; states stacked per row go to the right row
"""
import os, sys, ast, torch, torch.nn.functional as F
os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.manual_seed(0); torch.set_num_threads(4)
HERE = "."
src = open(f"{HERE}/bulk/models/olmicro-275m-base/main/modeling_olmicro.py").read(); ns = {"torch": torch, "F": F}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("l2norm", "torch_chunk_gated_delta_rule"): exec(ast.get_source_segment(src, node), ns)
olm = ns["torch_chunk_gated_delta_rule"]
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
qw = Q.torch_chunk_gated_delta_rule
print("qwen kernel object:", qw, getattr(qw, "__wrapped__", None))

def reference(q, k, v, g, beta, S0=None):
    """q,k [B,T,H,dk], v [B,T,H,dv], g,beta [B,T,H]. S_t = e^{g_t} S_{t-1} + k_t beta_t (v_t - k_t^T e^{g_t} S_{t-1}); o_t = q_t^T S_t / sqrt(dk)."""
    q, k, v, g, beta = [x.double() for x in (q, k, v, g, beta)]
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6); k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    B, T, H, dk = k.shape; dv = v.shape[-1]; S = torch.zeros(B, H, dk, dv, dtype=torch.float64) if S0 is None else S0.double().clone(); outs = []; states = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        err = v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S)
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, t], beta[:, t][..., None] * err)
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S) / dk ** 0.5); states.append(S.clone())
    return torch.stack(outs, 1), states

def rnd(B, T, H=4, dk=16, dv=32, neg=True):
    q, k, v = torch.randn(B, T, H, dk), torch.randn(B, T, H, dk), torch.randn(B, T, H, dv)
    g = -torch.rand(B, T, H) * torch.tensor([0.001, 0.01, 0.1, 1.0])[:H]      # slow and fast heads
    beta = torch.rand(B, T, H) * (2.0 if neg else 1.0)
    return q, k, v, g, beta
rel = lambda a, b: float((a.double() - b.double()).abs().max() / b.double().abs().max())
worst = {}
def note(tag, x): worst[tag] = max(worst.get(tag, 0.0), x)
for kname, fn in (("olmicro", olm), ("qwen", qw)):
    for neg in (True, False):
        for K in (384, 100, 37, 1, 64, 383, 385):
            for n in (1, 2, 5, 7, 70):
                B = 3; q, k, v, g, beta = rnd(B, K + n, neg=neg)
                ro, rs = reference(q, k, v, g, beta)
                fo, fs = fn(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
                note(f"{kname} a. full output vs reference", rel(fo, ro)); note(f"{kname} a. full final state vs reference", rel(fs, rs[-1]))
                po, ps = fn(q[:, :K], k[:, :K], v[:, :K], g=g[:, :K], beta=beta[:, :K], initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
                note(f"{kname} b. state after K tokens vs reference" + ("" if K % 64 == 0 else " (K not multiple of 64)"), rel(ps, rs[K - 1]))
                so, _ = fn(q[:, K:], k[:, K:], v[:, K:], g=g[:, K:], beta=beta[:, K:], initial_state=ps, output_final_state=False, use_qk_l2norm_in_kernel=True)
                note(f"{kname} c. split output vs full output", rel(so, fo[:, K:])); note(f"{kname} c. split output vs reference", rel(so, ro[:, K:]))
                # d. change everything after suffix position m (padding with other tokens); earlier positions must not move
                m = max(1, n // 2); q2, k2, v2, g2, b2 = [x.clone() for x in (q, k, v, g, beta)]
                for x, y in zip((q2, k2, v2, g2, b2), rnd(B, K + n, neg=neg)): x[:, K + m:] = y[:, K + m:]
                so2, _ = fn(q2[:, K:], k2[:, K:], v2[:, K:], g=g2[:, K:], beta=b2[:, K:], initial_state=ps, output_final_state=False, use_qk_l2norm_in_kernel=True)
                note(f"{kname} d. suffix positions before the padding, change when padding changes (abs)", float((so2[:, :m] - so[:, :m]).abs().max()))
                # d. row order: permute the stacked states, outputs must follow the permutation
                perm = torch.tensor([2, 0, 1]); sp, _ = fn(q[perm][:, K:], k[perm][:, K:], v[perm][:, K:], g=g[perm][:, K:], beta=beta[perm][:, K:], initial_state=ps[perm], output_final_state=False, use_qk_l2norm_in_kernel=True)
                note(f"{kname} d. permuted rows with permuted states vs original", rel(sp, so[perm]))
                wrong, _ = fn(q[:, K:], k[:, K:], v[:, K:], g=g[:, K:], beta=beta[:, K:], initial_state=ps[perm], output_final_state=False, use_qk_l2norm_in_kernel=True)
                worst[f"{kname} (power) states given to the wrong rows, rel diff, min"] = min(worst.get(f"{kname} (power) states given to the wrong rows, rel diff, min", 9e9), rel(wrong, so))
                zero, _ = fn(q[:, K:], k[:, K:], v[:, K:], g=g[:, K:], beta=beta[:, K:], initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
                worst[f"{kname} (power) no initial state, rel diff, min"] = min(worst.get(f"{kname} (power) no initial state, rel diff, min", 9e9), rel(zero, so))
for k_, v_ in worst.items(): print(f"{v_:10.3e}  {k_}")
