"""Item 1. Direct tests of the chunked delta-rule functions (Olmicro's and Qwen's), CPU, tiny random inputs.
A. chunk(g) == my recurrence.  B. chunk(g - c) == my recurrence with an extra exp(-c) per token.
C. response of token t to a value written at token s: ratio shifted/unshifted == 2^(-(t-s)/h), incl. t == s and across chunk edges.
D. keys/beta/own write/own read untouched: output at t from own write is identical.  E. wrapper from r20 gives the same as explicit shift."""
import sys, math, torch
sys.path.insert(0, "review/round20_21"); from rv import *
torch.manual_seed(0)
OM, _ = olmicro_module(); Q = qwen_module()
print("olmicro module file:", OM.__file__)
fns = {"olmicro": OM.torch_chunk_gated_delta_rule, "qwen": Q.torch_chunk_gated_delta_rule}
import inspect
print("olmicro and qwen chunk source identical:", inspect.getsource(OM.torch_chunk_gated_delta_rule).split("def ", 1)[1] == inspect.getsource(Q.torch_chunk_gated_delta_rule).split("def ", 1)[1].replace("", ""))
B, H, dk, dv = 2, 3, 8, 6
def rand(T, gscale=0.05, neg=False):
    q = torch.randn(B, T, H, dk); k = torch.randn(B, T, H, dk); v = torch.randn(B, T, H, dv)
    g = -gscale * torch.rand(B, T, H); beta = torch.rand(B, T, H) * (2.0 if neg else 1.0)
    return q, k, v, g, beta
for fam, fn in fns.items():
    for T in (200, 192, 64, 5):
        for neg in (False, True):
            q, k, v, g, beta = rand(T, neg=neg)
            o, _ = fn(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
            r = ref_recurrence(q, k, v, g, beta)
            errA = (o.double() - r).abs().max().item()
            worst = 0.0
            for h in (1, 2, 4, 64, 512):
                c = math.log(2) / h
                o2, _ = fn(q, k, v, g=g - c, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
                r2 = ref_recurrence(q, k, v, g, beta, extra=c)
                worst = max(worst, (o2.double() - r2).abs().max().item())
            print(f"[A,B] {fam} T={T} beta<=2:{neg}  chunk vs recurrence max|diff| = {errA:.2e}; with shift (h=1..512) = {worst:.2e}; out scale {r.abs().mean():.2e}")
    # C. linear response to a single written value
    T = 200; q, k, v, g, beta = rand(T, gscale=0.02)
    for h in (1, 4, 64):
        c = math.log(2) / h; worst = 0.0; worst_own = 0.0; n = 0; worst_abs = 0.0
        for s in (0, 1, 5, 62, 63, 64, 65, 100, 127, 128, 191, 192, 199):
            v1 = torch.zeros_like(v); v1[:, s] = v[:, s]
            o0, _ = fn(q, k, v1, g=g, beta=beta, use_qk_l2norm_in_kernel=True); o1, _ = fn(q, k, v1, g=g - c, beta=beta, use_qk_l2norm_in_kernel=True)
            if s > 0: assert o0[:, :s].abs().max() == 0 and o1[:, :s].abs().max() == 0
            worst_own = max(worst_own, (o1[:, s] - o0[:, s]).abs().max().item())
            for t in range(s, T):
                want = 2.0 ** (-(t - s) / h); a = o0[:, t].double(); b = o1[:, t].double()
                worst_abs = max(worst_abs, (b - want * a).abs().max().item())
                m = a.abs() > 1e-3          # float32 kernel: only entries well above round-off give a meaningful ratio
                if m.any() and want > 1e-4:
                    rel = ((b[m] / a[m]) / want - 1).abs().max().item(); worst = max(worst, rel); n += int(m.sum())
        print(f"[C] {fam} h={h}: response at t to a value written at s, shifted vs 2^(-(t-s)/h) * unshifted: max abs error {worst_abs:.2e} (all pairs); worst relative error {worst:.2e} over {n} entries with |unshifted| > 1e-3; own-token (t=s) abs change {worst_own:.2e}")
    # off-by-one alternatives, to show the test can tell them apart
    s = 10; v1 = torch.zeros_like(v); v1[:, s] = v[:, s]; h = 4; c = math.log(2) / h
    o0, _ = fn(q, k, v1, g=g, beta=beta, use_qk_l2norm_in_kernel=True); o1, _ = fn(q, k, v1, g=g - c, beta=beta, use_qk_l2norm_in_kernel=True)
    m = o0[:, s + 4].abs() > 1e-9
    print(f"[C] {fam} h=4, s=10, t=14: measured ratio {(o1[:, s + 4][m] / o0[:, s + 4][m]).mean().item():.6f}; exact 2^-1 = 0.5; off-by-one would be {2 ** -1.25:.4f} or {2 ** -0.75:.4f}")
    # initial_state path (cached continuation) for completeness
    T = 130; q, k, v, g, beta = rand(T); c = math.log(2) / 4
    oa, _ = fn(q, k, v, g=g - c, beta=beta, use_qk_l2norm_in_kernel=True)
    _, st = fn(q[:, :70], k[:, :70], v[:, :70], g=(g - c)[:, :70], beta=beta[:, :70], output_final_state=True, use_qk_l2norm_in_kernel=True)
    print(f"[note] {fam} final state after 70 tokens with chunk padding (70 -> 128): state norm {st.norm():.3e}")
# E. the r20 wrapper, copied verbatim (r20_horizon.py lines 5-8)
EXTRA = {"c": 0.0}
def wrap(fn):
    def inner(*a, g=None, **kw): return fn(*a, g=g - EXTRA["c"], **kw)
    return inner
T = 200; q, k, v, g, beta = rand(T); w = wrap(fns["olmicro"])
for h in (1, 4, 512):
    EXTRA["c"] = math.log(2) / h; ow, _ = w(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
    oe, _ = fns["olmicro"](q, k, v, g=g - math.log(2) / h, beta=beta, use_qk_l2norm_in_kernel=True)
    print(f"[E] wrapper h={h} equals explicit shift: {(ow - oe).abs().max().item():.1e}; g dtype after subtraction {(g - EXTRA['c']).dtype}")
# F. what happens if g were bfloat16 (it is not, see t2): the shift for long half-lives would be lost
gb = torch.tensor([-0.5, -0.05, -0.005, -0.0005]).to(torch.bfloat16)
for h in (16, 64, 512):
    c = math.log(2) / h; print(f"[F] if g were bf16: h={h} c={c:.5f} achieved shift {((gb - c).float() - gb.float()).tolist()}")
