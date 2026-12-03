"""Review helpers (independent of the scripts under review, except where a script's own class source is extracted)."""
import ast, torch

def extract(path, names):
    """Return source of top-level-or-nested class/function defs with the given names, taken verbatim from a script."""
    src = open(path).read(); tree = ast.parse(src); out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names and node.name not in out:
            out[node.name] = ast.get_source_segment(src, node)
    return out

def snap(m):
    return {n: p.detach().clone() for n, p in m.named_parameters() if ("conv1d" in n or "A_log" in n)}

def total(m):
    t = 0.0
    for p in m.parameters():
        f = p.detach().reshape(-1)
        for a in range(0, f.numel(), 1 << 24): t += float(f[a:a + (1 << 24)].abs().sum(dtype=torch.float64))
    return t

def diff_report(m, ref):
    """Which conv/A_log params differ from ref, and where (channel range, taps)."""
    rep = {}
    for n, p in m.named_parameters():
        if n not in ref: continue
        d = (p.detach() != ref[n])
        if d.any():
            if d.dim() == 3:
                ch = d.any(-1).any(-1).nonzero().flatten(); taps = d.any(0).any(0).nonzero().flatten().tolist()
                full = bool(d[ch.min():ch.max() + 1][:, :, taps].all())
                # zero check: are the changed entries now zero?
                z = bool((p.detach()[d] == 0).all())
                rep[n] = dict(ch=(int(ch.min()), int(ch.max()) + 1, len(ch)), taps=taps, block_fully_changed=full, now_zero=z)
            else:
                rep[n] = dict(vals=p.detach().float().flatten()[:3].tolist(), n_changed=int(d.sum()))
    return rep
