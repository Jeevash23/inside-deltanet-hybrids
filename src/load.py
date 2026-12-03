"""Load an Olmicro checkpoint from the local copy under bulk/ (plain PyTorch path, no fla kernels)."""
import os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def path(size="275m", rev="main"):
    return os.path.join(HERE, "bulk", "models", f"olmicro-{size}-base", rev)
def load(size="275m", rev="main", device="cuda", dtype=torch.float32):
    p = path(size, rev)
    tok = AutoTokenizer.from_pretrained(path(size, "main"), trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=dtype).to(device).eval()
    return tok, m
