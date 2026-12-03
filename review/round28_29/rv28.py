"""CPU shim for the review. Runs the real src/r29_common.setup (same wrapper and batch() text as r28_transplant.py, see t0_diff) without a GPU:
load_any is replaced by a CPU loader, and device="cuda" requests are turned into CPU ones. Nothing under src/ is changed."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = "."; os.chdir(HERE); sys.path.insert(0, "src")
import torch
torch.set_num_threads(int(os.environ.get("RV_THREADS", "6")))
_tensor = torch.tensor
def _cpu_tensor(*a, **kw):
    if kw.get("device") == "cuda": kw.pop("device")
    return _tensor(*a, **kw)
torch.tensor = _cpu_tensor
_to = torch.Tensor.to
def _cpu_to(self, *a, **kw):
    a = tuple("cpu" if (isinstance(x, str) and x == "cuda") else x for x in a); return _to(self, *a, **kw)
torch.Tensor.to = _cpu_to
import r29_common
from transformers import AutoModelForCausalLM, AutoTokenizer
def cpu_load_any(name, rev="main", eager=False):
    assert not name.startswith("qwen") and name in ("275m", "450m")
    p = f"bulk/models/olmicro-{name}-base/{rev}"
    m = AutoModelForCausalLM.from_pretrained(p, trust_remote_code=True, dtype=torch.float32, device_map="cpu").eval()
    tok = AutoTokenizer.from_pretrained(f"bulk/models/olmicro-{name}-base/main", trust_remote_code=True)
    types = list(m.config.layer_types); gdn = [i for i, t in enumerate(types) if t != "full_attention"]; att = [i for i, t in enumerate(types) if t == "full_attention"]
    return tok, m, dict(types=types, gdn=gdn, att=att, convs=None, dtype=torch.float32)
r29_common.load_any = cpu_load_any
def setup(name="275m"): return r29_common.setup(name)
