import sys, time, torch
sys.path.insert(0, "src"); from load import load
tok, m = load()
print(m.config._attn_implementation, type(m.model.layers[0]).__name__, type(m.model.layers[4]).__name__)
for p in ["The capital of France is", "def fibonacci(n):"]:
    ids = tok(p, return_tensors="pt").to("cuda")
    t=time.time(); out = m.generate(**ids, max_new_tokens=25, do_sample=False); print(repr(tok.decode(out[0])), f"{time.time()-t:.1f}s")
print("gpu mem GB", torch.cuda.max_memory_allocated()/1e9)
