# Round 15. Which route does Qwen3.5 use? (written before running)

**Why.** Olmicro carries the previous token to its induction heads through one DeltaNet layer's v conv t-1 tap, with no memory needed (rounds 1 to 13). Cheng et al. 2026 found the q conv mattered instead in their own small DeltaNet hybrids, which had learned position embeddings, and never lesioned Qwen3.5's convs. Olmicro's attention has no position encoding (NoPE). Qwen3.5's attention has partial RoPE (a quarter of each head's dims). If Olmicro uses the conv only because its attention cannot see position, Qwen3.5's attention should do the previous-token step itself.

**Models.** Qwen3.5-0.8B-Base (fp32) and Qwen3.5-2B-Base (bf16). They differ from Olmicro in more than position encoding. They have one conv over q, k and v together, pre-norm only, beta in (0, 1), and many more training tokens. So a difference between them and Olmicro does not by itself show NoPE is the cause.

**Task.** As rounds 7 and 8. Random strings of L = 256 repeated once, 16 strings. The measure is the loss drop from the first to the second copy, as a share of the intact drop. Exploration strings use seed 256 and confirmation strings seed 70256.

**Routes, defined before looking.**
- **A (attention does it).** Removing the conv history (taps t-1 to t-3) of q, k and v in every DeltaNet layer at once keeps at least 50% of the drop.
- **D (direct, as Olmicro).** The single most damaging layer and conv is a v conv that keeps under 50% when its history is removed. Wiping that layer's memory keeps at least 80%, and patching the damaged input into the next attention layer's keys only keeps under 50%.
- **L (lookup, as Cheng's models).** The most damaging layer and conv is a q or k conv that keeps under 50%. Wiping that layer's memory also keeps under 50%.
- **Mixed.** Anything else, for example all conv history together matters but no single layer and conv keeps under 50%.

**Prediction.** Route A in both sizes, which is what the NoPE explanation predicts. Confidence is low, about 40%. If Qwen shows D, the conv route does not depend on NoPE. If it shows L, Cheng's pattern holds in a released RoPE model and the Olmicro difference needs another explanation.

**Confirmation.** The route and the carrier layer are fixed from exploration and tested once on the confirmation strings. For D or L the carrier history removal must keep under 50% again, with the same memory result. For A the all-conv removal must keep at least 50% again.
