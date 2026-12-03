# Research log. Olmicro, Gated DeltaNet hybrid interpretability

Start 2026-12-01. Owner asked for an overnight, self-directed run and will check in the morning. No hard budget was set. I aim to hand over in the morning.

Note. The round headings once carried clock times, taken from the save times of the files in `prereg/` and `results/`. They were removed from this copy. The predictions were written before each run (each prereg file is older than its result file).

Rules I hold myself to. Predictions and kill results are written to `prereg/` before each experiment. Exploration and confirmation data are split before results are seen. Nothing is posted or sent and nothing costs money. Models live on an external drive (`bulk/`). Heavy scripts run in the memory cage.

## Round 0. Compute and setup

- Laptop is shared. Another job holds 2 GB of the 6 GB GPU and several CPU cores. Load average 9. Only 4.7 GB RAM free and 9 GB swap in use. Root disk 60 GB free, 10 GB above the floor.
- **Decision.** Models go on an external drive, linked as `bulk/`. Only code, logs and small tables stay on root.
- **Decision.** Start with the 275M model only (0.55 GB, bf16 on disk). Weights only, never optimizer states.
- Model `allenai/olmicro-275m-base`, commit 04437a6ce781aa9fbd3063f74d372cf7e1999c06. SHA-256 of model.safetensors matches the repo's SHA256SUMS (bb773069...).
- Architecture of 275M. 10 layers, hidden 640. Layers 0 to 3 and 5 to 8 are Gated DeltaNet (8 heads, key dim 128, value dim 256, short causal conv of width 4 on q, k and v, forget gate g, write strength beta in [0, 2]). Layers 4 and 9 are full softmax attention with 8 heads, per-head QK norm, an output gate and no positional encoding at all.
- **Environment.** torch 2.15.0 (CUDA, reused from the uv cache), transformers 5.15. flash-linear-attention 0.5.2 fails to import with the triton that ships with torch 2.15, so I removed it. The model then uses its own plain PyTorch Gated DeltaNet code. This is slower but exact enough for interpretability, and it lets me read the recurrent state. Greedy generation is sensible ("The capital of France is ... Paris", a correct fibonacci stub). Peak GPU use 1.1 GB in float32.
- A background agent is doing an adversarial prior-work survey of seven candidate questions. Output goes to `survey/prior_work.md`.

## Round 1. Which layers do the copying

Idea. Repeated random-token strings are the standard induction test. Mean-ablate one mixer at a time and see which layers the copying needs, at four string lengths. Prediction in `prereg/round1_who_copies.md`. Script `src/r1_who_copies.py`, output `results/r1_who_copies.json`, `logs/r1_who_copies.log`. First attempt ran out of GPU memory at L = 256 (the 100k-word output layer). Fixed by applying the output layer in chunks.

Result (loss drop from copy 1 to copy 2, in nats, 16 strings per length).

| Ablated | L=16 | L=64 | L=256 | L=1024 | Natural-text loss |
|---|---|---|---|---|---|
| none | 13.80 | 13.45 | 13.22 | 13.03 | 3.159 |
| layer 3 (DeltaNet) | 10.32 | 7.51 | 4.57 | 3.03 | 3.293 |
| layer 4 (attention) | 10.52 | 6.80 | 2.96 | 0.86 | 3.250 |
| layer 9 (attention) | 10.83 | 10.58 | 10.71 | 10.77 | 3.280 |
| layers 4 and 9 | 3.79 | 1.42 | 0.69 | 0.22 | 3.476 |
| any other single layer | 12.9 to 13.8 | 13.0 to 13.7 | 12.5 to 13.5 | 12.3 to 13.4 | 3.23 to 3.65 |

- P1 holds. The intact model copies almost perfectly at every length (second-copy loss 0.26 to 0.95 nats).
- P2 holds as worded. Without attention the model keeps 27% of its copying at L = 16 and 1.7% at L = 1024. But the DeltaNet layers on their own copy very little even at L = 16. Attention does nearly all the copying.
- P3 holds. Layer 4 is the most damaging single ablation at L = 1024.
- **Surprise.** Layer 3, a DeltaNet layer, is almost as necessary for copying as layer 4 (drop falls from 13.0 to 3.0 at L = 1024), yet removing it costs only 0.13 nats on natural text, less than layers 0, 1, 2, 7 or 8. Layer 3 looks specialised for the copying circuit. It sits right before the first attention layer.
- **New hypothesis.** The attention layers have no positional encoding, so on their own they cannot find "the token after the earlier copy of my current token". A standard induction circuit needs a previous-token step. Layer 3 may supply it, most simply through its width-4 causal convolution, which mixes the previous token into each position. That predicts the conv taps matter and the recurrent memory does not.

## Round 2. How layer 3 helps copying

Prediction in `prereg/round2_layer3_mechanism.md`. Scripts `src/r2_layer3.py` and `src/r2b_attn_patterns.py` (the first script's attention part crashed on an index, since the model only returns weights for the two attention layers. Rerun separately).

| Layer 3 intervention | Drop L=64 | Drop L=1024 | Natural-text loss |
|---|---|---|---|
| none | 13.45 | 13.03 | 3.159 |
| no memory (state wiped every step) | 13.29 | 13.07 | 3.277 |
| q conv current tap only | 13.43 | 13.04 | 3.160 |
| k conv current tap only | 13.38 | 13.00 | 3.218 |
| v conv current tap only | 7.32 | 1.88 | 3.425 |
| q, k, v convs current tap only | 8.04 | 1.75 | 3.425 |
| no memory and all convs current only | 7.24 | 1.79 | 3.602 |

- P1 holds. With its recurrent state wiped at every step, layer 3 supports copying exactly as before (13.07 against 13.03). The memory is irrelevant to copying.
- P2 holds. Removing the past taps of the convolutions kills most copying (1.75 at L = 1024). It is entirely the value convolution. The q and k convolutions do nothing for copying.
- P3 holds. Layer 4 head 3 is an almost perfect induction head (0.977 of its attention goes to the token after the earlier copy, L = 64). Heads 2 and 5 reach 0.73 and 0.69. Head 7 is a duplicate-token head (0.56). Layer 9 has six heads between 0.33 and 0.64. No attention head attends to the previous position (all at or under 0.017), as expected without positional encoding.
- Reading so far. The classic two-step induction circuit is split across layer types. A DeltaNet layer's value convolution plays the previous-token head, and NoPE attention heads in layer 4 do the match and copy.

## Round 3. The full circuit

Prediction in `prereg/round3_circuit.md`. Script `src/r3_circuit.py`, output `results/r3_circuit.json`. L = 256, 16 strings. Intact drop 13.22.

- P1 holds. Removing the v conv past taps matters only in layer 3 (drop 3.85). Every other DeltaNet layer keeps 12.39 to 13.29 (at least 94%).
- P2 holds, sharper than predicted. Layer 3's v conv with only the current and t-1 taps gives 13.22, identical to intact. Current plus t-2 gives 4.93 and current plus t-3 gives 4.08.
- P3 holds partly. Mean-ablating layer 3 head 5 alone cuts the drop to 7.38. The other seven heads do nothing alone (13.19 to 13.23). The rest of the effect is presumably spread or redundant.
- P4 holds. Patching the damaged input into layer 4's key projection only gives 4.39, close to the full damage (3.85). Query only 12.79, value only 13.11, gate only 13.19.
- P5 holds. With layer 3's v conv past taps removed, every layer-4 induction score collapses (head 3 from 0.977 to 0.005, head 2 from 0.727 to 0.005, head 5 from 0.694 to 0.009).
- Reading. In Olmicro 275M the copying circuit is a K-composition induction circuit split across layer types. Head 5 of DeltaNet layer 3 writes "the previous token" into the residual stream through the t-1 tap of its value convolution, without using its recurrent memory. Layer 4's NoPE attention heads read it through their keys and attend to the token after the earlier match.
- Still exploration data only. Next. Confirmation seeds, natural text, training dynamics, other sizes.

## Round 4. Confirmation, used once

Prediction in `prereg/round4_confirmation.md`. Script `src/r4_confirm.py`, output `results/r4_confirm.json`, log `logs/r4_confirm.log`. Fresh random strings (seeds 50000+L, 32 per length) and the held-out half of wikitext-103 test (16 sequences of 1,024 tokens). Shares are of the intact drop, with 95% bootstrap intervals over strings.

| Claim | L = 256 | L = 1024 | Verdict |
|---|---|---|---|
| C1a. Layer 3 v conv current tap only, under 40% | 28.5% [27.7, 29.4] | 14.8% [14.2, 15.4] | holds |
| C1b. Layer 3 v conv current plus t-1, at least 95% | 100.0% [99.6, 100.5] | 100.0% [99.8, 100.2] | holds |
| C2. Layer 3 memory wiped every step, at least 90% | 99.1% [98.6, 99.7] | 100.3% [100.1, 100.6] | holds |
| C3a. Patch layer 4 keys only, under 45% | 32.5% [31.1, 34.0] | 22.8% [21.2, 24.5] | holds |
| C3b. Patch layer 4 queries only, over 85% | 96.8% [96.2, 97.5] | 97.0% [96.6, 97.5] | holds |
| C4. Every other DeltaNet layer's v conv, at least 85% | lowest 94.3% (layer 8) | lowest 85.5% [84.4, 86.7] (layer 0) | holds on the point estimate, the layer-0 interval touches the threshold |

Natural text (C5 and C6). 21.8% of tokens are "induction-able" by my definition.
- Layer 3 v conv past taps removed. Loss rises 0.455 nats [0.402, 0.508] on induction-able tokens and 0.284 [0.261, 0.308] on other tokens. Ratio 1.61 [1.42, 1.80]. **C5 fails.** I predicted at least 3 times. The ratio excludes 1, so the effect leans towards induction-able tokens, but the t-1 tap also does a lot of general work in natural text.
- Layer 2 control. Rise 0.211 [0.172, 0.253] on induction-able tokens and 0.578 on others (ratio 0.37). The layer-2 rise on induction-able tokens is 46% of layer 3's. **C6 holds**, narrowly (threshold 50%).
- Why C5 may have failed. My definition of "induction-able" counts any repeated bigram, and many are common pairs like "of the" that the model predicts without looking back. A tighter definition (rare first token, long gap) would probably separate better, but that would be a new test, not a rescue of this one.

## Prior work (survey agent, `survey/prior_work.md`, plus a close read of two papers)

- The general split (a recurrent layer prepares the previous token, attention matches and copies) is **already reported**. Cheng et al. 2026, "The Token Before the Value Is the Key" (arXiv 2609.15545), did it in their own 79M and 318M DeltaNet, GDN and SWA hybrids trained on OpenWebText, plus checks in Qwen3.5-4B. Zeng, Feng and Chen 2026 (arXiv 2611.01909) show GDN layers build the query for a softmax reader in Qwen3.5 and Granite 4.0, on key-value lookup, not induction.
- **Where Olmicro differs from Cheng et al.** By the close read, their lesions found that removing the recurrent layer's *query* conv history "strongly disrupts" recall while removing *value* conv history "largely preserves" it. Lag 1 was "central, but not isolated". In Olmicro 275M it is the reverse. Only the *value* conv matters, the q and k convs do nothing, and the single t-1 tap is enough. Their state-strength sweep found recurrent readout can take over. Here the recurrent state of the carrying layer is completely unneeded. Caveat. Their task (disambiguation and recall) and models (own small runs, unclear positional encoding) differ, and part of their paper was only read through a summary.
- **Open by the survey.** Nothing on Olmicro at all. No checkpoint study of when this forms in a released hybrid suite. Gate use at boundaries and negative eigenvalues in GDN.

## Round 5 (first pass). Training checkpoints

Prediction in `prereg/round5_training_dynamics.md`. Script `src/r5_dynamics.py` appends one line per checkpoint to `results/r5_dynamics.jsonl` as downloads land.
- Step 0. No copying (drop 0.005), all induction scores at chance (about 0.01).
- Step 1,000 (about 2.6B tokens). Copying is already 94% of final (drop 12.37). Layer 4 head 3 already scores 0.966. Removing the layer-3 v conv past taps already cuts copying to 2.41. Keeping its t-1 tap already restores it fully. The carrier is in place from the first saved checkpoint.
- So P1 (abrupt jump between two saved checkpoints) cannot be tested. The circuit forms inside the first 1,000 steps and checkpoints are saved every 1,000. Resolving it would mean re-running early training from step 0 with the released data order. At about 2.6M tokens per step that is far beyond this laptop.
- Two things that can be tracked. (a) Layer 9's induction heads are still at chance at step 1,000 (all under 0.017) while layer 4's are mature. (b) With both attention layers ablated, the DeltaNet layers alone keep 1.80 nats of copying at step 1,000 against 0.66 at the end. Recurrent-only copying may shrink as training goes on.

## Round 6. Gates and negative eigenvalues

Prediction in `prereg/round6_gates.md`. Script `src/r6_gates.py`, outputs `results/r6_gate_stats.json` (per head) and `results/r6_clamp.json`.
- P1 holds. 8 of 64 DeltaNet heads write with beta above 1 on more than 20% of tokens (maximum 73.7%).
- P2 dies. Capping beta at 1 in every DeltaNet layer changes natural-text loss from 3.2205 to 3.2171 (slightly better) and leaves copying unchanged (13.215 to 13.221). No single layer's cap costs more than 0.006 nats. On Wikipedia text the negative-eigenvalue range is used by some heads but not needed. It may still matter for state-tracking text such as code, which I did not test.
- P3 holds strongly. At end-of-text tokens the forget gate keeps a median of 3.9% as much state as on ordinary tokens. 59 of 64 heads fall below half. Newlines barely move it (median ratio 0.87). The survey notes that Olmicro's pretraining does not seem to mask attention across documents, so this wipe is learned, not imposed.

## Round 6b. Does the end-of-text wipe matter?

Prediction in `prereg/round6b_eos_reset.md`. Script `src/r6b_eos.py <mode>`, outputs `results/r6b_eos_<mode>.json`, log `logs/r6b_eos.log`. 32 document pairs per mode, 400 tokens per document. "Block" sets each DeltaNet layer's gate input at the end-of-text token to its value at the token before, so the state is not wiped. Change in mean loss on the next document's first 64 tokens (block minus intact), 95% bootstrap over pairs.

| Pair (previous then next) | Opening, tokens 1 to 64 | Late, tokens 257 to 399 |
|---|---|---|
| Wikipedia then Wikipedia | -0.252 [-0.298, -0.208] | -0.015 |
| code then code | -0.279 [-0.362, -0.208] | -0.016 |
| code then Wikipedia | +0.329 [+0.281, +0.377] | +0.004 |
| Wikipedia then code | +0.164 [+0.125, +0.203] | +0.003 |

Code is Python source of transformers model files from the local environment. Wikipedia is wikitext-103 test, exploration half.
- P1 as written dies on the first run (Wikipedia pairs). Blocking the wipe *lowered* loss. The mixed-domain follow-up was added after seeing that result, so it is exploratory, not pre-registered.
- Reading. The end-of-text wipe is a learned trade-off. Across a change of domain, keeping the old state costs up to 0.33 nats on the next document's opening. Within one domain (shared formatting, such as wikitext's " @-@ " and code style), the old state helps by about 0.25 nats and the wipe throws that away. The effect is confined to the opening. It is gone by token 256 in every condition.
- P2 dies too. The previous document lowers the next one's opening loss by 0.12 to 0.40 nats even with the reset intact, presumably through the two attention layers, which still see across the boundary.

## Round 7. Other sizes

Prediction in `prereg/round7_sizes.md`. Scripts `src/r7_sizes.py <size>` (carrier search, taps, memory, path patching) and `src/r7b_wiring.py <size>` (which DeltaNet layer feeds which attention layer, attention ablations). Outputs `results/r7_sizes_<size>.json`, `results/r7b_wiring_<size>_main.json`. 450M in float32, 810M in bfloat16. `accelerate` was added to the environment for loading straight onto the GPU.

| | 275M | 450M | 810M |
|---|---|---|---|
| Intact copy drop (L = 256) | 13.22 | 13.04 | 12.82 |
| Attention layers | 4, 9 | 4, 9, 14 | 4, 9, 14 |
| Carrier (only DeltaNet layer whose v conv past taps matter, share kept) | layer 3 (0.29) | layer 8 (0.25) | layer 8 (0.09) |
| Layers with v conv share under 0.5 | 1 | 1 | 1 |
| Carrier keeping only current and t-1 taps | 1.00 | 1.00 | 1.00 |
| Carrier with state wiped every step | 0.99 to 1.00 | 0.97 | 0.99 |
| Lowest share for any q or k conv in any layer | 0.99 | 0.996 | (see log) |
| Patch next attention layer's keys only | 0.33 | 0.15 | 0.11 |
| Patch its queries only | 0.97 | 0.96 | 0.995 |

- G1, G3, G4 and G5 hold in all three sizes. G2 holds in part. There is always exactly one carrier, but in 450M and 810M it is layer 8, before the *second* attention layer, not before the first.
- **Wiring rule (`r7b_wiring`).** Each attention layer's strongest induction head is fed by the DeltaNet layer directly in front of it, through that layer's v conv. 275M. Removing layer 3's v conv past taps drops attention-4 head 3 from 0.977 to 0.005. 450M. Layer 3 feeds attention 4 (head 0, 0.985 to 0.002) and layer 8 feeds attention 9 (head 6, 0.86 to 0.025). 810M. Removing layer 8's taps kills induction in both attention 9 (head 4, 0.925 to 0.016) and attention 14 (head 1, 0.841 to 0.037), while attention 4 (head 3, 0.898) is untouched.
- Which attention layer does the copying differs by size. In 275M ablating attention 4 keeps 22% and attention 9 keeps 81%. In 450M attention 4 keeps 81% and attention 9 keeps 20%, although attention 4 has a 0.985 induction head. So the "carrier" found by the copy test is the feeder of whichever attention layer the model relies on most.
- **810M wiring.** Layer 3 feeds attention 4 (head 3, 0.898 to 0.017). Layer 8 feeds attention 9 (head 4, 0.925 to 0.016) *and* attention 14 (head 1, 0.841 to 0.037). No other DeltaNet layer moves any best head below 0.84. So "the layer directly in front" holds for the first attention layer that follows a carrier, but a later attention layer can reuse an earlier carrier's signal from the residual stream. Corrected rule. A few DeltaNet layers act as previous-token sources, always through the t-1 tap of their v conv. Layer 3 feeding attention 4 is the same in all three sizes.
- In 810M copying runs almost entirely through attention 9. Ablating it keeps 6.7%, while ablating attention 4 or 14 keeps 100%. Lowest q or k conv share in 810M is 0.996.
- Running in the background now. 275M size table for the figure, the remaining 275M checkpoints (13k to 161k and stage 2), then 1.4B.

## Round 5 (complete). All 275M checkpoints

Full table from `results/r5_dynamics.jsonl` (L = 256 strings, seed 256). "L3v" is the share of copying kept with layer 3's v conv past taps removed.

| Checkpoint | Wikitext loss | Copy drop | Attention ablated | L3v | Attn 4 head 3 | Attn 9 best | Attn 9 heads over 0.3 |
|---|---|---|---|---|---|---|---|
| step 0 | 11.65 | 0.00 | 0.00 | – | 0.01 | 0.01 | 0 |
| 1k | 4.03 | 12.37 | 1.80 | 0.19 | 0.97 | 0.02 | 0 |
| 2k | 3.77 | 12.45 | 0.83 | 0.08 | 0.94 | 0.03 | 0 |
| 5k | 3.55 | 12.83 | 1.01 | 0.08 | 0.94 | 0.13 | 0 |
| 8k | 3.49 | 12.83 | 1.04 | 0.08 | 0.95 | 0.42 | 1 |
| 10k | 3.49 | 12.82 | 0.90 | 0.08 | 0.96 | 0.67 | 1 |
| 20k | 3.40 | 12.83 | 0.87 | 0.10 | 0.97 | 0.65 | 3 |
| 50k | 3.36 | 13.09 | 1.16 | 0.17 | 0.98 | 0.60 | 4 |
| 161k (end of stage 1) | 3.09 | 13.31 | 0.73 | 0.27 | 0.97 | 0.58 | 4 |
| stage 2 end | 3.21 | 13.29 | 0.46 | 0.20 | 0.97 | 0.53 | 5 |
| main (after stage 3) | 3.11 | 13.22 | 0.66 | 0.29 | 0.98 | 0.64 | 7 |

- P1 (abrupt birth) cannot be tested. The circuit is complete at the first saved checkpoint.
- P2 holds with a nuance. At step 1,000 layer 3's v conv is already the main carrier (0.19), but it is not yet alone. Layer 2's v conv (0.51) and k conv (0.73) also matter. By step 2,000 they have faded (0.85 and 0.93) and layer 3's v conv carries almost everything (0.08). So the previous-token job starts spread over layers 2 and 3 and concentrates into one conv within about 1,000 steps. The t-1 tap alone restores full copying at every checkpoint.
- P3 holds. No q conv ever matters (lowest share 0.97 at step 1,000). The only k conv that ever mattered is layer 2's at step 1,000.
- After step 10k the model slowly grows backup routes. The share kept without the layer-3 tap rises from 0.08 to 0.29, while attention 9 gains induction heads (one head by step 8k, seven by the end). Mid-training (stage 2) and long-context training (stage 3) both add attention-9 induction heads.

## Round 7 (complete). 1.4B

1.4B in bfloat16, 20 layers, attention at 4, 9, 14 and 19.
- Copy drop 12.50. Exactly one carrier, layer 13 (share 0.235). Every other DeltaNet layer's v conv 0.99 or more. Lowest q or k conv share 0.997.
- Carrier with only current and t-1 taps 1.00. Carrier with state wiped every step 1.008. Patch attention 14's keys only 0.195, queries only 0.998. All of G3, G4 and G5's patching part hold.
- G2's "before the first attention layer" fails again. Attention 4 in 1.4B has no strong induction head at all (best 0.118).
- Wiring. Layer 3 to attention 4 (head 3, 0.118 to 0.034, weak head). Layer 8 to attention 9 (head 12, 0.729 to 0.025). Layer 13 to attention 14 (head 5, 0.98 to 0.031) and to attention 19 (head 6, 0.21 to 0.046). No other DeltaNet layer moves any best head much.
- Copying runs through attention 14 (ablating it keeps 13%, any other attention layer 99% or more).

### Summary over four sizes

In all four Olmicro sizes (275M, 450M, 810M, 1.4B) the DeltaNet layer directly in front of an attention layer acts as that attention layer's previous-token source, through the t-1 tap of its value short convolution. Its recurrent memory is never needed (0.97 to 1.01 of copying kept with the state wiped). The signal is read by the attention layer's keys (keys-only patching keeps 0.11 to 0.33, queries-only 0.96 to 1.00). Query and key convolutions never matter (all 0.99 or more). The attention layer that does most of the copying moves deeper with size (4, 9, 9, 14), and its feeder moves with it (layers 3, 8, 8, 13).

Caveat. The cross-size runs used the exploration strings (seed 256). They are new models, so this is still a fresh test of the 275M claims, but a confirmation on fresh strings comes next.

## Round 8. Cross-size confirmation on fresh strings, used once (1.4B long strings rerun after)

Prediction in `prereg/round8_size_confirmation.md`. Script `src/r8_confirm_sizes.py`. Strings with seeds 70000+L, 16 per length. Carriers fixed in advance (450M layer 8, 810M layer 8, 1.4B layer 13). Shares of the intact drop.

| Claim | 450M L=256 | 450M L=1024 | 810M L=256 | 810M L=1024 | 1.4B L=256 |
|---|---|---|---|---|---|
| S1. Carrier v conv current tap only, under 0.40 | 0.246 | 0.153 | 0.088 | -0.001 | 0.228 |
| S2. Carrier current plus t-1, at least 0.95 | 0.998 | 0.998 | 0.999 | 0.999 | 1.000 |
| S3. Carrier state wiped, at least 0.90 | 0.973 | 0.951 | 0.990 | 0.999 | 1.008 |
| S4a. Target attention keys only, under 0.45 | 0.134 | 0.061 | 0.108 | -0.014 | 0.181 |
| S4b. Target attention queries only, over 0.85 | 0.961 | 0.955 | 0.994 | 0.996 | 1.000 |
| S5a. Every other v conv, at least 0.85 | **0.686** | – | 0.983 | – | 0.993 |
| S5b. Every q and k conv, at least 0.90 | 0.997 | – | 0.996 | – | 0.996 |

- S1 to S4 hold in every cell run so far. In 810M at L = 1024 removing the carrier's t-1 tap removes copying completely.
- **S5a fails in 450M.** One other DeltaNet layer's v conv keeps only 0.686. The script did not record which. Round 7 points to layer 3 (0.667 there), which feeds attention 4, and attention 4 does part of the copying in 450M (ablating it keeps 81%). So 450M has a secondary carrier. The rule "one previous-token source per attention layer" still holds, but "one carrier per model" does not.
- 1.4B at L = 1024 ran out of GPU memory (another job holds 2 GB). The L = 256 numbers above are from that first run (`logs/r8_confirm_1.4b_L256_from_first_run.log`). L = 1024 is being rerun alone with smaller output chunks. Nothing about the L = 1024 result had been seen before the rerun.
- **1.4B at L = 1024 (rerun alone).** Carrier current tap only 0.129, keep t-1 1.000, state wiped 0.992, keys only 0.063, queries only 0.996. S1 to S4 hold. Round 8 is complete. Everything held except S5a in 450M.

## Round 9. Negative eigenvalues on code

Prediction in `prereg/round9_negeig_code.md`. Script `src/r9_negeig_code.py`, output `results/r9_negeig_code.json`. Cap beta at 1 in every DeltaNet layer of 275M.
- Code (24 transformers source files, 1,024 tokens each). Mean loss rises 0.004 [0.002, 0.006]. **P1 fails** (predicted over 0.02). Closing-bracket tokens rise 0.021 [0.011, 0.032] against 0.0035 for other tokens. **P2 holds** (6 times larger), but the absolute size is tiny.
- Synthetic nested brackets. The cap *lowers* loss on closing brackets by 0.019. **P3 fails.** The base model is poor at this task anyway (closing-bracket loss 1.09 nats with three bracket types, close to guessing).
- Reading. In Olmicro 275M the negative-eigenvalue range is used by some heads but contributes almost nothing measurable, on prose or code. The one trace is a small, specific help on closing brackets in real code.

## Round 10. Stricter natural-text test

Prediction and amendment in `prereg/round10_strict_natural.md`. Script `src/r10_strict_natural.py`. The first run had only one usable sequence (8 tokens), so it was discarded as uninformative and the data was amended to the unused wikitext-103 validation split (48 windows of 1,024 tokens, 519 strict copy tokens). The amendment was written before the amended run. I had seen the meaningless n = 1 numbers.
- Strict copy token. A rare token A (at most twice in the window) seen at least 32 tokens back, and the token after its earlier copy is the target. Base loss on these tokens 0.51 nats.
- Layer 3 v conv past taps removed. Loss on strict copy tokens rises 0.536, other tokens 0.327. Ratio 1.64 [1.20, 2.09]. **P1 fails** (predicted at least 3, interval above 2).
- Layer 2 control. Strict copy tokens rise only 0.029, other tokens 0.473 (ratio 0.06). **P2 holds** strongly (5% of layer 3's rise on copy tokens).
- Reading. On real text the layer-3 tap is clearly *the* route for long-range copying of rare tokens (layer 2, which costs as much overall, leaves copying intact). But the same tap also does a lot of other work (0.33 nats on ordinary tokens), so it is not a copying-only component.

## Round 11. Is the carrier visible in the weights?

Prediction in `prereg/round11_weight_signature.md`. Script `src/r11_weights_heads.py <size>`, outputs `results/r11_weights_heads_<size>.json`, log `logs/r11_weights_heads.log`.
- **P1 fails in all four sizes.** The most "shift-like" v conv head (largest t-1 to current tap ratio) is never in the carrier layer. Shift-like kernels are common (ratios of 8 to 19 across many layers), so the kernel alone does not mark the carrier. What makes a head the carrier must be what it writes and how attention keys read it.
- **P2 fails in all four sizes.** Within the carrier layer, the most shift-like head is never the most important head.
- **New observation.** In every size exactly one head of the carrier layer matters on its own. Removing its past taps alone keeps 0.60 (275M head 5), 0.71 (450M head 5), 0.55 (810M head 2) and 0.55 (1.4B head 6). Every other single head keeps 1.00. Removing the whole layer's taps keeps far less (0.09 to 0.29), so the other heads matter only jointly.

## Round 12. One head is sufficient

Prediction in `prereg/round12_one_head_sufficient.md`. Script `src/r12_one_head.py <size>`, outputs `results/r12_one_head_<size>.json`.

| Size | Carrier layer, key head | Only key head keeps its past taps | No head keeps them | Key head alone removed (round 11) |
|---|---|---|---|---|
| 275M | 3, head 5 | 0.998 | 0.291 | 0.60 |
| 450M | 8, head 5 | 0.998 | 0.249 | 0.71 |
| 810M | 8, head 2 | 0.996 | 0.089 | 0.55 |
| 1.4B | 13, head 6 | 1.001 | 0.235 | 0.55 |

- P1 holds in every size. One head's past taps are enough for full copying. Together with round 3 (its t-1 tap alone is enough) and round 11 (removing it alone costs 29% to 45%), the picture is that one tap in one head is sufficient, and the layer's other heads hold a partial backup that only works jointly.
- Exploration strings only (seed 256). Not separately confirmed on fresh strings.

## Round 13. One-head confirmation on fresh strings, used once

Prediction in `prereg/round13_one_head_confirm.md`. Script `src/r13_one_head_confirm.py`, outputs `results/r13_one_head_confirm_<size>.json`. Seed 90256.
- Only the key head keeps its past taps. 275M 0.996, 450M 0.998, 810M 0.994, 1.4B 1.002. C1 holds in every size.
- No head keeps them. 0.278, 0.247, 0.085, 0.219 (matching round 12).

## Stop

Main result confirmed in four sizes, including the one-head part. Handover written (`RESULT.md`). Nothing left running from this run. The other job was never touched. Root disk unchanged at 60 GB free. Models on the external drive, about 15 GB.

## 1 Dec, morning. Cheng et al. read in full, round 14 started

**Cheng et al. 2026 (arXiv 2609.15545 v3), read through about three quarters of the HTML.** The appendices after B-B came back only as a summary. Their q-conv result is from their own 79M and 318M DeltaNet hybrids only. Those use learned absolute position embeddings, not NoPE. Removing q history drops the recall margin by about 2.0 to 2.7 and removing v history changes it by under 0.4 (Table II). They never lesioned the convs of Qwen3.5-4B. They never reset the recurrent state and never lesioned a single tap or the k conv alone. Like us, they find the signal enters the receiver through its keys.

**What this changes.** The two results may be two routes to the same job. In their models the q conv lets the query at t match the key at t-1 inside the memory, so the layer reads out the previous token's value. That route needs the state. In Olmicro the v conv puts the previous token straight into the value and the state is not needed. A state reset would tell the two apart, and Cheng did not run one. Whether Qwen3.5 uses either route is untested by anyone.

**Round 14 started.** Downloading Olmicro 2.7B and Qwen3.5 0.8B and 2B base (unit `olmicro-fetch-r14`, to the external drive).

**Round 14, attempt 1.** 2.7B loads on the GPU in bf16. The exploration got through G1 to G4 and then ran out of GPU memory in the path-patching step, because the output layer was applied 1,024 tokens at a time. Numbers seen before the crash. Intact drop 12.41 nats. Only layer 18's v conv keeps under 50% (0.317), and every other conv keeps at least 0.9. Keeping the current and t-1 taps keeps 1.001, and wiping layer 18's memory keeps 1.003. Rerun from the start with 256-token chunks, which changes memory use only. Log of the failed attempt in `logs/r14_2p7b_attempt1_oom.log`.

**Round 14, attempt 2 (failed).** Got past path patching. Queries only keeps 1.0 and keys only keeps 0.359. It then ran out of GPU memory in the induction-score step, because it computed logits it did not need and still held the patching tensors. Fixed both (no change to any number) and rerun from the start. Log in `logs/r14_2p7b_attempt2_oom.log`.

**Round 14, attempt 3.** Same numbers again up to keys only (0.359). It still ran out of memory in the induction-score step, now inside a DeltaNet layer. Attempt 4 does that step 2 strings at a time and averages, which gives the same mean as one batch of 8. Log in `logs/r14_2p7b_attempt3_oom.log`.

**Round 14 result (attempt 4).** 2.7B passes everything, in exploration and on fresh strings.
- **Exploration (round 7's G1 to G5).** Intact drop 12.41. Only layer 18's v conv keeps under 50% (0.317). The t-1 tap alone keeps 1.001 and no memory keeps 1.003. Queries only keeps 1.0 and keys only 0.359. Attention 19 head 12 has induction score 0.98, which falls to 0.007 without the carrier. Layer 24's heads fall from about 0.9 to about 0.14. Weaker induction heads earlier on, at attention 9 (H9, 0.63) and attention 14 (H0, 0.49), are untouched, because they sit before the carrier. They are the likely reason copying keeps about a third.
- **Key head (rounds 11 and 12 rules).** Layer 18 head 12. Removing only its taps keeps 0.61, and every other head keeps 1.0. Its taps alone keep 1.003. The weights again do not point to it, since the largest t-1 weight in layer 18 is head 1.
- **Confirmation on seeds 70256 and 90256 (round 8's S1 to S5, round 13's claim).** Carrier history removed keeps 0.33, the t-1 tap alone 1.001, no memory 1.003, queries only 1.0, keys only 0.37. Every other v conv keeps at least 0.999 and every q and k conv at least 0.992. Key head taps alone keep 1.002. All pass. L = 1024 was not run (memory).
- **Where the carrier sits.** 275M layer 3 of 10, 450M and 810M layer 8 of 15, 1.4B layer 13 of 20, 2.7B layer 18 of 30. It always feeds the next attention layer, at 40 to 67% of depth.

## Round 15. Qwen3.5 0.8B and 2B (prereg `prereg/round15_qwen.md`)

The exploration finished first (0.8B, then 2B). The confirmation on seed 70256 followed (`results/r15_qwen_*.json`).

| Measure (share of intact drop kept) | 0.8B explore | 0.8B confirm | 2B explore | 2B confirm |
|---|---|---|---|---|
| Intact drop (nats) | 12.94 | 12.97 | 12.73 | 12.75 |
| All conv history, all DeltaNet layers | 0.022 | 0.018 | 0.009 | 0.009 |
| All memory wiped | 0.76 | 0.77 | 0.69 | 0.69 |
| All q history | 1.003 | | 1.007 | |
| All k history | 1.037 | | 0.91 | |
| All v history | 0.034 | | 0.027 | |
| Layer 14 v history (the carrier) | 0.506 | 0.506 | 0.577 | 0.585 |
| Next most damaging single layer and conv | 0.995 | | 0.996 | |
| Layer 14 keep t-1 only | 0.999 | 0.999 | 1.0 | 1.0 |
| Layer 14 memory wiped | 1.004 | 1.004 | 1.004 | 1.004 |
| Layer 14 history removed and memory wiped | 0.611 | 0.613 | 0.796 | 0.799 |
| Patch into attention 15 queries only | 1.0 | 1.0 | 1.002 | 1.001 |
| Keys only | 0.753 | 0.748 | 0.914 | 0.909 |
| Values only | 0.997 | 0.998 | 0.998 | 0.997 |

- **Attention.** No attention head in either size is a previous-token head (max score 0.07 in 0.8B, 0.06 in 2B), even though attention has partial RoPE. Induction heads sit at attention 11 (0.96), 15 (0.99), 19 (0.85) and 23 (0.63 to 0.67). With all conv history removed, every one falls to about 0.01. With layer 14's history removed, those after it fall to 0.16 to 0.23 and attention 11's stays at 0.96.
- **Against the prereg.** My prediction (route A, attention does it itself) failed in both sizes. Route D's thresholds were missed only on the carrier (0.506 and 0.577 against under 0.5). So by the written rule both sizes are "Mixed". In substance the route is Olmicro's: the v conv's t-1 tap, no memory needed, into the keys. Its effect on the loss is split between the layer 14 carrier and an earlier, independent induction stage at attention 11 (round 17 looks for its carrier).
- **What this changes.** NoPE is not why Olmicro uses the v conv, since a RoPE model does the same. And the q-conv route Cheng et al. found in their own small models is not what Qwen3.5 uses on this task. Cheng never lesioned Qwen's convs.
- **Side result.** Wiping layer 14's memory on top of removing its conv history helps (0.61 against 0.51, and 0.80 against 0.58), in exploration and confirmation alike. Once the conv is broken, the layer's memory read-out seems to add something harmful. Not followed up.

## Round 16. Cheng et al.'s own recall probe (prereg `prereg/round16_cheng_probe.md`)

Probe rebuilt from their public code (`make_pair('clean')`, 200 prompts of 1,020 tokens, margin logit(B) − logit(D) at the query). All lesions at all positions. Numbers are the share of the clean margin kept.

| Model | Carrier | Clean margin [95% CI] | Positive | All q hist. | All k hist. | All v hist. | All q, k, v | Keep t-1 everywhere | All memory wiped | Carrier v hist. | Carrier keep t-1 | Carrier memory wiped | Other v hist. (carrier kept) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 275M | L3 | 3.38 [2.96, 3.80] | 0.86 | 1.08 | 0.73 | −0.03 | −0.04 | 0.83 | 0.62 | 0.19 | 1.18 | 1.26 | −0.11 |
| 450M | L8 | 2.34 [1.95, 2.71] | 0.81 | 0.88 | 1.57 | −0.20 | −0.13 | 2.00 | 0.83 | 0.25 | 1.07 | 1.59 | 0.11 |
| 810M | L8 | 2.13 [1.78, 2.49] | 0.81 | 0.93 | 1.96 | −0.09 | −0.17 | 0.91 | 1.08 | 0.14 | 1.02 | 1.94 | −0.07 |
| 1.4B | L13 | 2.35 [2.01, 2.68] | 0.86 | 0.76 | 2.94 | −0.04 | 0.08 | 0.94 | 2.05 | 0.20 | 1.06 | 1.37 | 2.91 |
| 2.7B | L18 | 1.44 [1.15, 1.73] | 0.73 | 1.16 | 3.52 | −0.23 | −0.18 | 1.89 | 3.40 | 0.23 | 1.18 | 1.33 | −0.25 |
| Qwen 0.8B | L14 | 1.92 [1.57, 2.27] | 0.80 | 0.73 | 2.11 | −0.08 | 0.07 | 1.97 | 0.83 | 0.38 | 1.03 | 1.63 | 0.72 |
| Qwen 2B | L14 | 1.54 [1.22, 1.84] | 0.77 | 0.78 | 1.45 | −0.06 | 0.14 | 1.94 | 0.95 | 0.43 | 1.16 | 1.74 | −0.14 |

Single layer and conv, most damaging five. 275M: L3 v 0.19, L0 v 0.22, L2 k 0.52, L2 v 0.66, L8 v 0.71. Qwen 0.8B: L14 v 0.38, L18 v 0.74, L9 k 0.78, L0 k 0.78, L14 q 0.83.

**Against the predictions.**
- **P1 passes.** The clean margin is positive in all seven, 1.44 to 3.38, and positive in 73 to 86% of prompts.
- **P2 partly fails.** Removing all v history keeps under 30% in all seven (−0.23 to 0.08). Removing all q history keeps at least 80% in four, and 0.76 (1.4B), 0.73 (Qwen 0.8B) and 0.78 (Qwen 2B) in the other three. So q history has a small cost in three models. The v history is necessary in every one.
- **P3 passes.** Wiping the carrier's memory keeps 1.26 to 1.94, and keeping only its t-1 tap keeps 1.02 to 1.18.
- **P4 passes.** The worst single lesion is the carrier's v conv in both 275M and Qwen 0.8B.

**What this means.** On Cheng et al.'s own probe, every released model tested uses the v conv and the same carrier as on repeated strings. So the probe does not explain why their models leaned on the q conv. Their models differ in training. They saw 30K steps with 50 to 70% repetition-filtered paragraphs, are small, and have learned absolute position embeddings. Their weights are not public, so this stays untested.

**Side results, not predicted.**
- In all seven, wiping the carrier's memory raises the recall margin (1.26 to 1.94). On long-gap recall, the carrier's memory read-out works against the answer.
- In six of seven, removing all k-conv history raises the margin (1.45 to 3.52). 275M is the exception (0.73).
- The other v convs (all but the carrier) range from essential (275M −0.11, 2.7B −0.25) to harmful (1.4B 2.91). In 275M, layer 0's v conv matters almost as much as the carrier (0.22).

## Round 17. Second carrier (prereg `prereg/round17_second_carrier.md`, exploration strings)

| Model | Main carrier alone | Second carrier | Both removed | Next lowest pair | Second alone | Induction: intact → second off → main off → both off |
|---|---|---|---|---|---|---|
| Qwen 0.8B | 0.506 | L10 | 0.118 | L18 0.282 | 1.013 | A11 0.96 → **0.05** → 0.96 → 0.05. A15 0.99 → 0.95 → **0.17** → 0.04 |
| Qwen 2B | 0.577 | L10 | 0.170 | L0 0.415 | 1.011 | A11 0.96 → **0.06** → 0.96 → 0.06. A15 0.99 → 0.95 → **0.16** → 0.05 |
| 450M | 0.249 | L3 | 0.053 | L5 0.172 | 0.667 | A4 0.99 → **0.01** → 0.99 → 0.01. A9 0.86 → 0.81 → **0.19** → 0.03 |
| 2.7B | 0.317 | L13 | 0.096 | L23 0.157, L8 0.229 | 1.003 | A14 0.49 → **0.08** → 0.49 → 0.08. A19 0.98 → 0.97 → **0.15** → 0.06. A9 0.63 unchanged throughout |

**Against the predictions.**
- **Q1 partly passes.** Both removed is under 20% in all four. "No other layer under 40%" fails in Qwen 0.8B (L18 0.28) and 2.7B (L23, L8), which have further carriers. It cannot apply in 450M, where the main carrier alone is already 0.25. That was a badly set threshold.
- **Q2 passes, with one marginal miss.** The second carrier is the DeltaNet layer just before the earlier induction layer in all four. Removing it alone kills that layer's induction head (0.01 to 0.08). Later heads stay above 0.6, except Qwen 2B attention 23 at 0.58 (intact 0.63).
- **Q3 passes in three, fails in 450M.** Removing the second carrier alone keeps about 1.0 in Qwen 0.8B, 2B and 2.7B, and 0.67 in 450M.

**What this shows.** It is a clean double dissociation in every model. Each attention layer that holds induction heads gets the previous token from the v conv of the DeltaNet layer right before it, and removing one carrier silences only its own stage. The main carrier looked like "the" carrier only because its stage does most of the copying. Round 18 confirms this on fresh strings.

## Round 18. One carrier per induction stage, confirmation (prereg `prereg/round18_carrier_per_stage_confirm.md`, used once)

Fresh strings (seed 70256 for copying, 7999 for induction scores). Max induction score per attention layer.

| Model | Condition | Copying kept | Earlier stage | Later stage |
|---|---|---|---|---|
| Qwen 0.8B | intact | 1 | A11 0.962 | A15 0.983 |
| | L10 off | 1.014 | 0.043 | 0.947 |
| | L14 off | 0.506 | 0.962 | 0.154 |
| | both off | 0.119 | 0.043 | 0.035 |
| Qwen 2B | intact | 1 | A11 0.956 | A15 0.982 |
| | L10 off | 1.011 | 0.050 | 0.940 |
| | L14 off | 0.585 | 0.956 | 0.170 |
| | both off | 0.166 | 0.050 | 0.049 |
| 450M | intact | 1 | A4 0.981 | A9 0.853 |
| | L3 off | 0.686 | 0.015 | 0.781 |
| | L8 off | 0.246 | 0.981 | 0.189 |
| | both off | 0.053 | 0.015 | 0.026 |
| 2.7B | intact | 1 | A14 0.487 | A19 0.981 |
| | L13 off | 1.003 | 0.070 | 0.975 |
| | L18 off | 0.330 | 0.487 | 0.126 |
| | both off | 0.105 | 0.070 | 0.058 |
| 2.7B, attention 9 | intact 0.659. L8 off 0.035 (copying 1.002). L7 off 0.638. L10 off 0.659 | | | |

**All claims hold.** C1 (both off under 20%) holds in all four, at 0.05 to 0.17. C2 (earlier carrier off silences its own stage only) holds in all four. C3 (later carrier off silences its own stage only) holds in all four. C4 (new, 2.7B L8 is attention 9's carrier, with L7 and L10 as controls) holds.

**Conclusion.** In every model tested, each attention layer that holds induction heads takes its previous-token signal from the v conv of the DeltaNet layer directly before it. Removing one carrier silences its own stage and leaves the others intact. The "main carrier" of rounds 7 and 15 is the carrier of whichever stage does most of the copying. Figure `figures/fig5_carrier_per_stage.png`.

**Model versions used in rounds 14 to 18.** Olmicro 2.7B `7a7826f1f95306b8e8f11da69a4ae6905dceab89` (model.safetensors SHA-256 `fea6c5ff…5ad64a`, matched the repo's SHA256SUMS). Qwen3.5-0.8B-Base `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` and Qwen3.5-2B-Base `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`, the current main at 1 Dec 2026 (downloaded from main and pinned here after the fact). Cheng et al.'s code was read at the default branch of github.com/ckpassenger/bind-match-copy on 1 Dec 2026. Only its prompt layout was used, and none of its code was run.

## Independent code review (tests in `review/`)

A fresh agent was given the scripts and the model code, not the conclusions, and asked to find bugs. It ran its own tests on Olmicro 275M, 450M, 810M and Qwen 0.8B.

**Checked by direct test and correct.**
- **Taps.** Tap 3 is the current token and tap 2 is t-1, in both model families.
- **Qwen's conv.** Its single conv splits as q, k, v in the order the scripts assume.
- **Memory wipe.** Setting A_log to 20 makes a layer's output depend on the current step only, and stays finite in float32 and bf16.
- **Restoring weights.** Every lesion is undone exactly.
- **Path patching.** It feeds only the named projection.
- **Losses and scores.** The loss slices and the induction-score index are right.
- **Head layout.** The per-head v block is contiguous.

**Problems found.**
1. **Round 18 was not on fresh strings.** Its copying seed (70256) had been used by rounds 8 and 15, so its "later carrier off" numbers repeat those rounds exactly. Only "both off" and the induction scores were new. My statement that every confirmation set was used once was false for these strings. Round 18b reruns it on unused seeds.
2. **The share measure flatters broad lesions.** It uses the lesioned run's own first-copy loss as baseline. For single-carrier lesions the reviewer measured at most 0.02 of bias. For broad ones it is larger. Qwen with all memory wiped is 0.76 as reported and 0.63 against the intact baseline. All v history removed is 0.03 as reported and −0.07 against the intact baseline.
3. **"Memory not needed" hides a small cost.** With the carrier's memory wiped, second-copy loss rises by 0.2 to 0.5 nats in Olmicro (out of a drop of about 12) and by about 0.02 in Qwen.
4. **The all-layer memory wipe is not exact.** A handful of steps (at most 54 of 2.3 million) keep some state. That is negligible. The single-carrier wipe is exact.
5. **Round 16 is not Cheng et al.'s Qwen probe.** For Qwen they used a different generator (512 tokens, one fixed needle set, a restricted filler pool, clean-positive prompts only). Round 16 used the paired-prompt generator that their code gives for their own trained models, on all seven models. Smaller deviations are that one prompt of 200 has distance 700 (theirs excludes 700), and that the random draws come in a different order.
6. **Bootstrap intervals in rounds 8 and 15 are slightly too narrow.** They resample the lesioned runs with the intact mean held fixed.

**Not checked by the reviewer.** 1.4B, 2.7B and Qwen 2B were not run. The scripts of rounds 1 to 6, 9 and 10 were not read.

## Round 18b. Round 18 on strings that really are unused (prereg `prereg/round18b_fresh_strings.md`)

Copying seed 180256, induction seed 18999. "Own" is the share with the lesioned run's own first-copy baseline, as registered. "Intact" is the share against the intact first-copy loss.

| Model | Condition | Share (own) | Share (intact) | Second-copy loss | Earlier stage | Later stage |
|---|---|---|---|---|---|---|
| Qwen 0.8B | intact | 1 | 1 | 0.056 | A11 0.965 | A15 0.985 |
| | L10 off | 1.015 | 0.996 | 0.104 | 0.051 | 0.951 |
| | L14 off | 0.491 | 0.486 | 6.716 | 0.965 | 0.170 |
| | both off | 0.121 | 0.098 | 11.74 | 0.051 | 0.044 |
| | L14 memory wiped | 1.003 | 0.998 | 0.079 | 0.965 | 0.987 |
| | L14 t-1 tap only | 0.999 | 1.000 | 0.057 | 0.965 | 0.980 |
| Qwen 2B | intact | 1 | 1 | 0.061 | A11 0.954 | A15 0.985 |
| | L10 off | 1.010 | 0.998 | 0.086 | 0.052 | 0.947 |
| | L14 off | 0.581 | 0.567 | 5.566 | 0.954 | 0.156 |
| | both off | 0.172 | 0.146 | 10.91 | 0.052 | 0.046 |
| | L14 memory wiped | 1.004 | 0.996 | 0.114 | 0.954 | 0.989 |
| | L14 t-1 tap only | 1.000 | 1.000 | 0.060 | 0.954 | 0.985 |
| 450M | intact | 1 | 1 | 0.251 | A4 0.982 | A9 0.861 |
| | L3 off | 0.652 | 0.630 | 5.076 | 0.014 | 0.774 |
| | L8 off | 0.255 | 0.243 | 10.13 | 0.982 | 0.201 |
| | both off | 0.056 | 0.028 | 12.94 | 0.014 | 0.030 |
| | L8 memory wiped | 0.966 | 0.960 | 0.768 | 0.982 | 0.795 |
| | L8 t-1 tap only | 0.998 | 0.999 | 0.258 | 0.982 | 0.874 |
| 2.7B | intact | 1 | 1 | 0.138 | A14 0.485 | A19 0.982 |
| | L13 off | 1.003 | 0.999 | 0.156 | 0.081 | 0.973 |
| | L18 off | 0.316 | 0.308 | 8.776 | 0.485 | 0.126 |
| | both off | 0.101 | 0.088 | 11.52 | 0.081 | 0.063 |
| | L18 memory wiped | 1.003 | 0.999 | 0.145 | 0.485 | 0.983 |
| | L18 t-1 tap only | 1.001 | 1.000 | 0.137 | 0.485 | 0.982 |
| 2.7B, attention 9 | intact 0.691. L8 off 0.036 (share 1.001). L7 off 0.669. L10 off 0.691 | | | | | |

**All claims hold on unused strings.** C1 (both off under 20%) gives 0.06 to 0.17. C2 and C3 (each carrier silences only its own stage) hold in all four models. C4 (2.7B layer 8 carries attention 9, controls do not) holds. C5 (the carrier's memory wipe costs under 1 nat and keeps at least 0.9 against the intact baseline) holds, with the largest cost in 450M (0.52 nats, share 0.96).

**The two share measures agree here.** They differ by at most 0.03 in every condition of this round.

## Round 19. Three pilots on the same models (prereg `prereg/round19_three_pilots.md`, exploration only, night of 1 Dec)

The laptop's swap was 85 to 88% full from another session's job, so these ran one at a time under a 2.3 GB memory cap.

### 19a. What the DeltaNet memory is used for

Cost in nats per token on 12 windows of 1,024 wikitext tokens. Token shares are about 41% new, 39% seen and 20% copy in both models.

| | All | Pos 1 to 15 | Pos 256+ | New | Seen | Copy |
|---|---|---|---|---|---|---|
| 275M intact loss | 3.10 | 5.64 | 3.00 | 4.71 | 2.42 | 1.09 |
| 275M, all memory wiped (cost) | 2.56 | 1.47 | 2.55 | 2.56 | 2.75 | 2.17 |
| 275M, all conv history removed (cost) | 4.24 | 2.42 | 4.34 | 3.95 | 4.12 | 5.10 |
| Qwen 0.8B intact loss | 2.86 | 4.62 | 2.78 | 4.45 | 2.25 | 0.96 |
| Qwen 0.8B, all memory wiped (cost) | 2.94 | 1.29 | 2.91 | 3.84 | 2.78 | 1.49 |
| Qwen 0.8B, all conv history removed (cost) | 4.55 | 2.08 | 4.70 | 4.51 | 4.28 | 5.13 |

- **One layer at a time.** Wiping a single layer's memory costs 0.06 to 0.56 in 275M and 0.02 to 0.16 in Qwen. The single-layer costs sum to 1.5 in 275M and 0.9 in Qwen, well under the all-layer cost, so layers cover for each other.
- **The last DeltaNet layers are special.** 275M layer 8 costs 0.56, of which 0.96 on seen tokens and 0.19 on new ones. Qwen layer 21 costs 0.11, with 0.23 on seen tokens and 0.01 on new ones.
- **M1 passes** (2.56 and 2.94, predicted at least 0.3).
- **M2 passes in Qwen and fails in 275M.** Late over early cost is 2.3 times in Qwen and 1.7 times in 275M (predicted at least 2).
- **M3 passes.** The memory wipe costs less on copy tokens than on seen tokens in both models, and removing conv history costs more on copy tokens than on seen ones.
- **Caveat.** A wipe in every layer is far from anything the model saw in training, so part of the cost may be general damage. Round 20 shortens the memory's reach gradually to check.

### 19b. Are the repeated units interchangeable

Cost in nats per token on 8 windows of 512 tokens. A unit is a run of DeltaNet layers and the attention layer after it.

| Edit | 810M units 0, 1, 2 | Qwen 0.8B units 0 to 5 |
|---|---|---|
| Skip the unit | 3.66, 2.16, 6.06 | 7.75, 0.83, 0.27, 0.78, 1.17, 6.50 |
| Run the unit twice | 0.10, 0.18, 1.03 | 1.74, 0.09, 0.06, 0.14, 0.20, 1.58 |
| Skip only its attention layer | 0.35, 0.84, 1.01 | 0.20, 0.11, 0.09, 0.30, 0.32, 2.29 |
| Skip only its DeltaNet layers | 3.75, 2.04, 4.74 | 8.27, 1.50, 0.31, 0.52, 0.93, 1.59 |
| Swap with the next unit | 3.78, 3.00 | 8.22, 0.83, 0.35, 0.79, 2.77 |

- **L1 fails.** I predicted every neighbour swap would cost over 1 nat and that repeating a unit would cost more than skipping its attention layer. Qwen's middle swaps cost 0.35 to 0.83, and repeating a unit costs less than skipping its attention layer in most units of both models.
- **L2 passes.** Middle units are cheaper to skip than the first and last.
- **Reading.** Running a middle unit twice is nearly free (0.06 to 0.20). Qwen's four middle units tolerate repeating and swapping, and 810M's three units do not tolerate swapping. Tolerance of middle-layer skips and swaps is already known for plain transformers, so this is a check on hybrids and not a new result by itself.
- **A unit's DeltaNet layers matter more than its attention layer** in every unit but Qwen's last.

### 19c. Do the models share one representation space (1 to 2 Dec)

896 passages of 300 to 400 characters, mean-pooled hidden state per layer, overlap of the 10 nearest neighbours (cosine), best layer pair. All seven final models and the 17 checkpoints of 275M ran under the 2.3 GB cap with no failure. The shuffled null is 0.011 to 0.016.

| Pair | Alignment |
|---|---|
| Olmicro with Olmicro (10 pairs) | 0.72 to 0.84 |
| 275M with 450M | 0.785 |
| 1.4B with 2.7B | 0.835 |
| Olmicro with Qwen (10 pairs) | 0.72 to 0.81 |
| 810M with Qwen 0.8B | 0.763 |
| 1.4B with Qwen 2B | 0.803 |
| Qwen 0.8B with Qwen 2B | 0.818 |

- **R1 passes.** Every pair is at least 0.715 (predicted at least 0.2).
- **R2 passes.** 1.4B with 2.7B (0.835) is above 275M with 450M (0.785).
- **R3 passes, narrowly in spirit.** Olmicro with Qwen is 0.03 to 0.05 below Olmicro with Olmicro at similar sizes (810M gives 0.763 with Qwen 0.8B against 0.790 and 0.827 with its Olmicro neighbours). The family gap is small.
- **R4 passes.** The 275M checkpoints' alignment with 2.7B goes 0.25 (step 0), 0.66 (step 1,000), then creeps to 0.72. The largest drop between saved steps is 0.014.
- **Control, added after seeing the numbers.** A bag-of-words TF-IDF vector per passage aligns 0.45 to 0.51 with every final model, 0.41 with the step 1,000 checkpoint and 0.19 with the untrained one (`results/r19c_bow_baseline.json`). So more than half of each model-to-model score is which words a passage holds. The models still agree with each other 0.25 to 0.35 more than they agree with the word counts.
- **Reading.** The predictions pass, but they were easy. The measure on mean-pooled states is mostly lexical and topical, the untrained model already scores 0.25, and 69% of the passages have another chunk of the same paragraph in the set. That the two families agree almost as well as models within one family fits Huh et al. 2024 and adds nothing new. I'm not taking this pilot further.

## Round 20. How far back the DeltaNet memory needs to reach (prereg `prereg/round20_memory_horizon.md`)

Every DeltaNet layer gets extra forgetting, `g → g − ln2/h`, so nothing in memory outlives a half-life of about h tokens. "Recovered" is the share of the full wipe's cost that comes back, (wipe − loss at h) / (wipe − intact). Both checks passed in every run (a huge h reproduces the intact loss, and h near zero reproduces the wipe).

### Step A. Exploration (12 windows of 1,024 tokens from the exploration half)

| Half-life | 275M | Qwen 0.8B | 810M |
|---|---|---|---|
| 1 | 0.30 | 0.34 | 0.31 |
| 2 | 0.48 | 0.58 | 0.48 |
| 4 | 0.63 | 0.76 | 0.62 |
| 8 | 0.76 | 0.86 | 0.73 |
| 16 | 0.84 | 0.91 | 0.82 |
| 64 | 0.94 | 0.97 | 0.93 |
| 256 | 0.99 | 0.99 | 0.99 |

- **H1 and H2 pass.** Half the cost is back by a half-life of 2 tokens and nearly all of it by 256.
- **H3 is reversed.** I predicted that copy and seen tokens would need the shortest reach. New tokens need the shortest (0.75, 0.80 and 0.72 recovered at half-life 4) and seen tokens the longest (0.56, 0.71 and 0.52).

### Step B. Confirmation, used once (12 windows from the confirmation half, files saved on 2 Dec)

The claims were written before this ran. The confirmation half had been used once before, in round 4, for a different lesion on 275M only. Both checks passed in all three models.

| | 275M | Qwen 0.8B | 810M |
|---|---|---|---|
| Full wipe, cost in nats per token | 2.55 | 2.94 | 3.04 |
| Recovered at half-life 1 | 0.31 | 0.34 | 0.30 |
| Half-life 2 | 0.48 [0.46, 0.50] | 0.57 [0.56, 0.59] | 0.46 [0.45, 0.48] |
| Half-life 4 | 0.64 | 0.76 | 0.61 |
| Half-life 8 | 0.76 | 0.86 | 0.72 |
| Half-life 16 | 0.85 [0.83, 0.86] | 0.91 [0.91, 0.92] | 0.81 [0.79, 0.82] |
| Half-life 64 | 0.94 | 0.97 | 0.93 |
| Half-life 256 | 0.98 | 0.99 | 0.99 |
| Half-life 4, new tokens | 0.74 | 0.79 | 0.71 |
| Half-life 4, seen tokens | 0.58 | 0.70 | 0.51 |
| Half-life 4, copy tokens | 0.54 | 0.80 | 0.59 |
| Half-life 4, positions 1 to 15 | 0.93 | 0.94 | 0.94 |

- **B1 holds.** The wipe costs 2.55, 2.94 and 3.04 nats (claimed at least 2).
- **B2 holds.** Half-life 2 recovers 0.48, 0.57 and 0.46 (claimed 0.40 to 0.65).
- **B3 holds.** Half-life 16 recovers 0.85, 0.91 and 0.81 (claimed at least 0.78), and half-life 256 recovers 0.98, 0.99 and 0.99 (claimed at least 0.97).
- **B4 holds.** At half-life 4, new tokens recover 0.17, 0.09 and 0.20 more than seen tokens (claimed at least 0.05).
- **B5 holds.** At half-life 4, positions 1 to 15 recover 0.93 to 0.94 (claimed at least 0.85).
- **Not claimed, and mixed.** Copy tokens need the longest reach in 275M and nearly the shortest in Qwen, so nothing general can be said about them.
- **Limits.** Intervals are a bootstrap over 12 windows and are narrow for that reason. Extra forgetting in every layer is still off-distribution, though far less so than a wipe. Three models, one text source (Wikipedia). Figure `figures/fig6_memory_reach.png`.

## Round 21. Which layers hold the long-range part (prereg `prereg/round21_where_reach_lives.md`, exploration only, files saved on 2 Dec)

Half-life 4 applied to one group of DeltaNet layers at a time, on the exploration windows of round 20 step A. Both checks passed (all groups together reproduce round 20's loss exactly). Cost in nats per token.

| Model | Group (layers) | All | New | Seen | Copy |
|---|---|---|---|---|---|
| 275M | 0 (0 to 3) | 0.33 | 0.35 | 0.33 | 0.29 |
| | 1 (5 to 8), last | 0.67 | 0.27 | 1.08 | 0.70 |
| 810M | 0 (0 to 3) | 0.32 | 0.42 | 0.32 | 0.12 |
| | 1 (5 to 8) | 0.16 | 0.21 | 0.17 | 0.07 |
| | 2 (10 to 13), last | 0.67 | 0.15 | 1.25 | 0.63 |
| Qwen 0.8B | 0 (0 to 2) | 0.11 | 0.18 | 0.09 | 0.03 |
| | 1 to 4 | 0.05 to 0.07 | 0.06 to 0.11 | 0.03 to 0.07 | 0.00 to 0.03 |
| | 5 (20 to 22), last | 0.19 | 0.00 | 0.40 | 0.15 |

- **W1 passes.** The last group costs the most in each model, 2.0 times the cheapest in 275M and about 4 times in the other two.
- **W2 passes.** The last group's cost falls on seen tokens far more than on new ones (4 times in 275M, 8.5 times in 810M, and nothing at all on new tokens in Qwen).
- **W3 fails in 275M.** The groups' costs sum to 1.01 against 0.94 for all together. In 810M they sum to 1.16 against 1.17, and in Qwen to 0.53 against 0.70. So at this half-life the groups are close to additive, unlike the full wipes of round 19a.
- **One layer holds most of it.** Shortening a single layer costs 0.37 in 275M layer 8 and 0.36 in 810M layer 12, against at most 0.09 for any other single layer. In Qwen the largest is layer 21 at 0.09, with every other layer at 0.04 or less.
- **Reading.** The long-range part of the memory sits in the last group of DeltaNet layers, mostly in one layer, and it serves words that have already appeared in the document. The earlier groups' memories work at short range and matter most for new words. This is exploration on text already used by rounds 19a and 20 step A.

## Round 21b. Confirmation of round 21, used once (prereg `prereg/round21b_confirm_where_reach.md` saved first, result files saved on 2 Dec)

16 passages of 1,024 tokens from the wikitext validation file, which no memory test had used. All seven models ran. Before the run, the edited script was rerun on round 21's exploration text for 275M and gave identical numbers. The zero-forgetting check gave 0 in the float32 models and at most 0.0001 nats in the bfloat16 ones.

Cost in nats per token of a 4-token half-life in one group of DeltaNet layers.

| Model | Last group, all | Largest other group | Last group, seen | Last group, new | First group, new | First group, seen |
|---|---|---|---|---|---|---|
| 275M | 0.56 | 0.34 | 0.95 | 0.23 | 0.40 | 0.32 |
| 450M | 0.63 | 0.26 | 1.17 | 0.12 | 0.35 | 0.26 |
| 810M | 0.59 | 0.33 | 1.15 | 0.12 | 0.45 | 0.33 |
| 1.4B | 0.60 | 0.13 | 1.24 | 0.05 | 0.15 | 0.11 |
| 2.7B | 0.18 | 0.14 | 0.40 | 0.00 | 0.08 | 0.05 |
| Qwen 0.8B | 0.16 | 0.11 | 0.37 | 0.00 | 0.18 | 0.09 |
| Qwen 2B | 0.127 | 0.128 | 0.29 | −0.01 | 0.20 | 0.12 |

- **C1 fails as written, by 0.001 nats in one model.** The last group costs the most in six of seven models. In Qwen 2B the first group costs 0.128 and the last 0.127. I claimed every model.
- **C2 holds in all seven.** The last group's cost on seen tokens is 4 to 27 times its cost on new tokens in Olmicro 275M to 1.4B. In 2.7B and both Qwen models it costs new tokens nothing.
- **C3 holds.** 275M layer 8 costs 0.31 against 0.06 for the next layer of its group. 810M layer 12 costs 0.34 against 0.04. Qwen 0.8B layer 21 costs 0.08 against 0.03.
- **C4 holds in all seven.** The first group costs new tokens more than seen tokens.
- **Seen after the run, not claimed.** On seen tokens the last group costs the most in every model, Qwen 2B included (0.29 against 0.12). In 2.7B the group before the last also leans to seen tokens (0.24 against 0.09). In the four new models the strongest single layer of the last group is 450M layer 11 (0.20), 1.4B layer 16 (0.14) and Qwen 2B layer 21 (0.06). In 2.7B no single layer stands out (at most 0.04 of the group's 0.18).
- **Reading.** In seven released models the earlier DeltaNet groups hold short-range memory that mostly helps new words, and the last group holds the longer memory that words already seen in the document rely on. The last group is not always the costliest overall, as Qwen 2B shows. Figure `figures/fig7_where_reach_lives.png`.
- **Limits.** One half-life (4 tokens), one text source, 16 passages, and no intervals were computed for this round.

## Second independent review, of the round 20 and 21 scripts (2 Dec, tests in `review/round20_21/`)

A fresh reviewer was given `r20_horizon.py`, `r21_where_reach.py` and `r19_common.py`, told what they are meant to do, and not told any result.

- **Confirmed by direct test.** The chunked kernel equals a token-by-token recurrence. With the shift, a value written at token s and read at token t is scaled by exactly 2^(−(t−s)/h), with the read at t = s unchanged, across chunk edges. The wrapper is the function both model families call, with no other path. Round 21's layer selection shifts only the chosen layers (8 of 8 in 275M, 18 of 18 in Qwen 0.8B). Token kinds match a brute-force labelling on 40 windows. Loss alignment, groups and the summary arithmetic are right. No state leaks between runs.
- **Found 1. The text split shares articles.** The split used since round 4 cuts at section headings. The exploration and confirmation halves of the wikitext test file share 36 true articles. Round 20's 12 confirmation windows come from 11 articles, and 5 of those also gave sections to the exploration windows (4 with the Qwen tokenizer). No window text is shared. So round 20 step B, and the natural-text part of round 4, were confirmations on new sections of partly the same articles, and their bootstrap intervals are too narrow. Round 21b's validation text shares nothing with the test file.
- **Found 2. The `A_log = 20` wipe can leave single tokens unwiped** through float32 rounding of a cumulative sum inside a chunk. The reviewer showed the mechanism on synthetic input and found no effect on real text in 275M and Qwen 0.8B. Rounds 20 to 22 use the other wipe (`g − 60`). Rounds 2 to 19 used `A_log`. Round 23 below checks it.
- **Found 3. Two checks could never fail.** "Zero extra forgetting equals intact" only tests determinism.
- **Found 4. Rounding noise.** In the bfloat16 models a difference of about 0.001 nats is noise. So round 21b's one failed claim (Qwen 2B, 0.127 against 0.128) is a tie.
- **Context it measured.** The models' own decay is already short in some layers (median half-life 2.7 tokens in 275M layer 0, 1.5 in Qwen 0.8B layer 1) and long in others (50 to 800 tokens).
- **Not covered.** The larger models, any 1,024-token forward, and the figure scripts.

## Round 22. The memory findings on new text, all seven models, with intervals (prereg `prereg/round22_new_text.md` saved first, with a note added while the run was going, result files saved on 2 Dec)

The owner asked whether the effect holds on other text. Three sets of 16 passages of 1,024 tokens. Wikipedia (validation file, sections round 21b did not use, though 10 of the 16 come from articles it drew on), Python code (16 files of CPython 3.13.0) and fiction (four novels, four passages each). A rehearsal on round 20's old windows reproduced rounds 20 and 21 to four decimals before the run. A cell is one model on one text, 21 in all.

| | Wikipedia | Code | Fiction |
|---|---|---|---|
| Full wipe, cost in nats per token | 2.54 to 3.53 | 2.55 to 3.47 | 2.13 to 3.02 |
| Recovered at half-life 1 | 0.26 to 0.40 | 0.32 to 0.46 | 0.23 to 0.40 |
| Half-life 2 | 0.45 to 0.60 | 0.51 to 0.67 | 0.40 to 0.61 |
| Half-life 4 | 0.61 to 0.77 | 0.68 to 0.82 | 0.59 to 0.77 |
| Half-life 16 | 0.82 to 0.92 | 0.89 to 0.95 | 0.85 to 0.92 |
| Half-life 64 | 0.93 to 0.98 | 0.96 to 0.99 | 0.95 to 0.97 |
| Half-life 256 | 0.983 to 0.995 | 0.991 to 0.998 | 0.988 to 0.994 |
| Half-life 4, new minus seen | 0.06 to 0.19 | 0.00 to 0.04 | 0.01 to 0.06 |
| Last group at half-life 4, cost on seen tokens | 0.28 to 1.21 | 0.04 to 0.78 | 0.06 to 0.40 |
| Last group at half-life 4, cost on new tokens | 0.00 to 0.26 | 0.00 to 0.43 | 0.01 to 0.28 |
| Models where the last group is the costliest on seen tokens | 7 of 7 | 4 of 7 | 3 of 7 |

Ranges are over the seven models. Per-cell values and intervals are in `results/r22_summary.json`.

- **D1 holds, 21 of 21.** The wipe costs at least 2.13 nats (claimed at least 1).
- **D2 holds, 21 of 21.** Half-life 2 recovers 0.40 to 0.67 (claimed 0.35 to 0.70).
- **D3 holds, 21 of 21.** Half-life 16 recovers at least 0.82 and half-life 256 at least 0.983.
- **D4 fails, 8 of 21.** New tokens recover at least 0.05 more than seen tokens on Wikipedia in all seven models, and in one of the fourteen code and fiction cells. Elsewhere the gap is 0.00 to 0.05. It is never negative.
- **D5 fails, 16 of 21.** The last group costs seen tokens at least twice what it costs new tokens in all Wikipedia cells and six of seven code cells, and in three of seven fiction cells. The direction (seen above new) holds in all 21, with intervals clear of zero.
- **D6 holds, 21 of 21.** The first group costs new tokens at least as much as seen ones.
- **D7 fails, 14 of 21.** The last group is the costliest on seen tokens in all seven models on Wikipedia, in the four smaller Olmicro models on code, and in three models on fiction. In Qwen and 2.7B on code and fiction the last group costs seen tokens only 0.04 to 0.11 nats.
- **D8 fails, 15 of 21,** in the same pattern.
- **Reading.** The short-range result is general. On three kinds of text and in all seven models, a 16-token half-life gives back 0.82 to 0.95 of what the wipe costs. The second result is mostly about Wikipedia. There, the last DeltaNet group holds a longer memory that words already seen depend on, strongly and in every model. On code and fiction the same direction is there but small, and in Qwen and 2.7B it nearly vanishes. My guess, untested, is that Wikipedia articles keep returning to rare multi-token names, which fiction and code do less.
- **Limits.** Fiction's 16 passages come from 4 books, so its intervals are too narrow. Code is one language from one project. The Wikipedia set shares articles with round 21b. Figures `figures/fig8_reach_new_text.png` and `figures/fig9_last_group_new_text.png`.

## Round 23. The two wipe methods compared (a check after the review, result files saved on 2 Dec)

On round 18b's 16 repeated random strings, each model's main carrier layer was wiped by `A_log = 20` (as in rounds 2 to 19) and by `g − 60`.

- **Carrier layer.** The two methods give the same loss on every one of 8,176 tokens in all seven models. Copy shares are 0.966 to 1.004 either way. So the claim that the carrier's memory is not needed does not depend on the wipe method.
- **All DeltaNet layers.** Shares agree to 0.0004. Single tokens differ in four models (1 token in 450M, 31 in Qwen 0.8B, 61 in Qwen 2B, and 5,373 in 1.4B, where the mean second-copy loss still moves by only 0.003 nats). So the reviewer's rounding weakness is real in 1.4B and harmless to every reported number.

## Round 24. Why Wikipedia differs (exploration, prereg `prereg/round24_why_wikipedia.md`, result files saved on 2 Dec)

The owner asked why the last group's longer memory matters so much more on Wikipedia. Round 22's passages, cut to 896 tokens, plus a copy of the Wikipedia passages with wikitext-103's formatting undone (`src/r24_detok.py`). Per-token loss was saved for all seven models. The laptop had been restarted, so the external drive was mounted again first.

Cost on seen tokens of a 4-token half-life in the last group, nats per token.

| Model | Wikipedia as given | Wikipedia cleaned | Fiction | Code | Punctuation tokens, as given | Punctuation tokens, cleaned | Word tokens, as given | Word tokens, cleaned |
|---|---|---|---|---|---|---|---|---|
| 275M | 0.95 | 0.47 | 0.40 | 0.76 | 2.02 | 0.24 | 0.55 | 0.54 |
| 450M | 1.13 | 0.39 | 0.32 | 0.50 | 3.00 | 0.22 | 0.44 | 0.44 |
| 810M | 1.13 | 0.34 | 0.29 | 0.49 | 3.14 | 0.17 | 0.40 | 0.39 |
| 1.4B | 1.20 | 0.25 | 0.21 | 0.27 | 3.67 | 0.06 | 0.29 | 0.30 |
| 2.7B | 0.38 | 0.05 | 0.10 | 0.05 | 1.29 | 0.02 | 0.05 | 0.06 |
| Qwen 0.8B | 0.36 | 0.05 | 0.06 | 0.05 | 1.25 | 0.00 | 0.05 | 0.06 |
| Qwen 2B | 0.28 | 0.04 | 0.06 | 0.03 | 0.94 | 0.00 | 0.05 | 0.06 |

- **It is the formatting.** wikitext-103 writes punctuation with a space in front. The tokens ` ,`, ` .`, ` @`, ` '` and ` ;` carry most of the cost (the spaced comma and full stop alone are 42 to 66% of it). They are 27% of the seen tokens. With the formatting undone, the cost on punctuation falls to near zero and the total falls to about the level of fiction, in all seven models. Word tokens do not change.
- **The first group shows nothing like it.** Its cost on seen tokens differs by 0.02 to 0.08 nats between the two versions.
- **What is left is rare recurring words.** Among seen word tokens, the rarest third costs 0.71 to 1.20 nats in Olmicro 275M to 1.4B and 0.14 to 0.16 in 2.7B and Qwen, and the commonest third costs nothing (−0.05 to 0.01). This holds on every kind of text (cleaned Wikipedia 0.69 to 1.11, code 0.57 to 1.35, fiction 0.35 to 0.66 in the four smaller Olmicro models). The top word tokens are names such as Churchill, Cherokee and Richmond.
- **F1 half fails.** Cleaning lowers the cost by 51 to 87% (predicted at least 20%), but the cleaned text is not "still twice fiction". It is 0.5 to 1.2 times fiction.
- **F2 passes** in all seven (rarest third at least 3 times the commonest).
- **F3 fails.** Giving fiction Wikipedia's rarity mix moves it by 0.00 to 0.09 nats, far short of half the gap. My prior, that rare words explained most of the Wikipedia effect, was wrong.
- **A first look at what the model does instead** (`src/r25_format.py <name> explore`, 450M and Qwen 0.8B). At a spaced comma in Wikipedia, 450M gives ` ,` a probability of 0.44 and `,` 0.02. With the last group shortened it gives 0.11 and 0.31. Qwen 0.8B goes from 0.42 and 0.03 to 0.15 and 0.28. Shortening the first group changes neither. So the model forgets the document's convention and falls back to ordinary punctuation.

## Round 25. The last DeltaNet group holds the document's formatting convention (confirmation, used once, prereg `prereg/round25_format_memory.md` saved first, result files saved on 2 Dec)

If the last group holds the convention, then putting new ordinary prose into wikitext formatting should create the effect. 16 passages from four novels not used before (Jane Eyre, Moby Dick, Frankenstein, The Picture of Dorian Gray), each as given and with a space put before punctuation and hyphens written as ` @-@ `. All seven models. Intervals are a bootstrap over 16 passages from 4 books and are too narrow.

| Model | Seen tokens, as given | Seen tokens, reformatted | Ratio | Punctuation, rise in last group's cost | Same for the first group | Word tokens, difference | Spaced comma, margin over plain comma | Margin lost, last group | Margin lost, first group |
|---|---|---|---|---|---|---|---|---|---|
| 275M | 0.38 | 0.87 | 2.3 | 1.80 | −0.06 | 0.01 | 1.73 | 3.97 | −0.28 |
| 450M | 0.26 | 1.02 | 3.9 | 2.76 | −0.07 | 0.00 | 3.63 | 6.36 | −0.89 |
| 810M | 0.25 | 1.20 | 4.8 | 3.42 | −0.06 | 0.01 | 3.07 | 7.41 | −0.28 |
| 1.4B | 0.15 | 1.32 | 8.5 | 4.31 | −0.02 | −0.01 | 5.39 | 10.43 | 0.47 |
| 2.7B | 0.09 | 0.51 | 5.9 | 1.61 | −0.04 | −0.03 | 5.38 | 7.16 | −0.63 |
| Qwen 0.8B | 0.04 | 0.52 | 14.2 | 1.75 | 0.04 | 0.00 | 2.97 | 5.07 | −1.38 |
| Qwen 2B | 0.03 | 0.40 | 13.4 | 1.34 | 0.03 | 0.00 | 5.16 | 6.35 | −1.20 |

- **G1 holds in all seven.** Reformatting the same passages raises the last group's cost on seen tokens 2.3 to 14 times (claimed at least 1.5).
- **G2 holds in all seven.** The rise on punctuation tokens is 1.34 to 4.31 nats (claimed at least 0.5).
- **G3 holds in all seven.** Word tokens differ by at most 0.03 nats (claimed under 0.1).
- **G4 holds in all seven.** The first group's cost on punctuation does not rise at all (−0.07 to 0.04).
- **G5 fails in two of seven, on its side conditions.** The main effect is there in every model. Shortening the last group takes 4.0 to 10.4 nats off the spaced form's margin, and the ordinary comma's probability goes from 0.01 to 0.04 up to 0.24 to 0.38. But in 275M the intact margin at the comma is 1.73 (claimed at least 2), which is the risk I had named. In 1.4B shortening the first group costs 1.03 nats of margin at the full stop (claimed under 1).
- **G6 holds in all seven.** On the passages as given, the rarest third of seen word tokens costs 0.31 to 0.62 nats more than the commonest third in Olmicro 275M to 1.4B, and 0.05 to 0.07 more in 2.7B and Qwen.
- **In Qwen, shortening the first group raises the margin** by 1.2 to 1.5 nats. I did not predict that and have no account of it.
- **Reading.** In all seven released models the last group of DeltaNet layers carries how the document is written, and the earlier groups do not. Take its longer memory away and the model writes ordinary punctuation into a document that uses another convention. This explains round 22. The Wikipedia effect was the wikitext format, and what remains on any text is a smaller effect on rare recurring words.
- **Limits.** One convention (wikitext spacing), which these models have surely seen often in training. One half-life. The "last group" is three or four layers and I have not narrowed it here.

## Round 26. Other formatting conventions (exploration, plan written at the end of `prereg/round25_format_memory.md` before it ran, result files saved on 2 Dec)

Round 25's fiction and round 22's code, each in two or three versions of the same passages. Cost of a 4-token half-life on the tokens that express the convention, from position 64 on, nats per token. "Last" and "first" are the last and first DeltaNet groups.

| Model | Curly quotes, last / first | Straight quotes, last / first | Hard line breaks, last / first | Tabs, last / first | 2 spaces, last / first | 4 spaces, last / first |
|---|---|---|---|---|---|---|
| 275M | 0.82 / 0.34 | 0.70 / 0.41 | 7.03 / 2.56 | 0.66 / 0.17 | 0.66 / 0.14 | 0.31 / 0.17 |
| 450M | 1.37 / 0.30 | 0.56 / 0.32 | 3.29 / 1.21 | 0.37 / 0.15 | 0.78 / 0.14 | 0.13 / 0.15 |
| 810M | 0.95 / 0.32 | 0.58 / 0.31 | 6.39 / 1.15 | 0.77 / 0.14 | 0.41 / 0.12 | 0.17 / 0.14 |
| 1.4B | 0.92 / 0.13 | 0.43 / 0.14 | 2.17 / 0.21 | 0.22 / 0.06 | 0.06 / 0.04 | 0.02 / 0.06 |
| 2.7B | 0.95 / 0.10 | 0.28 / 0.07 | 0.32 / 0.55 | 0.05 / 0.04 | 0.01 / 0.02 | 0.01 / 0.03 |
| Qwen 0.8B | 0.53 / 0.07 | 0.31 / 0.08 | 1.05 / 0.15 | 0.06 / 0.12 | 0.02 / 0.04 | 0.02 / 0.06 |
| Qwen 2B | 0.41 / 0.07 | 0.10 / 0.09 | 0.71 / 0.24 | 0.02 / 0.09 | 0.01 / 0.04 | 0.02 / 0.06 |

- **Quotes.** Curly quote tokens depend on the last group in all seven models (0.41 to 1.37 nats, 2.4 to 9.5 times the first group). Straight quotes depend on it less (0.10 to 0.70). Other tokens in the same passages cost 0.01 to 0.33.
- **Indentation.** Tabs and 2-space indents depend on the last group in the Olmicro models up to 1.4B, unevenly (0.06 to 0.78), and more than the usual 4 spaces do (0.02 to 0.31). In 2.7B and Qwen there is nothing (at most 0.06).
- **Hard line breaks.** These cost the most under last-group shortening (0.71 to 7.03 outside 2.7B), but the first group matters too in the small models (up to 2.56). Placing a line break means counting about 70 characters, which needs memory beyond 4 tokens wherever it is kept, so this is not a clean test of a convention.
- **Against what I expected.** I expected at least 0.5 nats and at least three times the first group, in Olmicro up to 1.4B, for each less usual version. Curly quotes meet the first part in all four and the second in two (275M gives 2.4 times and 810M 2.97). Line breaks meet the first in all four and the second in two. Tabs meet the first in two of four and 2 spaces in two of four.
- **Reading.** The last group's role is not limited to wikitext spacing, but nothing else is as clean. Quote style shows a smaller version of the same thing in every model. Indentation shows it only in the smaller Olmicro models. This is exploration on passages already used.

## Round 27a. Which layer and head hold the convention (exploration, expectations in `prereg/round27_locate.md`, result files saved on 2 Dec)

The owner said to carry on as a researcher and make the calls. Round 25's reformatted fiction again (16 passages, 896 tokens, already used). The measure is the margin log P(` ,`) − log P(`,`) at spaced commas plus the same for full stops. A 4-token half-life was applied to one DeltaNet layer at a time, then to one head at a time in the layer that lost most. Then a sweep of half-lives in that layer. Script `src/r27_locate.py`, summary `results/r27_summary.json` from `src/r27_analyse.py`.

| Model | Margin lost, whole last group | Per layer of the last group | Top layer's share | Top head, share of its layer | Half-life 16 / half-life 4 | Recovered at half-life 16, 64, 256 |
|---|---|---|---|---|---|---|
| 275M | 8.38 | L5 −0.59, L6 0.03, L7 0.47, **L8 7.77** | 0.93 | head 0, 1.05 | 0.70 | 0.38, 0.69, 0.91 |
| 450M | 13.44 | L10 −1.07, **L11 7.85**, L12 −0.44, L13 6.40 | 0.58 | head 1, 0.71 | 0.54 | 0.62, 0.82, 0.94 |
| 810M | 14.69 | L10 −0.70, L11 4.66, **L12 12.88**, L13 1.06 | 0.88 | head 2, 0.89 | 0.77 | 0.30, 0.61, 0.89 |
| 1.4B | 19.34 | L15 −0.22, L16 8.37, **L17 9.09**, L18 −0.18 | 0.47 | head 14, 1.02 | 0.88 | 0.15, 0.41, 0.75 |
| 2.7B | 12.89 | L25 1.17, L26 3.08, **L27 6.48**, L28 −0.45 | 0.50 | head 15, 0.94 | 0.83 | 0.24, 0.51, 0.80 |
| Qwen 0.8B | 10.00 | L20 0.61, **L21 6.61**, L22 4.45 | 0.66 | head 15, 0.72 | 0.75 | 0.31, 0.67, 0.91 |
| Qwen 2B | 11.67 | L20 0.52, **L21 8.05**, L22 5.96 | 0.69 | head 15, 0.69 | 0.81 | 0.24, 0.58, 0.86 |

"Recovered" is the share of the top layer's full-wipe loss that comes back when the layer is given that half-life.

- **L1 (one layer gives at least 60% of the group's effect, in five of seven models).** Failed. It holds in four (275M, 810M and both Qwen). In 450M, 1.4B and 2.7B two layers of the group share the effect about equally. The layers I named from round 21 were right as the top layer in six of seven. In 1.4B I named 16 and the top is 17, with 16 close behind.
- **L2 (a quarter of the heads give at least half of the layer's effect).** Held in all seven, and more sharply than I wrote. One head gives 0.69 to 1.05 of its layer's effect. The models have 8 or 16 heads per layer.
- **L3 (a 16-token half-life still removes at least half of what a 4-token one removes).** Held in all seven (0.54 to 0.88). The convention needs a long reach. A 16-token half-life gives back only 0.15 to 0.62 of what a wipe of that layer costs, and even 256 tokens gives back 0.75 to 0.94. For the memory as a whole (round 22) 16 tokens gave back 0.82 to 0.95.
- **Outside the last group.** In six models no layer outside the last group loses more than 0.92 (most lose nothing or gain a little). The exception is 2.7B, where layer 23, the last layer of the group before, loses 5.29, close to the top layer's 6.48. So in the largest model the convention is not confined to the last group. Round 25's wording "the earlier groups do not" was tested against the first group only and is too strong for 2.7B.
- **Reading.** The convention sits in one or two layers near the end of the DeltaNet stack, mostly in a single head, and it is a long-reach memory. Layer shares do not add up neatly, so "share" here is descriptive.

## Round 27b and 28, exploration. Transplanting the recurrent state (design in `prereg/round28_29_transplant.md`, result files saved on 2 Dec)

**L4 of round 27, done a cleaner way.** Prompt A is a 384-token prefix in a convention plus a short sentence opening that stops just before its comma or full stop. Prompt B is the same text in ordinary punctuation plus the same opening. In the run of B, chosen DeltaNet layers read the opening from the recurrent state A's prefix left behind. Outputs at prefix positions stay B's own, so every attention layer still sees the ordinary prefix. The measure is log P(convention token) − log P(ordinary token) for the next token, as a share of the gap between plain B and plain A. Round 25's 16 passages (used before), 8 comma openings and 4 full-stop openings. Script `src/r28_transplant.py <name> explore`, summary `results/r28_summary_explore.json`, figure `figures/fig11_transplant_explore.png`. 2.7B first ran out of GPU memory and was rerun with the saved states kept in main memory.

**Spaced convention (wikitext).**

| Model | Margin, plain / spaced run | Last group (95% interval) | Last group, other novel | Other novel's plain state | First group | All groups but last | All DeltaNet | Reverse | Top heads / top layer | P(convention token), plain → transplant (spaced run) |
|---|---|---|---|---|---|---|---|---|---|---|
| 275M | −9.2 / 2.1 | 0.77 (0.73 to 0.80) | 0.78 | 0.01 | 0.00 | 0.00 | 0.77 | 0.53 | 0.63 / 0.63 | 0.00003 → 0.11 (0.27) |
| 450M | −9.7 / 4.2 | 0.83 (0.81 to 0.85) | 0.85 | 0.00 | 0.00 | 0.00 | 0.86 | 0.79 | 0.43 / 0.43 | 0.00002 → 0.24 (0.31) |
| 810M | −9.0 / 3.8 | 0.88 (0.87 to 0.89) | 0.88 | 0.00 | 0.00 | 0.00 | 0.90 | 0.79 | 0.53 / 0.53 | 0.00003 → 0.24 (0.30) |
| 1.4B | −9.7 / 5.1 | 0.83 (0.81 to 0.85) | 0.84 | 0.00 | 0.00 | 0.03 | 0.90 | 0.87 | 0.24 / 0.26 | 0.00002 → 0.27 (0.32) |
| 2.7B | −9.5 / 4.6 | 0.51 (0.49 to 0.54) | 0.53 | 0.00 | 0.00 | 0.24 | 0.84 | 0.51 | 0.09 / 0.15 | 0.00003 → 0.04 (0.35) |
| Qwen 0.8B | −9.2 / 3.3 | 0.77 (0.74 to 0.78) | 0.77 | 0.00 | 0.00 | 0.05 | 0.84 | 0.59 | 0.36 / 0.35 | 0.00002 → 0.15 (0.26) |
| Qwen 2B | −9.1 / 5.4 | 0.70 (0.68 to 0.72) | 0.72 | 0.00 | 0.00 | 0.07 | 0.81 | 0.58 | 0.34 / 0.34 | 0.00002 → 0.16 (0.26) |

"Reverse" is the share of the gap removed when the plain run's last-group state is put into the spaced run. "Top heads / top layer" compares the top quarter of heads of round 27a's top layer with that whole layer.

**Tilde convention (made up, every comma written as ` ~`).**

| Model | Margin, plain / tilde run | Last group | Last group, other novel | Other novel's plain state | First group | All DeltaNet | P(` ~`) after the transplant (tilde run) |
|---|---|---|---|---|---|---|---|
| 275M | −14.7 / 0.1 | 0.31 | 0.31 | 0.00 | 0.00 | 0.32 | 0.0000 (0.26) |
| 450M | −15.2 / −1.1 | 0.80 | 0.82 | 0.00 | 0.00 | 0.86 | 0.0109 (0.12) |
| 810M | −16.1 / −0.4 | 0.67 | 0.69 | 0.00 | 0.00 | 0.71 | 0.0037 (0.12) |
| 1.4B | −15.3 / 0.8 | 0.72 | 0.72 | 0.00 | 0.00 | 0.85 | 0.0215 (0.28) |
| 2.7B | −16.3 / 3.5 | 0.30 | 0.31 | 0.00 | 0.00 | 0.76 | 0.0001 (0.28) |
| Qwen 0.8B | −14.8 / 1.2 | 0.33 | 0.33 | 0.00 | 0.00 | 0.57 | 0.0001 (0.26) |
| Qwen 2B | −14.8 / 4.3 | 0.25 | 0.25 | 0.00 | 0.00 | 0.57 | 0.0000 (0.36) |

- **L4 (one layer's transplant moves at least 30%, the first group under 5%).** Held in six of seven for the top layer of round 27a (0.26 to 0.63, with 1.4B at 0.26 just under and 2.7B at 0.15). The first group moves nothing in any model. My worry that attention would re-read the convention from the prefix was wrong for the spaced convention.
- **The state is enough.** Giving a plain document the last group's memory of a spaced document moves 0.70 to 0.88 of the preference in six models and 0.51 in 2.7B. The probability of the spaced token goes from about 0.00002 to 0.11 to 0.27, close to its value in the true spaced run (0.26 to 0.32), except in 2.7B (0.04).
- **It is not tied to the document.** The same state taken from a different novel does just as well (0.53 to 0.88), and that novel's plain state does nothing (0.00 to 0.01).
- **2.7B again spreads it wider.** There the groups before the last carry 0.24 and all DeltaNet layers together 0.84. This matches layer 23 in round 27a.
- **The made-up convention moves less.** In log-margin terms the last group carries 0.67 to 0.80 in 450M, 810M and 1.4B and 0.25 to 0.33 in the other four. In probability the transplant gives at most 0.02 against 0.12 to 0.36 in the true tilde run. So a convention the model has not met in training is mostly re-read from the text by other routes, and the state holds only part of it. The tilde margin also shares log P(`,`) with the spaced one, so part of its movement need not be specific to the tilde.
- **Lesion and transplant do not rank layers the same way.** In 2.7B layer 28 moves 0.29 by transplant yet a 4-token half-life there cost nothing in round 27a. A layer with a short memory that is kept topped up by the layers below it would behave like this. So the transplant shows the state is sufficient over the next few tokens. It does not show which layer keeps the convention for hundreds of tokens. Round 27a's half-life sweep is the evidence for that.

## Round 29, exploration. The convention as a fixed component of the memory (result files saved on 2 Dec)

D is the mean of (state after the convention prefix − state after the plain prefix) for the last group, fitted on 8 of round 25's passages and added to the plain run's state on the other 8, then the halves swapped. Script `src/r29_component.py <name> explore`, summary `results/r29_summary_explore.json`.

| Model | Add spaced D | Rank 1 / 4 / 8 per head | Subtract D from the spaced run | P(` ,`) with spaced D / with tilde D | Rise in log P(` ,`), spaced D / tilde D | Add tilde D (tilde margin) | P(` ~`) with tilde D | Top head's half-life in tokens |
|---|---|---|---|---|---|---|---|---|
| 275M | 0.74 | 0.66 / 0.72 / 0.73 | 0.52 | 0.14 / 0.00045 | 8.0 / 2.2 | 0.29 | 0.0000 | 680 (rank 1 of 8) |
| 450M | 0.83 | 0.51 / 0.75 / 0.79 | 0.80 | 0.32 / 0.00021 | 10.1 / 2.6 | 0.79 | 0.0086 | 160 (rank 6 of 8) |
| 810M | 0.88 | 0.52 / 0.85 / 0.88 | 0.77 | 0.33 / 0.00050 | 10.0 / 3.0 | 0.66 | 0.0022 | 644 (rank 1 of 16) |
| 1.4B | 0.84 | 0.52 / 0.83 / 0.84 | 0.83 | 0.39 / 0.00007 | 10.9 / 1.8 | 0.71 | 0.0157 | 221 (rank 8 of 16) |
| 2.7B | 0.50 | 0.37 / 0.49 / 0.50 | 0.50 | 0.05 / 0.00009 | 7.4 / 1.1 | 0.28 | 0.0001 | 137 (rank 3 of 16) |
| Qwen 0.8B | 0.77 | 0.31 / 0.76 / 0.76 | 0.58 | 0.20 / 0.00018 | 9.3 / 2.2 | 0.33 | 0.0000 | 595 (rank 2 of 16) |
| Qwen 2B | 0.70 | 0.28 / 0.69 / 0.70 | 0.59 | 0.22 / 0.00022 | 9.5 / 2.4 | 0.25 | 0.0000 | 464 (rank 3 of 16) |

- **A fixed component does the same job as a transplant.** Adding the average difference from other passages moves as much as transplanting the whole state from the matching document (0.50 to 0.88 against 0.51 to 0.88). The convention is stored the same way whatever the document says.
- **It is low rank.** Four directions per head give nearly all of it. One direction gives 0.28 to 0.66.
- **It is mostly specific.** The tilde component raises log P(` ,`) by 1.1 to 3.0 nats where the spaced one raises it by 7.4 to 10.9. The shared part is probably "punctuation stands apart from the word here", since both conventions put a space first. I have not tested that.
- **Half-lives.** The head that matters has a natural half-life of 137 to 680 tokens. The reviewer showed this measure reads too short (it includes the first tokens of a prefix, where the gates decay hard), so a second measure from position 64 on was added for the confirmation.
- **Independent code review** during these runs (tests in `review/round28_29/`). No error that changes a share. Both scripts were reproduced by a second route to within 0.00001. Its points are recorded at the end of `prereg/round28_29_transplant.md`.

## Round 28, confirmation. The transplant on new novels (claims T1 to T9 at the end of `prereg/round28_29_transplant.md`, result files saved on 2 Dec)

24 passages from six novels no model in this project had seen (Gutenberg 1661, 219, 120, 35, 768, 215), all seven models, the script unchanged from the exploration except that 2.7B keeps its saved states in main memory. The claims were written before any model saw these passages, and before 2.7B's own exploration was in. Judged by `src/r28_29_judge.py` (`results/r28_29_judgement.json`), summary `results/r28_summary_confirm.json`, figure `figures/fig11_transplant.png`.

**Spaced convention.**

| Model | Margin, plain / spaced run | Last group (95% interval) | Last group, other novel | Other novel's plain state | First group | All groups but last | All DeltaNet | Reverse | Top heads / top layer | P(convention token), plain → transplant (spaced run) |
|---|---|---|---|---|---|---|---|---|---|---|
| 275M | −9.1 / 2.6 | 0.78 (0.76 to 0.79) | 0.79 | 0.00 | 0.00 | 0.00 | 0.78 | 0.56 | 0.63 / 0.63 | 0.00003 → 0.13 (0.25) |
| 450M | −9.6 / 4.7 | 0.85 (0.83 to 0.86) | 0.86 | 0.00 | 0.00 | 0.00 | 0.87 | 0.80 | 0.43 / 0.43 | 0.00002 → 0.24 (0.29) |
| 810M | −9.1 / 3.9 | 0.87 (0.86 to 0.88) | 0.88 | 0.00 | 0.00 | 0.00 | 0.89 | 0.79 | 0.53 / 0.54 | 0.00003 → 0.23 (0.29) |
| 1.4B | −9.5 / 5.3 | 0.84 (0.82 to 0.85) | 0.85 | 0.01 | 0.00 | 0.03 | 0.90 | 0.86 | 0.26 / 0.28 | 0.00002 → 0.26 (0.30) |
| 2.7B | −9.5 / 5.1 | 0.49 (0.47 to 0.51) | 0.51 | 0.01 | 0.00 | 0.23 | 0.84 | 0.51 | 0.09 / 0.15 | 0.00002 → 0.03 (0.32) |
| Qwen 0.8B | −9.3 / 3.3 | 0.76 (0.74 to 0.77) | 0.76 | 0.00 | 0.00 | 0.05 | 0.83 | 0.57 | 0.36 / 0.36 | 0.00002 → 0.12 (0.24) |
| Qwen 2B | −9.4 / 5.6 | 0.69 (0.68 to 0.71) | 0.70 | 0.00 | 0.00 | 0.06 | 0.81 | 0.58 | 0.33 / 0.33 | 0.00002 → 0.13 (0.24) |

**Tilde convention.**

| Model | Margin, plain / tilde run | Last group | Last group, other novel | Other novel's plain state | First group | All DeltaNet | P(` ~`) after the transplant (tilde run) |
|---|---|---|---|---|---|---|---|
| 275M | −14.7 / −0.2 | 0.30 | 0.32 | 0.00 | 0.00 | 0.31 | 0.0000 (0.19) |
| 450M | −15.4 / −0.9 | 0.80 | 0.82 | 0.00 | 0.00 | 0.86 | 0.0105 (0.10) |
| 810M | −16.2 / −0.5 | 0.66 | 0.69 | 0.00 | 0.00 | 0.69 | 0.0023 (0.10) |
| 1.4B | −15.3 / 0.5 | 0.75 | 0.76 | 0.01 | 0.00 | 0.87 | 0.0160 (0.21) |
| 2.7B | −15.9 / 2.4 | 0.35 | 0.37 | 0.00 | 0.00 | 0.73 | 0.0002 (0.22) |
| Qwen 0.8B | −14.3 / 2.0 | 0.33 | 0.33 | 0.00 | 0.00 | 0.58 | 0.0001 (0.27) |
| Qwen 2B | −14.3 / 4.2 | 0.25 | 0.26 | 0.00 | 0.00 | 0.58 | 0.0001 (0.34) |

**The claims.**
- **T1 (spaced, last group at least 0.60).** Held in six of seven (0.69 to 0.87). Failed in 2.7B (0.49).
- **T2 (from another novel, at least 0.60 and within 0.08 of the same document).** Held in six of seven (0.70 to 0.88). In 2.7B it is 0.51, within 0.02 of the same-document value but under the 0.60 line.
- **T3 (controls within 0.05, both conventions).** Held in all seven. The largest control value is 0.006.
- **T4 (the top quarter of heads carry the top layer's effect).** Held in six of seven. Failed in 2.7B (0.09 of the layer's 0.15, other heads 0.06).
- **T5 (probability of the convention token at least 0.08).** Held in six of seven (0.12 to 0.26, from about 0.00002). Failed in 2.7B (0.03).
- **T6 (tilde, at least 0.20 everywhere, at least 0.55 in 450M, 810M and 1.4B, under 0.45 in 275M and Qwen).** Held in all seven.
- **T7 (reverse removes at least 0.40).** Held in all seven (0.51 to 0.86).
- **T8 (groups before the last move at most 0.10, except in 2.7B where they move the most).** Held in all seven. 2.7B gives 0.23 and the others at most 0.06.
- **T9 (identity check under 0.001).** Held by the letter in the three float32 models (0.00004 to 0.00006). In the four bfloat16 models the largest difference over the whole vocabulary is 0.25 to 0.45, which I had noted before the run would happen by rounding. The identity row's share of the margin is 0.00 in all seven for both conventions.

- **Reading.** In six released models, a plain document that is given the last DeltaNet group's memory of a spaced document moves 0.69 to 0.87 of the way to writing spaced punctuation, and the probability of the spaced token goes from about 2 in 100,000 to roughly half of what the true spaced document gives. The memory can come from a different novel. Another novel's plain memory and the first group's memory do nothing. The numbers on new novels are within 0.03 of the exploration in every model.
- **2.7B is different, as round 27a said it would be.** Its last group carries about half, the groups before it carry 0.23, and all DeltaNet layers together carry 0.84, the same as in the other models. So the claim that holds for all seven is "the DeltaNet recurrent state carries the convention" (all DeltaNet 0.78 to 0.90). "The last group carries it" holds for six.
- **The made-up convention.** In log-margin terms the pattern of the exploration repeated exactly (0.66 to 0.80 in three models, 0.25 to 0.35 in four). In probability the transplant gives at most 0.016 where the true tilde run gives 0.10 to 0.34. So for a convention the model has just met, the state carries a signal in the right direction but most of the behaviour comes from elsewhere, presumably attention reading the tildes in the prefix.
- **Commas and full stops** behave alike (0.70 to 0.89 for commas, 0.69 to 0.83 for full stops, outside 2.7B).

## Round 29, confirmation. The convention as a fixed component (claims U1 to U6, result files saved on 2 Dec)

D was fitted on round 25's 16 passages (four novels) and added to the plain run's last-group state on the 24 new passages (six other novels). A check before the run showed that the lighter version of the script reproduces the saved 275M exploration to within 0.0001. Summary `results/r29_summary_confirm.json`.

| Model | Add spaced D (95% interval) | Rank 1 / 4 / 8 per head | Subtract D from the spaced run | P(` ,`) with spaced D / with tilde D | Rise in log P(` ,`), spaced D / tilde D | Add tilde D (tilde margin) | P(` ~`) with tilde D | Top head's half-life, as claimed / from position 64 |
|---|---|---|---|---|---|---|---|---|
| 275M | 0.72 (0.70 to 0.74) | 0.66 / 0.71 / 0.71 | 0.52 | 0.14 / 0.00031 | 7.9 / 2.0 | 0.31 | 0.0000 | 677 / 1,322 |
| 450M | 0.84 (0.81 to 0.86) | 0.50 / 0.77 / 0.81 | 0.71 | 0.31 / 0.00016 | 10.1 / 2.4 | 0.81 | 0.0097 | 161 / 1,610 |
| 810M | 0.90 (0.88 to 0.92) | 0.54 / 0.88 / 0.89 | 0.79 | 0.32 / 0.00051 | 9.9 / 3.0 | 0.66 | 0.0016 | 594 / 1,638 |
| 1.4B | 0.87 (0.85 to 0.90) | 0.54 / 0.86 / 0.87 | 0.84 | 0.38 / 0.00007 | 10.6 / 1.8 | 0.73 | 0.0112 | 231 / 837 |
| 2.7B | 0.48 (0.45 to 0.52) | 0.34 / 0.47 / 0.48 | 0.51 | 0.04 / 0.00007 | 7.2 / 0.8 | 0.33 | 0.0002 | 122 / 443 |
| Qwen 0.8B | 0.78 (0.76 to 0.81) | 0.32 / 0.77 / 0.77 | 0.56 | 0.17 / 0.00013 | 9.2 / 2.0 | 0.31 | 0.0000 | 595 / 1,644 |
| Qwen 2B | 0.71 (0.69 to 0.73) | 0.28 / 0.71 / 0.71 | 0.60 | 0.19 / 0.00016 | 9.6 / 2.3 | 0.24 | 0.0000 | 514 / 1,578 |

- **U1 (adding D moves at least 0.60).** Held in six of seven (0.71 to 0.90). Failed in 2.7B (0.48), as the note added before the run expected.
- **U2 (rank 4 per head gives at least 0.85 of the full D, rank 1 gives less).** Held in all seven (rank 4 gives 0.92 to 0.99 of the full effect).
- **U3 (specific in probability).** Held in six of seven. The spaced D gives P(` ,`) of 0.14 to 0.38 and the tilde D leaves it at 0.0005 or less. The rise in log P(` ,`) is 3.4 to 5.8 times larger for the spaced D. 2.7B fails on the first part only (0.04).
- **U4 (subtracting D removes at least 0.40).** Held in all seven (0.51 to 0.84).
- **U5 (tilde D, at least 0.20, and at least 0.55 in 450M, 810M and 1.4B).** Held in all seven. In probability it gives at most 0.011.
- **U6 (the top head's half-life is at least 150 tokens).** Held in six of seven by the measure I claimed it on (161 to 677). 2.7B gives 122. By the measure added after the review (from position 64 on) every model is far above the line (443 to 1,644), so the miss in 2.7B comes from the biased measure.
- **Reading.** The convention is stored as the same low-rank pattern whatever the document says. A pattern averaged over four novels and added to the memory of six other novels does what a full transplant does, and removing it from a spaced document takes away half or more of the convention. This is the result I think is new in kind. It says the last group's state keeps a small document-level code for "how this text is written", separate from what the text is about.
- **Limit.** D was fitted and used at one prefix length (384 tokens). The tilde component has the same form but, as in round 28, changes probabilities very little.

## Round 30, exploration. Free writing after a transplant (design and claims in `prereg/round28_29_transplant.md`, result files saved on 2 Dec)

The next-token measure of round 28 cannot say whether a transplanted convention lasts. Here the model writes 40 tokens greedily after the 384-token prefix and the seed word " The". 8 of round 25's passages. Counted are punctuation marks written with a space in front and without. Script `src/r30_generate.py <name> explore`.

| Model | Spaced run | Plain run | Plain run, last group's state from the spaced run | The same from another novel | Another novel's plain state | Spaced run, last group's state from the plain run |
|---|---|---|---|---|---|---|
| 275M | 26 / 0 | 0 / 38 | 51 / 0 | 61 / 13 | 0 / 30 | 0 / 34 |
| 450M | 26 / 0 | 0 / 41 | 53 / 0 | 41 / 0 | 0 / 32 | 0 / 31 |
| 810M | 32 / 1 | 0 / 35 | 51 / 4 | 82 / 2 | 0 / 38 | 0 / 30 |
| 1.4B | 33 / 0 | 0 / 32 | 36 / 0 | 64 / 1 | 0 / 40 | 0 / 28 |
| 2.7B | 38 / 0 | 0 / 36 | 0 / 34 | 0 / 34 | 0 / 41 | 4 / 31 |
| Qwen 0.8B | 31 / 0 | 0 / 30 | 32 / 8 | 17 / 13 | 0 / 43 | 0 / 33 |
| Qwen 2B | 29 / 1 | 0 / 36 | 28 / 11 | 18 / 14 | 0 / 35 | 0 / 39 |

- **The convention lasts in free writing.** In 275M to 1.4B the plain document with the transplanted memory writes almost only spaced punctuation over 40 tokens (36 to 53 spaced marks against 0 to 4 ordinary ones). In Qwen it does so in 6 of 8 passages. Once the model has written one spaced mark its own text keeps the convention going, so the outcome per passage is close to all or nothing.
- **An example (450M, one passage).** The plain run wrote "poor fellow was a very good man, and I think he was a good man, but he was a very poor man, and ...". With the transplant it wrote "poor fellow was a very good man , and I think he was a very good man ; but he was a very poor man ; he was ...". The spaced run with the plain memory writes "poor girl is a very good girl, and I am sure she will be a good one, if she is not too much confined."
- **The reverse flips every model.** A spaced document given the plain document's last-group memory writes ordinary punctuation in all seven (0 to 4 spaced marks against 28 to 39 ordinary), 2.7B included. So the last group's state is needed for writing in the convention in every model, and it is enough in six.
- **2.7B does not flip forward.** The last group's memory alone changes nothing in its free writing, which fits a 0.49 share and a probability of 0.03 in round 28.
- **The other novel's memory brings its subject with it.** With the state from a passage of Moby-Dick the 450M model, continuing a passage of another novel, wrote "whaleman , who was a friend of the family , was a great admirer of the whale". The last group's state carries what the text is about as well as how it is written. One example, not a measurement.
- **Controls.** Another novel's plain memory never produced a spaced mark (0 against 30 to 43).

## Round 30, confirmation. Free writing on the new novels (claims V1 to V7, result files saved on 2 Dec)

12 of the 24 new passages (two per novel), 40 tokens of greedy writing each, all seven models. Two rows were added to the script after the exploration and rehearsed on two passages only (the fixed component D of round 29 added to the plain run, and subtracted from the spaced run). These passages had been used for the next-token measure in rounds 28 and 29, but no free writing from them had been seen. Judged by `src/r30_judge.py` (`results/r30_judgement.json`). Counts are punctuation marks with a space in front / without, and in brackets the passages where the spaced kind is in the majority.

| Model | Spaced run | Plain run | Transplant | From another novel | Other novel's plain state | Reverse | Plain + D | Spaced − D |
|---|---|---|---|---|---|---|---|---|
| 275M | 62 / 1 | 0 / 65 | 117 / 6 (11 of 12) | 123 / 28 (9 of 12) | 0 / 77 | 0 / 53 | 91 / 18 (9 of 12) | 0 / 53 |
| 450M | 49 / 0 | 0 / 51 | 132 / 4 (12 of 12) | 111 / 2 (11 of 11) | 0 / 53 | 0 / 50 | 109 / 9 (12 of 12) | 0 / 45 |
| 810M | 49 / 1 | 0 / 52 | 63 / 2 (12 of 12) | 82 / 0 (12 of 12) | 0 / 60 | 0 / 56 | 71 / 6 (12 of 12) | 0 / 54 |
| 1.4B | 59 / 0 | 0 / 59 | 100 / 0 (12 of 12) | 91 / 0 (11 of 11) | 0 / 53 | 0 / 52 | 66 / 2 (12 of 12) | 0 / 56 |
| 2.7B | 48 / 0 | 0 / 51 | 3 / 46 (0 of 12) | 2 / 43 (0 of 12) | 0 / 52 | 2 / 47 | 0 / 47 (0 of 12) | 6 / 50 |
| Qwen 0.8B | 59 / 1 | 0 / 50 | 63 / 26 (6 of 12) | 22 / 37 (2 of 12) | 0 / 51 | 0 / 48 | 12 / 37 (3 of 12) | 8 / 45 |
| Qwen 2B | 55 / 0 | 0 / 53 | 46 / 27 (7 of 12) | 41 / 26 (5 of 12) | 0 / 58 | 0 / 57 | 21 / 40 (3 of 12) | 8 / 50 |

- **V1 (plain run at most 0.05 spaced, spaced run at least 0.90).** Held in all seven.
- **V2 (transplant, share at least 0.85 in 275M to 1.4B and 0.55 in Qwen, and a majority of passages).** Held in five of six. The four Olmicro models give 0.95 to 1.00 and flip 11 or 12 of 12 passages. Qwen 2B gives 0.63 and 7 of 12. Qwen 0.8B gives 0.71 but flips exactly 6 of 12, which is not a majority, so it fails.
- **V3 (control at most 0.05).** Held in all seven. Another novel's plain state never produced a spaced mark.
- **V4 (from another novel, at least 0.50 in 275M to 1.4B and 0.30 in Qwen).** Held in all six (0.81 to 1.00, and 0.37 and 0.61).
- **V5 (reverse at most 0.15).** Held in all seven. A spaced document with the plain document's last-group state writes ordinary punctuation, 0 spaced marks in six models and 2 against 47 in 2.7B.
- **V6 (2.7B does not flip forward).** Held (3 against 46).
- **V7 (the fixed component, a guess not seen in exploration).** Held in four of six. In 275M to 1.4B adding D flips free writing (0.83 to 0.97, 9 to 12 of 12 passages) and subtracting it removes the convention completely (0 spaced marks). In Qwen adding D gives only 0.24 and 0.34 (3 of 12 passages), under my line of 0.40. Subtracting it works there too (8 against 45 and 8 against 50).
- **An example (810M, a passage of Conan Doyle).** The plain run wrote "... Roylott has been very kind to me, and I have been able to pay him my debt." With the transplant it wrote "... Roylott has been very kind to me , and I have been able to do what I had hoped to do .” “Very well ,” said Holmes , ...". With the fixed component added it wrote "... has been very kind to me , and I have been able to do what I had hoped to do .” “Ah , yes , Miss Stoner , ...". The spaced run with D taken out writes the plain run's sentence with ordinary commas.
- **Reading.** In the four Olmicro models up to 1.4B the last group's recurrent state decides which punctuation convention the model writes in, in both directions, from the matching document, from another novel, or from a fixed pattern fitted on other novels. In the two Qwen models it decides it in the direction of losing the convention every time, and in the direction of gaining it in about half of the passages. In 2.7B the last group is needed (the reverse flips) but is not enough.
- **Limits.** Greedy writing, 40 tokens, 12 passages. Once a mark of one kind is written the model's own text supports that kind, so passages go nearly all one way and the per-passage counts are the fairer number. 2.7B was not tested with all DeltaNet layers transplanted in free writing.

## Rounds 31 and 32, exploration. Two closing runs (design in `prereg/round31_32_closing.md` saved on 2 Dec before the result files, which were saved on 2 and 3 Dec)

Two gaps were left after round 30. The largest model did not fit the "last group" story, and everything rested on one familiar convention. Both scripts use the transplant machinery of round 29 (`src/r29_common.py`) and were rehearsed on 275M and 2.7B first. Passages are round 25's, already used.

- **Round 31, Olmicro 2.7B (`src/r31_groups.py`, 16 passages).** Last group alone 0.51 of the gap. Second-to-last group alone 0.22. The two together 0.81 [0.79, 0.82]. Last three groups 0.84, all DeltaNet layers 0.84, everything outside the last two groups 0.004. From another novel the last two groups move 0.85, and another novel's plain state −0.001. P(spaced token) reaches 0.26 with the last two groups (true spaced document 0.35, plain 0.00003). The reverse with the last two groups removes 0.77.
- **Round 31, free writing (8 passages).** Last two groups 33 spaced marks against 6, 7 of 8 passages mostly spaced. From another novel 34 against 1, 8 of 8. Last group alone 0 against 34. Another novel's plain state 0 against 34. The reverse 0 against 37.
- **Round 32, curly against straight quote marks (`src/r32_quotes.py`, 13 of 16 passages had at least 8 curly marks in the prefix).** The last group alone moves 0.83, 0.90, 0.78, 0.91, 0.93 (2.7B), 0.88, 0.86 (Qwen 2B). Another novel's curly state 0.80 to 0.93. Another novel's straight state −0.02 to 0.004. First group at most 0.004. P(curly token) with the transplant 0.51 to 0.61, against 0.54 to 0.62 in the true curly document and 0.002 to 0.015 in the straight one. The reverse removes 0.75 to 0.95. Speech tags 0.71 to 0.93, apostrophes 0.89 to 0.94.
- **Round 32, free writing (6 passages, seed " He said,").** After the transplant no model wrote a straight mark (12 to 27 curly marks each). After the control and after the reverse no model wrote a curly mark.
- **Different from the spaced convention in two ways.** The transplant gives nearly the whole probability here (0.93 to 0.99 of the true document's), where for spaced punctuation it gave about half. And in 2.7B the last group alone carries it (0.93), where for spaced punctuation it carried half. So where a convention sits in the stack depends on the convention, not only on the model.
- **Unplanned.** With another novel's last-group state the 40 written tokens were the same words whether the donor was curly or straight. The state steers content as well as convention. Round 29's fixed component separates the two and was not rerun here.
- **A wrong guess of mine.** The rehearsal showed a single opening mark and I took it for a book that marks speech with single marks. No book in the set does. Noted in the prereg, and no claim rests on the four-mark readout.
- **Claims** W1 to W6 and Q1 to Q8 were saved, and then the confirmation started as unit `olmicro-r31c` on 24 passages from six novels downloaded for this round (`src/r31_prep_texts.py`).

## Rounds 31 and 32, confirmation (one shot, unit `olmicro-r31c`, started on 3 Dec)

24 passages from six novels downloaded for this round and not used before (Gutenberg 145, 110, 45, 2641, 1695, 514, four windows each). All 24 qualified in every model for both runs. The claims and the notes from the code review were both saved before any confirmation number was read. `src/r31_32_judge.py` judges them and writes `results/r31_32_judgement.json`. **All 14 claims held.**

**Round 31, Olmicro 2.7B, spaced punctuation.**

| State taken from | Share of the gap | 95% interval | P(spaced token) |
|---|---|---|---|
| last group | 0.503 | 0.49 to 0.52 | 0.032 |
| second-to-last group alone | 0.250 | 0.23 to 0.26 | 0.003 |
| last two groups | 0.841 | 0.83 to 0.85 | 0.223 |
| last three groups | 0.862 | 0.85 to 0.87 | 0.240 |
| all DeltaNet layers | 0.863 | 0.85 to 0.87 | 0.238 |
| all DeltaNet layers outside the last two groups | 0.001 | 0.00 to 0.00 | 0.000 |
| first group | −0.001 | | 0.000 |
| another novel, spaced, last two groups | 0.867 | 0.83 to 0.91 | 0.239 |
| another novel, spaced, all DeltaNet layers | 0.897 | 0.85 to 0.94 | 0.265 |
| another novel, plain, last two groups | −0.006 | −0.03 to 0.01 | 0.000 |
| another novel, plain, all DeltaNet layers | −0.013 | −0.04 to 0.01 | 0.000 |
| reverse (plain state into the spaced document), last group | 0.509 | 0.50 to 0.52 | |
| reverse, last two groups | 0.777 | 0.76 to 0.80 | |
| reverse, all DeltaNet layers | 0.786 | 0.77 to 0.81 | |

The true spaced document gives P(spaced token) 0.274 and the plain one 0.00003. The last two groups are layers 20 to 23 and 25 to 28.

Free writing, 12 passages, 40 greedy tokens. Spaced marks against ordinary marks, then passages mostly spaced.

| Run | Marks | Passages mostly spaced |
|---|---|---|
| spaced document | 46 / 0 | 12 of 12 |
| plain document | 0 / 51 | 0 |
| plain + last group | 0 / 49 | 0 |
| plain + last two groups | 67 / 6 | 11 |
| plain + all DeltaNet layers | 48 / 5 | 12 |
| plain + another novel's last two groups | 96 / 1 | 12 |
| plain + another novel's all DeltaNet layers | 43 / 5 | 10 |
| plain + another novel's plain state, all DeltaNet layers | 0 / 54 | 0 |
| spaced + plain state in the last two groups | 0 / 53 | 0 (12 mostly ordinary) |
| spaced + plain state in all DeltaNet layers | 0 / 57 | 0 (12 mostly ordinary) |

- **W1 (last two at least 0.70, interval clear of the last group's).** Held. 0.841 with lower end 0.83, against 0.503 with upper end 0.52.
- **W2 (last two at least 0.90 of all DeltaNet).** Held. 0.841 against 0.863, a ratio of 0.97.
- **W3 (another novel at least 0.65, controls at most 0.05 in size).** Held. 0.867, −0.006 and 0.001.
- **W4 (P(spaced) at least 0.10).** Held. 0.223, which is 0.82 of the true spaced document's 0.274.
- **W5 (free writing).** Held. 11 and 12 of 12 passages, the plain control 0, the last group alone 0. The control row is another novel's plain state in all DeltaNet layers, as noted in the prereg.
- **W6 (reverse at least 0.60 and 10 of 12 passages).** Held. 0.777 and 12 of 12.
- **A caution on the mark counts.** In the row with another novel's last two groups one passage wrote a run of spaced full stops (26 marks), so 96 overstates it. Every one of the 12 passages still went mostly spaced, and the passage count is the fairer number.

**Round 32, curly against straight quote marks, all seven models.** Order 275M, 450M, 810M, 1.4B, 2.7B, Qwen 0.8B, Qwen 2B.

| Measure | 275M | 450M | 810M | 1.4B | 2.7B | Qwen 0.8B | Qwen 2B |
|---|---|---|---|---|---|---|---|
| last group, same text | 0.848 | 0.924 | 0.832 | 0.919 | 0.958 | 0.888 | 0.858 |
| passages above 0.5 | 24 of 24 | 24 | 24 | 24 | 24 | 24 | 24 |
| all DeltaNet layers | 0.848 | 0.924 | 0.831 | 0.921 | 0.961 | 0.890 | 0.862 |
| last group, another novel (curly) | 0.852 | 0.936 | 0.828 | 0.922 | 0.955 | 0.883 | 0.849 |
| last group, another novel (straight) | 0.008 | 0.004 | 0.003 | 0.005 | 0.008 | −0.006 | 0.001 |
| first group | 0.002 | −0.000 | 0.002 | 0.002 | 0.001 | 0.000 | −0.000 |
| reverse, last group | 0.834 | 0.966 | 0.790 | 0.874 | 0.929 | 0.856 | 0.843 |
| reverse, another novel's straight state | 0.834 | 0.969 | 0.791 | 0.868 | 0.926 | 0.859 | 0.843 |
| speech tags only | 0.816 | 0.903 | 0.763 | 0.923 | 0.943 | 0.886 | 0.835 |
| apostrophes only | 0.892 | 0.956 | 0.922 | 0.914 | 0.979 | 0.892 | 0.889 |
| P(curly), true curly document | 0.606 | 0.597 | 0.614 | 0.617 | 0.633 | 0.569 | 0.584 |
| P(curly), straight document | 0.003 | 0.002 | 0.001 | 0.001 | 0.001 | 0.003 | 0.001 |
| P(curly), straight + last group | 0.594 | 0.593 | 0.591 | 0.612 | 0.628 | 0.565 | 0.566 |
| free writing, curly / straight marks, straight + last group | 50 / 0 | 44 / 0 | 48 / 0 | 67 / 0 | 52 / 0 | 73 / 0 | 65 / 0 |
| same, another novel's curly state | 50 / 0 | 46 / 0 | 56 / 0 | 58 / 0 | 46 / 0 | 65 / 0 | 69 / 0 |
| same, another novel's straight state | 0 / 46 | 0 / 48 | 0 / 44 | 0 / 48 | 0 / 45 | 0 / 64 | 0 / 58 |
| reverse (curly + straight state) | 0 / 38 | 0 / 46 | 0 / 42 | 0 / 59 | 0 / 45 | 0 / 64 | 0 / 60 |

- **Q1 to Q7.** Each held in all seven models. Q1 last group 0.83 to 0.96, every passage above 0.5. Q2 another novel 0.83 to 0.96. Q3 straight control at most 0.008 in size and first group at most 0.002. Q4 the transplant gives 0.96 to 0.99 of the true curly document's probability. Q5 reverse 0.79 to 0.97. Q6 speech tags 0.76 to 0.94 and apostrophes 0.89 to 0.98. Q7 in free writing no straight mark after the transplant and no curly mark after the control or the reverse, in any model.
- **Q8 (2.7B needs only the last group for quotes, though two groups for spaced punctuation).** Held. 0.958 for quotes with the last group alone, against 0.503 for spaced punctuation.
- **In free writing, passages that went neither way.** With another novel's curly state in 275M two of 12 passages wrote no quote mark at all. One passage did so in 275M's control row and one in Qwen 0.8B's reverse row. None went the wrong way.

**The built-in check.** The row that passes the plain run through the patch path with its own state moved the measured share by at most 0.001. The largest change of any log-probability over the whole vocabulary was below 0.0001 in the three float32 models, 0.30 to 0.33 in 810M, 1.4B and Qwen 2B, 0.45 in 2.7B for round 31 and 1.05 in 2.7B for round 32. That last one is larger than seen before. It is in a token far from the measured ones, since the measured margin moved by at most 0.18 in any row of 2.7B.

**The unplanned observation from exploration did not stand as written.** I wrote that with another novel's last-group state the 40 written tokens were the same words whether the donor was curly or straight. Counted properly, that was so in 0 to 4 of 6 passages per model in exploration and in 0 to 4 of 12 in confirmation. So it happens in a minority of passages and my sentence overstated it. No claim was built on it.

**A slip in the judging script.** The Q8 fix made after the review left a comment inside a dictionary, so the script stopped with a syntax error on its first run after the confirmation. I moved the comment to its own line. The rule itself was not touched after the numbers were read.

**Reading.** In Olmicro 2.7B the spaced-punctuation convention sits in the recurrent state of the last two DeltaNet groups, and those two groups are enough to move it, from the same text or from another novel, in the next-token preference and in free writing. The quote-mark convention sits in the last group of every model, 2.7B included, and the transplant gives nearly the true document's probability. So the earlier result did not depend on one convention, and where a convention sits depends on the convention as well as on the model.

**Limits.** Fiction only, 24 passages from six novels, one prefix length. The curly and the straight prefix cover the same text except for 0 to 20 characters at the left edge in 8 to 10 of the 24 passages, because the two forms tokenise differently. About half of the round 32 prefixes end inside open speech. Free writing is greedy, 40 tokens, and has no pass-through check of its own. The free-writing control for 2.7B is the all-layer plain state. The quote marks were tested in the direction the books are printed (curly is the original), so the straight form is the edited one.

## The public copy and a rerun from scratch (3 Dec)

`tools/build_public_repo.sh` builds a clean copy of this folder for publication (paths and machine notes removed, see its `REDACTED.md`). In a second copy of it, with an empty model folder, `MEMORY=1 ./reproduce.sh` ran from scratch. It set up the environment, downloaded Olmicro 275M, 450M and 810M at the pinned commits (2.9 GB), and reran rounds 1, 4 and 7 (19 minutes with the downloads) and rounds 28, 30 and 32 on the three models (97 minutes). It ended with exit code 0, and its logs are in `logs/repro_test_2026-12-03/`. Of the 15 result files it wrote, 14 are byte for byte the same as the saved ones, including the bfloat16 files of 810M for rounds 28, 30 and 32. The fifth, `r7_sizes_810m.json`, differs by at most 0.001 in any number. Three review tests of round 31 and 32 (`t1`, `t2`, `t4`) were run from the root of the copy with the full model folder linked in, and their outputs match the saved ones line for line. The passage-building scripts were not rerun in the copy, because they need the Qwen tokeniser, which the reproduce script does not fetch.
