# Round 5 prediction (written before running). Exploratory description of training.

Checkpoints of the 275M model (stage 1 steps 0, 1k, 2k, 3k, 4k, 5k, 6k, 8k, 10k, 13k, 20k, 30k, 50k, 80k, 120k, 161186, stage 2 final, and main). About 2.6M tokens per step. Per checkpoint, on exploration strings (L = 256, 16 strings, seed 256): copy drop; layer-4 and layer-9 induction scores; share of the drop kept when the past taps of the q, k or v conv are removed in each DeltaNet layer; share kept with both attention layers mean-ablated; natural-text loss.

Predictions.
P1. Copying appears within the first 5,000 steps and the jump from under 30% to over 80% of its final drop happens between two consecutive saved checkpoints (abrupt, as in Olsson et al. 2022).
P2. From the first checkpoint where copying is above 50% of final, the layer-3 v conv is already the main carrier (removing its past taps keeps under 50%). The carrier does not migrate between layers later.
P3. At no checkpoint does removing the past taps of a q conv cost more than removing those of the layer-3 v conv.

Kill. P2 dies if early copying depends on a different layer or on a q or k conv, and only later moves to layer 3's v conv. That would be the more interesting outcome.

(The clock time that stood in the heading was removed for publication.)
