# Round 1 prediction (written before running)

Task. Random token strings (uniform over ids 1000 to 50000) of length L, repeated twice. Copying ability = loss on the first copy minus loss on the second copy, measured on tokens 2..L of the second copy. Lengths L = 16, 64, 256, 1024. 16 strings per length, seeds 0 to 15 (exploration). Ablation = replace one layer's mixer output (after its post-norm) by its mean over natural text (wikitext-103 test, exploration half).

Predictions.
P1. The intact model copies at every L (second-copy loss well under first-copy loss).
P2. Mean-ablating both attention layers (4 and 9) removes most copying at L = 1024 (keeps under 30% of the loss drop) but keeps a clearly larger share at L = 16 (at least 2x the share kept at 1024). Reason. A Gated DeltaNet head has a fixed state, so it can only hold a short stretch of recent associations, while attention can look back any distance.
P3. Among single layers, layer 4 (the first attention layer) is the most damaging single ablation for copying at L = 1024.

Kill results.
- P2 dies if ablating attention removes copying equally at all lengths (attention does all the copying) or barely hurts at L = 1024.
- P3 dies if some Gated DeltaNet layer is more damaging than layer 4 at L = 1024.

(The clock time that stood in the heading was removed for publication.)
