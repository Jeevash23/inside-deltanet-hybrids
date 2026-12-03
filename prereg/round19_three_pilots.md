# Round 19. Three pilots on the same models (written before running, exploration only)

Nothing here is a confirmation. Each pilot uses the exploration half of the wikitext-103 test articles. Anything worth keeping needs a fresh test afterwards.

## 19a. What is the DeltaNet memory used for?

**Why.** Copying does not need the memory (rounds 1 to 18b), and on long-gap recall the carrier's memory even hurts (round 16). So what does the memory do on ordinary text?

**Method.** Olmicro 275M and Qwen3.5 0.8B, 12 windows of 1,024 tokens. Loss per token with the memory wiped in every DeltaNet layer, with all conv history removed, and with the memory wiped in one layer at a time. Tokens are sorted by position in the window (1 to 15, 16 to 63, 64 to 255, 256 to 1,023) and by kind. A "copy" token completes a bigram already seen in the window. A "seen" token has occurred before in the window but not after the same previous token. A "new" token has not occurred before.

**Predictions.**
- **M1.** Wiping all memory costs at least 0.3 nats per token in both models.
- **M2.** The cost grows with position. It is at least twice as large at positions 256 and later as at positions 1 to 15.
- **M3.** The cost is smaller on copy tokens than on seen tokens, because attention handles copies. Removing conv history shows the reverse order.

## 19b. Are the repeated stages interchangeable (is the model close to a looped one)?

**Why.** Both families repeat one unit, a few DeltaNet layers then an attention layer, and each unit has its own copy circuit. A looped model would reuse one unit. But round 18b showed that an induction stage cannot read an earlier stage's carrier, which hints that stages use private channels.

**Method.** Olmicro 810M (3 units) and Qwen3.5 0.8B (6 units), 8 windows of 512 tokens. Loss after skipping one unit, running one unit twice, and swapping two neighbouring units. Skipping each single layer is the reference.

**Predictions.**
- **L1.** Not loop-like. Swapping any two neighbouring units costs more than 1 nat per token, and repeating a unit costs more than skipping its attention layer alone.
- **L2.** Middle units are cheaper to skip than the first and last unit.

## 19c. Do the models share one representation space (Platonic representation)?

**Method.** 1,024 passages of up to 400 characters. For each model and layer, the mean hidden state over the passage's tokens. Alignment between two models is the mutual nearest-neighbour overlap (k = 10, cosine), taking the best layer pair, as in Huh et al. 2024. Models are the five Olmicro sizes, Qwen3.5 0.8B and 2B, and the 17 training checkpoints of Olmicro 275M. The null is the same measure with one model's passages shuffled.

**Predictions.**
- **R1.** Every pair of final models aligns far above the null (at least 0.2, null about 0.01).
- **R2.** Larger pairs align more. Olmicro 1.4B with 2.7B is higher than 275M with 450M.
- **R3.** Olmicro with Qwen is lower than Olmicro with Olmicro at similar sizes, but still at least 0.15.
- **R4.** Over training, the 275M checkpoints' alignment with the final 2.7B rises without a drop of more than 0.02 between saved steps.

**Amendment to 19c, written before any feature was computed.** The exploration half has only 546 paragraphs of 300 characters or more, so the first run stopped with no output. Passages are now consecutive 400-character chunks of each paragraph (the last chunk kept if it has at least 300 characters), shuffled with the same seed, first 1,024 taken. Nothing else changes.

**Second amendment to 19c, again before any feature was computed.** Chunking gives only 965 passages, so the second run also stopped with no output. The number of passages is now 896. The null is then about 10 / 896 = 0.011.

**Control added after the 19c numbers were seen (exploratory, not a prediction).** The untrained 275M checkpoint already aligns 0.25 with 2.7B, and several best layer pairs sit in the first two layers. Mean-pooled states may mostly carry which words a passage holds. The control is a bag-of-words vector per passage (lower-cased words, TF-IDF weights, cosine) put through the same alignment against every model, `src/r19c_bow_baseline.py`. I expect it to align at least 0.4 with every final model. If so, most of the 0.7 to 0.8 is lexical overlap and the pilot says little about deeper structure.
