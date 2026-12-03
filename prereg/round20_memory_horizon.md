# Round 20. How far back does the DeltaNet memory need to reach? (written before running)

**Why.** Round 19a found that wiping the memory in every DeltaNet layer costs 2.6 to 2.9 nats per token on ordinary text. A full wipe is a blunt edit. This round shortens the memory's reach gradually. If a short reach recovers most of the cost, the memory works as a short-range context mixer. If it takes hundreds of tokens, it is a long-range store.

**Method.** An extra forgetting term is added to every DeltaNet layer's gate, so that anything stored loses half its strength every h tokens on top of the model's own forgetting (g becomes g − ln 2 / h). h runs over 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512, with a full wipe and the intact model as the two ends. Loss per token is sorted by position and by kind (new, seen, copy) as in round 19a. Two checks run first. No extra forgetting must reproduce the intact loss, and very strong extra forgetting must reproduce the round 19a wipe.

**Step A, exploration.** Olmicro 275M, 810M and Qwen3.5 0.8B on the exploration half of the wikitext-103 test articles (12 windows of 1,024 tokens).

**Predictions for step A.**
- **H1.** A half-life of 16 tokens recovers at least half of the wipe cost in every model.
- **H2.** A half-life of 256 tokens recovers at least 95%.
- **H3.** Copy tokens need the shortest reach and new tokens the longest (ordering of the half-life at which half the cost is recovered).

**Step B, confirmation.** The claims for step B are written into this file after step A and before step B runs, and are then tested once on the confirmation half.

## Step A result and step B claims (written after step A, before step B)

**Step A.** Both checks passed (no extra forgetting equals intact, strong extra forgetting equals the wipe). Share of the wipe cost recovered, overall, for 275M, Qwen 0.8B and 810M. Half-life 1 gives 0.30, 0.34, 0.31. Half-life 2 gives 0.48, 0.58, 0.48. Half-life 4 gives 0.63, 0.76, 0.62. Half-life 8 gives 0.76, 0.86, 0.73. Half-life 16 gives 0.84, 0.91, 0.82. Half-life 64 gives 0.94, 0.97, 0.93. Half-life 256 gives 0.99, 0.99, 0.99. H1 and H2 pass. H3 fails and is reversed. New tokens need the shortest reach (0.75, 0.80 and 0.72 recovered at half-life 4) and seen tokens the longest (0.56, 0.71, 0.52).

**Step B.** Same three models, same script, on the confirmation half of the articles (12 windows of 1,024 tokens). That half was used once before, in round 4, for a different lesion on 275M only. Used once for this question.

- **B1.** The wipe costs at least 2 nats per token in each model.
- **B2.** A half-life of 2 tokens recovers between 0.40 and 0.65 of the wipe cost in each model.
- **B3.** A half-life of 16 tokens recovers at least 0.78, and a half-life of 256 at least 0.97, in each model.
- **B4.** At a half-life of 4, new tokens recover at least 0.05 more than seen tokens in each model.
- **B5.** At a half-life of 4, tokens at positions 1 to 15 recover at least 0.85 in each model.
