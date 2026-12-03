# Round 21. Which DeltaNet layers hold the long-range part of the memory (exploration only)

Written on 2 Dec 2026 before the script ran (file saved before the first result). Round 20 found that a half-life of 4 tokens in every DeltaNet layer gives back 62 to 76% of what a full memory wipe costs. This round asks where the remaining long-range part sits.

**Method.** Same windows as round 20 step A (12 windows of 1,024 tokens from the exploration half) and the same extra forgetting, `g → g − ln2/h` with h = 4. Here it is applied to one group of DeltaNet layers at a time. A group is the run of DeltaNet layers between two attention layers. The cost is the rise in loss in nats per token against the intact model, overall and by token kind (new, seen, copy). Models are Olmicro 275M and 810M and Qwen3.5 0.8B. Check first that applying it to all groups together reproduces round 20's half-life 4 loss.

**Predictions.**
- **W1.** The last group costs the most in each model, and at least twice the cheapest group.
- **W2.** The last group's cost falls more on seen tokens than on new tokens (at least 2 times).
- **W3.** The groups' separate costs sum to less than the cost of shortening all of them together, as the single-layer wipes did in round 19a.

**Status.** Exploration. The exploration half has been used by rounds 19a and 20 step A, so nothing here is a confirmation.
