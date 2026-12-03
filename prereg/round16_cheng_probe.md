# Round 16. Cheng et al.'s own recall probe on Olmicro and Qwen3.5 (written before running)

**Why.** Rounds 1 to 15 used repeated random strings. Cheng et al. measured their q-conv result on a different probe, a single key-value record recalled across a long filler gap. Their code is public (github.com/ckpassenger/bind-match-copy, `data/prompts.py`, `make_pair('clean')`). If the probe is what makes the q conv matter, Olmicro and Qwen should show it on this probe. Their 79M and 318M weights are not released, so their models cannot be tested here.

**Probe.** Rebuilt from their code. 200 prompts of 1,020 tokens. Filler ids are drawn from 500 to 2999. The record A B sits at r1 and the distractor C D at r2 = 1019 − dist, with dist from 300 to 700 and r1 = r2 − max(8, dist/2). The query A is at 1019. Needles are four distinct ids from 3000 to 3199. The measure is the margin logit(B) − logit(D) at the query. The ids are the same numbers as theirs, but each model's tokenizer maps them to its own tokens. Seed 16016.

**Lesions, all positions.** Removing the history (taps t-1 to t-3) of the q convs in every DeltaNet layer, then the k convs, the v convs, and all three. Keeping only the current and t-1 taps everywhere. Wiping the memory in every layer. Removing the history of the carrier's v conv, the carrier's taps except t-1, and wiping the carrier's memory. The carriers are the ones fixed earlier (275M L3, 450M L8, 810M L8, 1.4B L13, 2.7B L18, Qwen 0.8B L14). Qwen 2B's carrier is taken from its round 15 exploration. In 275M and Qwen 0.8B, also every layer and conv on its own.

**Predictions.**
- **P1.** In every model the clean margin is positive on average.
- **P2.** Removing all v history keeps under 30% of the clean margin, and removing all q history keeps at least 80%. This is the opposite of Cheng's Table II pattern.
- **P3.** Wiping the carrier's memory keeps at least 80%. Keeping only the carrier's t-1 tap keeps at least 80%.
- **P4.** In 275M and Qwen 0.8B, the single most damaging layer and conv is a v conv.

**What would change the story.** If removing all q history costs more than removing all v history on this probe, then the task, not the model, decides which conv carries the previous token. That would reconcile the two papers.
