# Rounds 28 and 29. Is the convention in the recurrent state, and what form does it take

Started on 2 Dec 2026 while round 27a was still running. This file has two parts. The design was written before the exploration passes ran. The claims for the confirmation are added below once the exploration is in, and before any model sees the new passages.

## Design

**The transplant (round 28).** Prompt A is a 384-token prefix written in a convention, followed by a short sentence opening that stops just before its comma or full stop. Prompt B is the same text in ordinary punctuation with the same opening. Both prefixes end at the same sentence end and are cut from the left to 384 tokens. In the run of B, chosen DeltaNet layers read the opening from the recurrent state that A's prefix left behind. Their outputs at the prefix positions are untouched, so every attention layer still sees B's ordinary prefix. The measure is log P(convention token) − log P(ordinary token) for the next token, as a share of the gap between plain A and plain B. A built-in check that can fail runs B through the same patch path with its own state, which must reproduce plain B.

This replaces the first plan for 27b (overwriting keys, values and write strengths at prefix positions). That plan would also have changed the layer's outputs at the prefix positions, which later attention could read. The initial-state route does not have that leak.

**Two conventions.** "Spaced" is the wikitext one (` ,` and ` .`). "Tilde" is made up for this study. Every comma is written as ` ~`. The models have very likely never seen it, so it tests whether the state holds conventions picked up in context and not only ones known from training.

**Cross-document transplant.** The state comes from a different novel's prefix in the convention. The control is the state from that novel's plain prefix.

**The component (round 29).** D is the mean, over a set of fitting passages, of the state after the convention prefix minus the state after the plain prefix, for the last group. On other passages the plain run reads its ending from its own state plus D. Variants are D in the top layer only, and D cut to rank 1, 2, 4 or 8 per head. Specificity is checked by adding the spaced D and reading the tilde margin, and the reverse. Each head's natural half-life on plain text is saved (ln 2 over its mean decay rate).

**Texts.** Exploration uses round 25's 16 passages (already used). Confirmation uses 24 passages from six novels that no model in this project has seen (Gutenberg 1661, 219, 120, 35, 768, 215, four passages each, prepared by `src/r28_prep_texts.py`, file saved on 2 Dec, text only).

**Seen before the exploration passes.** Rehearsals on 450M (6 passages) and 275M (4 passages). In 450M the last group's transplant moved 0.79 of the gap for spaced and 0.82 for tilde, cross-document 0.80 and 0.84, cross-document plain control −0.01, first group −0.01. In 275M adding D from two passages moved 0.83 of the spaced gap (rank 1 gave 0.76) and 0.22 of the tilde gap.

## What the exploration passes showed (six models)

Seen when the claims below were written. Round 28 and round 29 exploration for 275M, 450M, 810M, 1.4B, Qwen 0.8B and Qwen 2B, on round 25's 16 passages. **2.7B's exploration had not been seen for either round.** Its first try ran out of GPU memory and its rerun was still queued. So the claims for 2.7B rest on round 27a alone.

- **Spaced, transplant.** Last group 0.70 to 0.88 of the gap. From another novel 0.72 to 0.88. Another novel's plain state 0.00 to 0.01. First group 0.00. All groups but the last 0.00 to 0.07. Plain state into the spaced run removes 0.53 to 0.87. The top quarter of heads of the top layer carry 0.92 to 1.00 of that layer's effect. P(convention token) goes from about 0.00002 to 0.11 to 0.27 (0.26 to 0.32 in the true spaced run).
- **Tilde, transplant.** Last group 0.80, 0.67 and 0.72 in 450M, 810M and 1.4B, and 0.31, 0.33 and 0.25 in 275M, Qwen 0.8B and Qwen 2B. In probability the transplant gives at most 0.02 against 0.12 to 0.36 in the true tilde run, so for the made-up convention most of the probability is not carried by the state.
- **Spaced, component.** Adding D moves 0.70 to 0.88. Rank 4 per head gives 0.90 to 0.99 of that, rank 1 gives 0.40 to 0.90. Subtracting D from the spaced run removes 0.52 to 0.83. Adding the tilde D raises log P(` ,`) by 1.8 to 3.0 nats, against 8.0 to 10.9 for the spaced D.
- **Half-lives.** The top head's natural half-life is 160 to 680 tokens. It is the slowest head of its layer in two models and not in the others.

## Claims for the confirmation (24 passages from six novels no model here has seen)

Written before any model saw the new passages (this file was saved on 2 Dec). The scripts are `src/r28_transplant.py <name> confirm` and `src/r29_component.py <name> confirm`. For round 29, D is fitted on round 25's 16 passages and tested on the 24 new ones. Thresholds are set below the exploration values on purpose. "Share" is the share of the gap between the plain run and the convention run.

**Round 28, the transplant.**
- **T1.** Spaced. The last group's transplant moves at least 0.60 of the gap in all seven models.
- **T2.** Spaced. The last group's state taken from a different novel moves at least 0.60 in all seven, and within 0.08 of the same-document share.
- **T3.** Controls, both conventions. The first group's transplant and the other novel's plain state each move between −0.05 and 0.05 in all seven.
- **T4.** Spaced. In the top layer found in round 27a, the top quarter of heads carry at least 0.85 of what the whole layer's transplant moves, and the other heads move at most 0.05 of the gap. All seven.
- **T5.** Spaced. After the last group's transplant the mean probability of the convention token is at least 0.08 in all seven, from below 0.001 in the plain run.
- **T6.** Tilde. The last group's transplant moves at least 0.20 in all seven, at least 0.55 in 450M, 810M and 1.4B, and less than 0.45 in 275M and both Qwen models.
- **T7.** Spaced. The plain state put into the spaced run removes at least 0.40 of the gap in all seven.
- **T8.** Spaced. All groups but the last move at most 0.10 in the six models other than 2.7B. In 2.7B they move more than in any other model and at least 0.10, because layer 23 mattered there in round 27a.
- **T9.** Check. The plain run passed through the patch path with its own state differs from the true plain run by less than 0.001 in every log-probability.

**Round 29, the component.**
- **U1.** Spaced. Adding D (fitted on other novels) to the plain run's last-group state moves at least 0.60 in all seven.
- **U2.** D cut to rank 4 per head gives at least 0.85 of what the full D gives, in all seven. Rank 1 gives less than rank 4 in all seven.
- **U3.** Specific. Adding the spaced D gives a mean P(` ,`) of at least 0.08. Adding the tilde D leaves it below 0.005. The spaced D raises log P(` ,`) at least 2.5 times as much as the tilde D does. All seven.
- **U4.** Subtracting D from the spaced run's state removes at least 0.40 of the gap in all seven.
- **U5.** Tilde. Adding the tilde D moves at least 0.20 in all seven and at least 0.55 in 450M, 810M and 1.4B.
- **U6.** The top head's natural half-life on plain text is at least 150 tokens in all seven.

**What would count against the reading.** If T1 or T2 failed in two or more models, the state would not be the main carrier on new text. If T3 failed, the transplant would be moving something other than the convention. If U1 failed while T2 held, the convention would be carried by the state but not as a fixed component shared between documents.

**Order of the runs.** Rerun of 2.7B's round 28 exploration, then a check that the lighter round 29 script reproduces the saved 275M exploration, then round 28's confirmation on all seven, then round 29's.

**Note added after the claims (2.7B's round 29 exploration file was saved eight minutes after the claims).** In 2.7B adding D to the last group moved 0.50 of the spaced gap, gave a probability of 0.046, and the top head's half-life was 137 tokens. Each is below the line I set for all seven models in U1, U3 and U6. I have left the claims as written. I expect them to fail for 2.7B, and that fits round 27a, where part of the convention sat one group earlier in that model.

**Notes added at about the time the confirmation started (before any confirmation result was read).**
- **T9 will fail in the bfloat16 models, by rounding.** I wrote T9 before looking at the size of the identity difference in the exploration. It is 0.00004 to 0.00005 in the three float32 models and 0.25 to 0.37 in the four bfloat16 models (810M, 1.4B, 2.7B, Qwen 2B). That number is the largest difference over the whole vocabulary, and in bfloat16 some rare token always moves that much when the batch changes. The check that matters is whether the identity row moves the margin, and I will report that share next to T9. It was 0.00 in all seven in the exploration.
- **An independent code review** (tests in `review/round28_29/`, run on the CPU while the exploration ran, without reading results) found no error that changes a share. It rebuilt both scripts' numbers by a second route (the model's own cache with swapped states) to within 0.00001. Its points that bear on the claims are these. The half-life in U6 averages the decay over all 384 positions, and the first tokens of a prefix decay hard, so it reads too short. I have added a second half-life from position 64 on, and U6 is still judged on the first as written. T6 and U5 are weaker than they sound, because the tilde margin shares log P(`,`) with the spaced one and a non-specific signal could reach the 0.20 line. Probabilities and the cross-convention numbers will be reported beside them. U2's second half (rank 1 below rank 4) can hardly fail. The rehearsal's "cross-document" pairs in the design section above were mostly from the same novel. The exploration and confirmation pairs are always from different novels. The spaced prefix covers 2 to 7% fewer words than the plain one, because both are cut to 384 tokens.

## Round 30 (added while the confirmation ran, before its script was run beyond a two-passage rehearsal). Free writing after a transplant

**Why.** The next-token measure shows the transplanted state is enough for the next word or two. It does not show that the convention lasts. The independent reviewer and the 2.7B result (a layer with a short memory moves a lot by transplant) both point at this gap.

**Design.** After the 384-token prefix and the seed word " The", the model writes 40 tokens greedily. Rows are the spaced run, the plain run, the plain run with the last group's state from the spaced run, the plain run with the last group's state from another novel's spaced prefix, the plain run with another novel's plain state (control), and the spaced run with the plain state (reverse). Counted are punctuation marks written with a space in front and without. Script `src/r30_generate.py`. Exploration on 8 of round 25's passages (two per novel). Claims for a confirmation on 12 of the new passages will be written after the exploration. Those passages will by then have been used by rounds 28 and 29 for the next-token measure, but no free writing from them will have been seen.

**Seen in the rehearsal (275M, two passages, 8 tokens).** The transplant row wrote 2 spaced marks and 0 ordinary ones, the plain row 0 and 2.

## Round 30. What the exploration showed, and the claims for its confirmation

**Exploration** (8 of round 25's passages, 40 tokens of greedy writing each, result files saved on 2 Dec). Counts are punctuation marks written with a space in front / without, and in brackets the passages where the spaced kind is in the majority, out of those with any punctuation.

| Model | Spaced run | Plain run | Plain run, last group's state from the spaced run | The same from another novel | Another novel's plain state | Spaced run, last group's state from the plain run |
|---|---|---|---|---|---|---|
| 275M | 26 / 0 (8 of 8) | 0 / 38 (0 of 8) | 51 / 0 (8 of 8) | 61 / 13 (5 of 7) | 0 / 30 (0 of 7) | 0 / 34 (0 of 8) |
| 450M | 26 / 0 (8 of 8) | 0 / 41 (0 of 8) | 53 / 0 (8 of 8) | 41 / 0 (8 of 8) | 0 / 32 (0 of 8) | 0 / 31 (0 of 8) |
| 810M | 32 / 1 (8 of 8) | 0 / 35 (0 of 8) | 51 / 4 (6 of 7) | 82 / 2 (8 of 8) | 0 / 38 (0 of 8) | 0 / 30 (0 of 8) |
| 1.4B | 33 / 0 (8 of 8) | 0 / 32 (0 of 8) | 36 / 0 (8 of 8) | 64 / 1 (8 of 8) | 0 / 40 (0 of 8) | 0 / 28 (0 of 7) |
| 2.7B | 38 / 0 (8 of 8) | 0 / 36 (0 of 8) | 0 / 34 (0 of 8) | 0 / 34 (0 of 8) | 0 / 41 (0 of 8) | 4 / 31 (0 of 8) |
| Qwen 0.8B | 31 / 0 (8 of 8) | 0 / 30 (0 of 8) | 32 / 8 (6 of 8) | 17 / 13 (3 of 8) | 0 / 43 (0 of 8) | 0 / 33 (0 of 8) |
| Qwen 2B | 29 / 1 (8 of 8) | 0 / 36 (0 of 8) | 28 / 11 (6 of 8) | 18 / 14 (4 of 8) | 0 / 35 (0 of 8) | 0 / 39 (0 of 8) |

**Change to the script for the confirmation.** Two rows were added and rehearsed on 275M with two passages only. The plain run with round 29's fixed component D added to the last group's state, and the spaced run with D subtracted. D is fitted on round 25's 16 passages. The six original rows gave the same numbers in the rehearsal as before the change.

**Claims** (12 of the new passages, the even-numbered ones of round 28's 24, two per novel, 40 tokens each. "Share" is spaced marks over all punctuation marks written, pooled over passages). Written before any free writing from the new passages was seen.
- **V1.** The plain run's share is at most 0.05 and the spaced run's at least 0.90, in all seven.
- **V2.** Transplant from the same text. Share at least 0.85 in 275M, 450M, 810M and 1.4B, and at least 0.55 in both Qwen models. In each of these six the spaced kind is in the majority in more than half of the passages that have punctuation.
- **V3.** Control. With another novel's plain state the share is at most 0.05 in all seven.
- **V4.** Transplant from another novel. Share at least 0.50 in 275M, 450M, 810M and 1.4B and at least 0.30 in both Qwen models.
- **V5.** Reverse. The spaced run with the plain run's last-group state has a share of at most 0.15 in all seven.
- **V6.** 2.7B. The last group's transplant does not flip free writing there (share at most 0.20).
- **V7.** The fixed component, not seen in exploration, so a guess from round 29. Adding D gives a share of at least 0.60 in 275M, 450M, 810M and 1.4B and at least 0.40 in both Qwen models. Subtracting D from the spaced run gives a share of at most 0.30 in those six.
