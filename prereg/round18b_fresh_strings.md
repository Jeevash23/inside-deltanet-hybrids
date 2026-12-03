# Round 18b. Round 18 again, on strings that really are unused (written before running)

**Why.** An independent code review found that round 18 was not on fresh strings. Its copying strings used seed 70256, which rounds 8 and 15 had already used for confirmation. Its "later carrier off" numbers therefore repeat those rounds exactly, and they are not new evidence. Only the "both off" numbers and the induction scores (seed 7999) were new. The round 18 numbers have been seen.

**What changes.** Copying strings use seed 180256 and induction strings use seed 18999. Neither has been used by any script (checked with grep over `src/`). The models, carriers and claims C1 to C4 are those of `round18_carrier_per_stage_confirm.md`, unchanged.

**Added, from the same review.** The share measure takes the lesioned run's own first-copy loss as its baseline, which can flatter a lesion that also raises first-copy loss. This round saves first-copy and second-copy losses for every condition, and reports each share both ways (own baseline as before, and against the intact first-copy loss). It also adds two conditions for the later carrier, memory wiped and t-1 tap only, so that the size of the memory's contribution can be given in nats. The thresholds of C1 to C4 apply to the original measure, as registered. The second measure is reported next to it.

**Extra claim.**
- **C5.** With the later carrier's memory wiped, second-copy loss rises by less than 1 nat in every model, and the share against the intact baseline stays at or above 0.9.
