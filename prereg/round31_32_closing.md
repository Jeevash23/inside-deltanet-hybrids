# Rounds 31 and 32. Two closing runs on the state transplant

Design written on 2 Dec 2026, after both scripts passed a rehearsal on the 275M model and while the exploration was still running. No exploration number had been read when this section was saved. The claims at the end are added after the exploration and before the confirmation, with their own save time.

## Why

Rounds 28 to 30 left two gaps.

- **The largest model.** In Olmicro 2.7B the last DeltaNet group moved only 0.49 of the gap and did not start the convention in free writing (3 spaced marks against 46). All DeltaNet layers together moved 0.84. Round 27 had shown that layer 23, in the second-to-last group, matters there. So the question is whether the last two groups together do in 2.7B what the last group does in the smaller models.
- **One familiar convention.** Everything so far rests on spaced punctuation, plus a made-up convention that moved little. A second convention the models know well would show whether the result is about spaced punctuation or about conventions.

## Round 31. Olmicro 2.7B, more than one group (`src/r31_groups.py`)

The transplant of round 28 (384-token prefix, spaced punctuation, 12 endings), with the state taken from the last one, two or three DeltaNet groups, from the second-to-last group alone, from the first group, from all DeltaNet layers, and from all layers outside the last two groups. The same from another novel's spaced prefix (last two groups, all layers) and from another novel's plain prefix as the control. The reverse direction for the last one and two groups and all layers. Then free writing as in round 30 (40 greedy tokens after the seed " The", every second passage) for the main rows.

## Round 32. Curly against straight quote marks, all seven models (`src/r32_quotes.py`)

- **The two forms.** Prompt A is the passage as printed, with curly quote marks and apostrophes. Prompt B is the same text with each curly mark replaced by the straight one. Both are cut to 384 tokens and end at the same sentence end.
- **Passages.** A passage is used only if its 384-token prefix holds at least 8 curly marks. The cut is the latest sentence end where that holds.
- **Endings.** Six speech tags such as " He said," where the next token is an opening quote mark (the curly token against the straight token), and four words such as " I don" where the next token is the apostrophe piece (the curly form of "'t" against the straight form).
- **Measure.** Log P(curly token) minus log P(straight token), as a share of the gap between the unpatched prompts, with intervals from resampling passages.
- **Conditions.** State from the last group, the last two groups, the first group and all DeltaNet layers. The same from another novel's curly prefix, and from another novel's straight prefix as the control. The reverse direction, including another novel's straight state put into the curly run.
- **Free writing.** 40 greedy tokens after the seed " He said,", every second passage, counting curly and straight marks in what is written.
- **A side readout.** For the speech-tag endings the probabilities of four opening marks are saved (curly double, curly single, straight double, straight single), because some books mark speech with single quote marks. In the rehearsal a state from a book with double marks made the model open with a double mark in a book that uses single ones. This is exploratory.

## Passages

Exploration uses round 25's 16 fiction passages, which have been used before. The confirmation uses 24 passages from six novels downloaded for this round and not used anywhere before (Project Gutenberg 145, 110, 45, 2641, 1695 and 514, `src/r31_prep_texts.py`, saved as `r31_texts.json`). They were cut by the same rule as rounds 25 and 28, before any model saw them.

**Note added on 2 Dec, during the exploration.** The side readout rests on a wrong guess. None of the books used marks speech with single quote marks (the Jane Eyre passages have 13 to 33 opening double marks and no opening single ones). The single mark in the rehearsal is more likely a quotation inside a quotation, since the prefix can end inside open speech. The four-mark numbers stay in the result files but no claim is made from them.

## What the exploration showed (round 25's passages)

- **Round 31, Olmicro 2.7B, 16 passages.** The last group alone moves 0.51 of the gap, the second-to-last alone 0.22, and the two together 0.81 (all DeltaNet layers 0.84, everything outside the last two groups 0.004). The spaced token's probability reaches 0.26 with the last two groups, where the true spaced document gives 0.35. From another novel the last two groups move 0.85, and another novel's plain state moves −0.001. In free writing on 8 passages the last two groups give 33 spaced marks against 6 (7 of 8 passages mostly spaced), where the last group alone gives 0 against 34.
- **Round 32, curly quote marks, 13 passages in every model (3 had too few marks).** The last group alone moves 0.78 to 0.93 in all seven models, 2.7B included (0.93). Another novel's curly state moves 0.80 to 0.93. Another novel's straight state moves −0.02 to 0.004 and the first group at most 0.004. The curly token's probability reaches 0.51 to 0.61, against 0.54 to 0.62 in the true curly document. The reverse removes 0.75 to 0.95. Both kinds of ending behave alike (speech tags 0.71 to 0.93, apostrophes 0.89 to 0.94). In free writing on 6 passages no model wrote a single straight mark after the transplant, and none wrote a curly mark after the reverse or the control.
- **An unplanned observation.** With another novel's state in the last group, the 40 written tokens were word for word the same whether the donor was the curly or the straight version, apart from the marks. So this state steers what is written as well as how. That is no surprise for a memory, but it means the transplant moves more than the convention. The fixed component of round 29 is the test that separates the two, and it was not repeated here.

## Claims for the confirmation (24 new passages, tested once)

Shares are means over all items. "Mostly" means more marks of that kind than of the other in the 40 written tokens.

**Round 31, Olmicro 2.7B.**

- **W1.** The last two groups move at least 0.70 of the gap, and the lower end of that interval is above the upper end of the interval for the last group alone.
- **W2.** The last two groups move at least 0.90 of what all DeltaNet layers move.
- **W3.** From another novel's spaced prefix the last two groups move at least 0.65. Another novel's plain state (last two groups) and the layers outside the last two groups each move at most 0.05 in size.
- **W4.** With the last two groups the spaced token's probability is at least 0.10.
- **W5.** Free writing on 12 passages. With the last two groups at least 8 of 12 passages are mostly spaced, from the same text and from another novel. With another novel's plain state at most 1 is. With the last group alone at most 3 are.
- **W6.** The reverse (plain state of the last two groups into the spaced run) removes at least 0.60 of the gap, and at least 10 of 12 passages are then mostly ordinary in free writing.

**Round 32, curly quote marks, each claim for all seven models.**

- **Q1.** The last group moves at least 0.65 of the gap, and at least four fifths of the passages are individually above 0.5.
- **Q2.** From another novel's curly prefix the last group moves at least 0.65.
- **Q3.** Another novel's straight state moves at most 0.06 in size, and the first group at most 0.03.
- **Q4.** With the transplant the curly token's probability is at least 0.6 of what the true curly document gives.
- **Q5.** The reverse removes at least 0.65 of the gap.
- **Q6.** Q1's share holds for each kind of ending on its own at 0.60 or more (speech tags, apostrophes).
- **Q7.** Free writing on 12 passages. After the transplant the model writes at least five curly marks for each straight one and at most 1 passage is mostly straight. After the control (another novel's straight state) and after the reverse, no passage is mostly curly.
- **Q8.** In Olmicro 2.7B the last group alone is enough for this convention (Q1 holds there), although it is not enough for spaced punctuation (W1's second half).

**What would count against the story.** If Q1 fails in two or more models, the statement that a second familiar convention behaves like the first is withdrawn. If W1 fails, the statement that 2.7B holds the spaced convention in its last two groups is withdrawn and only "all DeltaNet layers" stays.

**Known limit of the identity check.** In the four bfloat16 models the patched and unpatched runs of the same prompt differ by rounding (largest log-probability difference 0.27 to 0.37 in the exploration), as in round 28. The identity share is reported beside it and was 0.000 to 0.001.

## Notes from the code review (added on 3 Dec, while the confirmation was running and before any confirmation number was read)

An independent review of the new scripts (tests in `review/round31_32/`) found no bug that changes a number. It ran both scripts unchanged on a small random model and matched every row against the model's own cache route. Four points from it are recorded here so the claims are read as they will be judged.

- **Q8.** The judge script tested only the share half of Q1 for 2.7B. It now tests both halves, as the claim says.
- **W5 control.** The free-writing control is another novel's plain state in all DeltaNet layers. There is no free-writing row for the last two groups only. W5 is judged on the all-layer row.
- **Round 32 prefixes.** Both forms end at the same character, but each is cut from the left to its own 384 tokens, and the straight form needs fewer tokens. So the straight prefix reaches 0 to 20 characters further left in 8 to 10 of the 24 passages. In two Qwen passages that extra text holds one quote mark.
- **Limits.** The identity check covers the next-token measure with the plain run as host. There is no such check for free writing, and in the four bfloat16 models rounding could flip a near-tie among the written tokens. About half of the round 32 prefixes end inside open speech, where a single opening mark is natural, so the curly double mark's probability at speech tags is lowered in the true document and in the transplant alike.

## Outcome (added 3 Dec after the confirmation ended)

All fourteen claims held. The numbers are in `RESEARCH_LOG.md` under "Rounds 31 and 32, confirmation" and in `results/r31_32_judgement.json`. The first run of the judging script stopped on a misplaced comment from the Q8 fix above. The comment was moved and no rule was changed.
