# Round 27. Where the formatting convention is held (exploration)

Written on 2 Dec 2026 before the scripts ran. The owner said to carry on as a researcher and make the calls. Round 25 showed that the last group of DeltaNet layers holds the document's punctuation convention. This round narrows it down, on round 25's reformatted fiction (already used, so exploration).

**27a. Which layer and head.** The measure is the margin log P(` ,`) − log P(`,`) at spaced commas, and the same for full stops. A 4-token half-life is applied to each DeltaNet layer alone, then to each head of the layer that matters most. Then a sweep of half-lives (1 to 256) in that layer.

**27b. Is it in the recurrent state.** A transplant. Two prompts share the same ending, a sentence opening that stops just before its first comma. One has a prefix in the spaced convention and one has the same prefix in ordinary punctuation, cut to the same number of tokens. In the ordinary-prefix run, one layer's memory writes over the prefix (keys, values, write strengths and decay) are replaced by those from the spaced-prefix run. Everything else stays as it was. If that layer's recurrent state carries the convention, the model should now prefer the spaced comma.

**What I expect.**
- **L1.** One layer of the last group accounts for at least 60% of the group's effect on the margin, in at least five of seven models. From round 21 I expect 275M layer 8, 450M layer 11, 810M layer 12, 1.4B layer 16 and Qwen layer 21.
- **L2.** Within that layer, at most a quarter of the heads account for at least half of its effect.
- **L3.** The convention needs a long reach. A 16-token half-life in that layer still removes at least half of what a 4-token half-life removes.
- **L4.** The transplant into that one layer moves the margin at least 30% of the way from the ordinary-prefix value to the spaced-prefix value. Into the first group it moves it less than 5%.
I am least sure of L4. The convention could be re-read from the prefix by the final attention layer, with the DeltaNet state only helping.
