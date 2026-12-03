# Round 24. Why the last group's longer memory matters so much more on Wikipedia (exploration)

Written on 2 Dec 2026 before the script ran. Round 22 found that shortening the last DeltaNet group's memory costs seen words 0.28 to 1.21 nats on Wikipedia and only 0.04 to 0.78 on code and 0.06 to 0.40 on fiction. The owner asked why.

**Two explanations to separate.**
- **Format.** wikitext-103 is not ordinary prose. It puts spaces before punctuation, writes hyphens as ` @-@ `, and marks headings with `= =`. The longer memory might hold "this document is in that odd style", which every punctuation token then depends on.
- **Rare recurring words.** Wikipedia articles keep returning to rare names made of several tokens. The longer memory might hold which rare words the document has used.

**Method.** The passages of round 22, cut to 896 tokens so that a cleaned copy of the Wikipedia passages fits. Four sets, which are Wikipedia as given, the same Wikipedia passages with the formatting undone (`src/r24_detok.py`), code and fiction. Per-token loss is saved for the intact model and for a 4-token half-life in the last group, the first group and all groups. All seven models. Then, per token, the cost of shortening the last group is related to what the token is.
- **Rarity** is the token's frequency in all the text on disk (both wikitext files, the four novels and the CPython library), under the model's own tokenizer, cut into thirds over seen tokens.
- **Gap** is the distance back to the token's previous occurrence in the passage.
- **Punctuation or format token** means the token has no letter or digit.

**Predictions.** My prior is that rare words explain most of it and format a part.
- **F1.** On cleaned Wikipedia the last group's cost on seen tokens is at least 20% lower than on Wikipedia as given, and still at least twice that of fiction, in at least five of seven models.
- **F2.** On Wikipedia as given, seen tokens in the rarest third cost at least 3 times as much per token as those in the commonest third, in at least five of seven models.
- **F3.** Giving fiction's seen tokens Wikipedia's rarity mix closes at least half of the fiction-to-Wikipedia gap in at least five of seven models.

**Status.** Exploration on passages round 22 already used. Anything found here needs new text before it is a claim.
