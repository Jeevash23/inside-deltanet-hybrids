# Round 25. The last DeltaNet group holds the document's formatting convention (confirmation on new text, used once)

Written on 2 Dec 2026 after round 24 and its exploration, and before any model saw the new passages.

**What round 24 found (exploration, on passages round 22 had used).** The large Wikipedia effect of round 22 is carried by formatting tokens. In wikitext-103, punctuation is written with a space in front (` ,` and ` .`). These tokens are 27% of the seen tokens and cost 0.9 to 3.7 nats each when the last group's memory is shortened to a half-life of 4, against 0.05 to 0.55 for word tokens. With the formatting undone on the same passages, the last group's cost on seen tokens falls to the level of fiction in all seven models (for example 1.13 to 0.39 in 450M, with fiction at 0.32). Shortening the first group shows no such difference. In 450M and Qwen 0.8B, shortening the last group makes the model switch from the spaced comma to the ordinary one (probability of ` ,` falls from 0.44 to 0.11 and of `,` rises from 0.02 to 0.31 in 450M). My own predictions F1 (second half) and F3, that rare words were the main cause, failed. What remains after cleaning is a smaller effect on rare recurring words, on every kind of text.

**The test.** If the last group holds the formatting convention, then putting new ordinary prose into wikitext formatting should create the effect. 16 new fiction passages from four novels not used before (Jane Eyre, Moby Dick, Frankenstein, The Picture of Dorian Gray, four passages each at 20, 40, 60 and 80% of the book), cut to 896 tokens, in two versions. One is as given. The other has a space put before each punctuation mark and intra-word hyphens written as ` @-@ ` (`src/r25_wikify.py`). All seven models. Per-token loss for the intact model and for a 4-token half-life in the last group and in the first group.

**Claims, each for every one of the seven models.**
- **G1.** Shortening the last group costs seen tokens at least 1.5 times as much on the reformatted passages as on the same passages as given.
- **G2.** On seen punctuation tokens (tokens with no letter or digit), the last group's cost is at least 0.5 nats higher on the reformatted passages.
- **G3.** On seen word tokens, the last group's cost differs by less than 0.1 nats between the two versions.
- **G4.** The first group's cost on seen punctuation tokens rises by less than a third of the last group's rise.
- **G5.** At the spaced comma and the spaced full stop in the reformatted passages, the intact model gives the spaced form at least 2 nats more log-probability than the ordinary form. Shortening the last group cuts that margin by at least 2.5 nats, and shortening the first group cuts it by less than 1 nat.
- **G6.** On the passages as given, among seen word tokens split into thirds by how rare the token is, the rarest third costs more than the commonest third under last-group shortening, by at least 0.2 nats in Olmicro 275M to 1.4B and by at least 0.03 in Olmicro 2.7B and both Qwen models.

**Notes.** Rarity is the token's count in the text on disk before this round (`results/r24_corpus_counts_*.json`), with thirds cut on the seen word tokens of the passages as given. Intervals are a bootstrap over the 16 passages, which come from 4 books, so they are too narrow. The risk I see is G5's first part, since fiction in wikitext formatting is an odd mix and the intact model may be less sure of the spaced form.

## Round 26 plan. Is it formatting in general, or only wikitext spacing (exploration, written before it ran)

Round 25 tested one convention, which the models have seen often. This asks whether the last group also carries other conventions. It uses passages already used (round 25's fiction, round 22's code), so it is exploration.

**Versions of the same passages.**
- **Quotes.** Fiction with curly quotes and apostrophes (as given) and with straight ones.
- **Line wraps.** Fiction as one line per paragraph (as used so far) and hard-wrapped at 70 characters, as Project Gutenberg prints it.
- **Indentation.** Code with 4 spaces (as given), with tabs and with 2 spaces.

**Measure.** Cost of a 4-token half-life in the last group and in the first group, on the tokens that express the convention (quote tokens, line-break tokens, indentation tokens) from position 64 on, and on all other tokens.

**What I expect.** If the last group holds formatting in general, then for the less usual version of each pair the convention tokens cost at least 0.5 nats under last-group shortening in the Olmicro models up to 1.4B, and at least three times what first-group shortening costs them. I am least sure about quotes, since both kinds are common.
