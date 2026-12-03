# Round 22. The memory findings on new text, in all seven models, with intervals

Written on 2 Dec 2026, after the passages were built (`src/r22_prep_texts.py`, text only) and before any model saw them. The file's save time against the first result file shows the order.

**Why.** The owner asked whether the memory findings hold on text that is not Wikipedia. This round also closes three limits of rounds 20 and 21b. The reach curve covered three models. The per-group test used one half-life. Neither gave intervals for the per-group numbers.

**Text.** Three sets of 16 passages of 1,024 tokens, fixed in `bulk/data/r22_texts.json`.
- **Wikipedia.** 16 passages of the wikitext validation file that round 21b did not use under either tokenizer.
- **Code.** 16 Python files from CPython 3.13.0 (`Lib/*.py`, shuffled with seed 2201, characters 2,000 to 14,000 of each file). Round 9 used other code (the transformers library) for another question.
- **Fiction.** Four Project Gutenberg novels (Pride and Prejudice, A Tale of Two Cities, Huckleberry Finn, Dracula), four passages each at 20, 40, 60 and 80% of the book, hard line wraps joined.
No model in this project has seen any of these passages. Each set is used once.

**Models.** All seven. A cell is one model on one text set, so there are 21 cells.

**Method.** As rounds 20 and 21. Extra forgetting `g → g − ln2/h` in DeltaNet layers.
- **Reach.** All DeltaNet layers, half-lives 1, 2, 4, 16, 64 and 256, plus the intact model and the full wipe. Recovered share is (wipe − loss at h) / (wipe − intact).
- **Groups.** One group of DeltaNet layers at a time (the run between two attention layers), at half-lives 4 and 16. Cost is loss minus intact loss.
- **Token kinds** as before (new, seen, copy), computed within each 1,024-token passage.
- **Intervals.** 95% bootstrap over the 16 passages, paired.
- **Checks.** A huge half-life must reproduce the intact loss, and the wipe by extra forgetting must match the wipe by `A_log`.
- **Rehearsal.** Before the run, the script is run once on round 20's exploration windows for 275M and must reproduce rounds 20 and 21 there.

**Claims.** Each is stated for every cell. I will report how many of the 21 cells pass, and a claim holds only if all 21 do.
- **D1.** The full wipe costs at least 1 nat per token.
- **D2.** A half-life of 2 tokens recovers between 0.35 and 0.70.
- **D3.** A half-life of 16 recovers at least 0.75, and a half-life of 256 at least 0.95.
- **D4.** At a half-life of 4, new tokens recover at least 0.05 more than seen tokens.
- **D5.** Shortening the last group to a half-life of 4 costs seen tokens at least 2 times what it costs new tokens.
- **D6.** Shortening the first group to a half-life of 4 costs new tokens at least as much as seen tokens.
- **D7.** On seen tokens, the last group costs more than any other group at a half-life of 4. Round 21b showed this only after the fact, so here it is a prediction.
- **D8.** D5 and D7 also hold at a half-life of 16.

**What I expect.** The Wikipedia cells should pass nearly everything, since they repeat earlier rounds on new passages (and for 450M, 1.4B, 2.7B and Qwen 2B the reach curve is new). Code is the real test. It repeats names over long distances and has few new tokens, so D2 to D4 could fail there. If they fail on code and hold on fiction, the finding is about prose and I will say so.

**Not claimed.** Anything about copy tokens, which differed between Olmicro and Qwen in round 20.

**Note added on 2 Dec while the run was going and before any analysis (file saved before the analysis was first run).** The independent review of the round 20 and 21 scripts came back during the run. Two of its points bear on this round, and neither changes the claims.
- **Passages are sections, and sections of one article can land in different sets.** The split used since round 4 cuts at section headings. The Wikipedia set here has 16 passages from 12 articles, and 6 of those articles (10 passages) also gave other sections to round 21b. So the Wikipedia set is new text from partly the same articles. The code set (16 different files) and the fiction set (4 books, never used) are fully new. Fiction has 4 passages per book, so its 16 passages are not independent and its intervals are too narrow.
- **The two built-in checks are weak.** The "huge half-life equals intact" check cannot fail, because the shift vanishes in float32. The real checks are the reviewer's direct tests of the kernel and the rehearsal, which reproduced rounds 20 and 21 exactly.
- **Rounding.** In the bfloat16 models (810M, 1.4B, 2.7B, Qwen 2B) a difference of about 0.001 nats is within rounding noise. A claim decided by less than that is a tie.
