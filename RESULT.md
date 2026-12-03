# RESULT. In released DeltaNet hybrids, each induction stage gets the previous token from one value-convolution tap

**Status in one line.** A confirmed and reproducible circuit description in seven released models from two independent families, run on 1 Dec 2026. The general split (an efficient layer prepares the previous token, attention matches and copies) was already known. What is new is that the route is the same in every released model tested. It does not depend on the attention's position encoding. It is not the query-convolution route that the closest paper found in its own small models, even on the recall probe from that paper's code. An independent code review found no bug that changes a headline number, and one process error that was then corrected (see the last section). A second, separate result on what the DeltaNet memory is used for was added on 2 Dec, tested on new kinds of text and reviewed independently. It has its own section below. A third result, also from 2 Dec, shows by a transplant of the recurrent state that the document's formatting convention is stored there, and has its own section too. **The framing of the first result against Cheng et al. changed on 2 Dec**, because their new paper (arXiv 2612.01267, posted 1 Dec) reports the value route in Qwen3.5 4B. See "Prior state of knowledge".

## The claim

In Olmicro 275M, 450M, 810M, 1.4B and 2.7B (attention without position encoding) and in Qwen3.5 0.8B and 2B base (attention with partial RoPE), every attention layer that holds induction heads finds its copy target through its **keys**. The "previous token" those keys need is written by the DeltaNet layer **directly in front of it**, through the **t-1 tap of that layer's value short convolution**. The DeltaNet layer's recurrent memory is not needed, and its query and key convolutions are not needed. Removing one such tap silences the induction heads of its own stage and leaves the other stages intact. In each Olmicro size the t-1 tap of a single head is enough on its own.

## Evidence

Numbers are shares of the copy effect on repeated random strings that survive an intervention, on confirmation strings unless marked. The share takes the lesioned run's own first-copy loss as its baseline. Against the intact baseline the single-carrier shares move by at most 0.03 (round 18b).

| | 275M | 450M | 810M | 1.4B | 2.7B | Qwen 0.8B | Qwen 2B |
|---|---|---|---|---|---|---|---|
| Attention position encoding | none | none | none | none | none | partial RoPE | partial RoPE |
| Main carrier → attention layer | 3 → 4 | 8 → 9 | 8 → 9 | 13 → 14 | 18 → 19 | 14 → 15 | 14 → 15 |
| Main carrier's v history removed | 0.15 to 0.29 | 0.15 to 0.25 | 0.00 to 0.09 | 0.23 | 0.33 | 0.51 | 0.59 |
| Main carrier, t-1 tap kept | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Main carrier's memory wiped | 0.99 to 1.00 | 0.95 to 0.97 | 0.99 to 1.00 | 1.01 | 1.00 | 1.00 | 1.00 |
| Damage patched into keys only | 0.23 to 0.33 | 0.06 to 0.13 | 0.00 to 0.11 | 0.18 | 0.37 | 0.75 | 0.91 |
| Damage patched into queries only | 0.97 | 0.96 | 0.99 to 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Any one q or k conv's history removed, lowest | 0.99 | 0.997 | 0.996 | 0.996 | 0.992 | 0.995 (expl.) | 0.996 (expl.) |
| All q convs' history removed together | | | | | | 1.00 (expl.) | 1.01 (expl.) |
| All v convs' history removed together | | | | | | 0.03 (expl.) | 0.03 (expl.) |
| Second carrier → attention layer | | 3 → 4 | | | 13 → 14, 8 → 9 | 10 → 11 | 10 → 11 |
| Both carriers removed | | 0.06 | | | 0.10 | 0.12 | 0.17 |

- **Rounds.** 275M is from round 4, 450M to 1.4B from round 8, 2.7B from round 14, Qwen from round 15, and the second carriers from rounds 17 and 18b. Every confirmation was pre-registered. Round 18 first ran on strings that rounds 8 and 15 had already used. A code review caught that, and round 18b repeated it on unused strings.
- **Memory is not quite free in Olmicro.** With the carrier's memory wiped, loss on the second copy rises by 0.01 to 0.54 nats in Olmicro, out of a drop of 12 to 13 nats. It is largest in 450M and smallest in 2.7B. In Qwen it rises by 0.02 to 0.05.
- **Patching in Qwen.** Keys-only patching is weaker in Qwen because the main carrier's damage also reaches attention 19 and 23, which this patch does not touch.
- **Induction heads die with their own carrier.** Without its own carrier, every stage's best induction head falls to between 0.01 and 0.20 attention on the copy target. The other stages stay within 0.09 of intact (`figures/fig5_carrier_per_stage.png`). One example is 275M's attention 4 head 3, which falls from 0.977 to 0.005.
- **No previous-token head in Qwen.** No attention head in Qwen is a previous-token head (max 0.07), despite RoPE.
- **One head is enough.** In Olmicro the key head's taps alone keep 0.994 to 1.003 (275M H5, 450M H5, 810M H2, 1.4B H6, 2.7B H12).
- **A carrier predicted in advance.** 2.7B layer 8 was predicted from the pattern before it was tested. Removing it drops attention 9's induction head from 0.69 to 0.04, while the controls (layers 7 and 10) leave it at 0.67 and 0.69.

**On the recall probe from Cheng et al.'s code** (round 16, the paired-prompt generator their code gives for their own trained models, 200 prompts, recall margin logit(B) − logit(D)), all seven models behave the same way (`figures/fig4_cheng_probe.png`).
- **Value history.** Removing all v-conv history wipes the margin out, keeping −0.23 to 0.08 of it.
- **Query history.** Removing all q-conv history keeps 0.73 to 1.16.
- **The usual carrier.** Removing its v history alone keeps 0.14 to 0.43.
- **How close the rebuild is.** One prompt in 200 sits one token outside their distance range, and the random draws come in a different order. For Qwen they used a different generator (512 tokens, one fixed needle set, clean-positive prompts only), which was not rebuilt here. Their paper does not say exactly which prompts its q-conv table used.

## What failed or is limited

- **Natural text.** The effect is real but not exclusive there. (The second review found that the two halves of the Wikipedia text share articles, so this was tested on new sections of partly the same articles.) Removing 275M's layer-3 tap hurts repeated-bigram tokens 1.61 times [1.42, 1.80] more than other tokens, and rare long-gap copy tokens 1.64 times [1.20, 2.09] more. I predicted at least 3 times both times, so both failed. The tap also does general work.
- **The NoPE prediction failed.** I predicted that Qwen's RoPE attention would do the previous-token step itself (round 15). It does not. By the written thresholds Qwen's main carrier (0.51 and 0.59 kept) narrowly missed "under 0.5", because Qwen splits copying between two stages.
- **Query history is not always free on the round 16 probe.** Removing it keeps 0.73 to 0.78 in Qwen 0.8B, Qwen 2B and 1.4B, under my 0.8 bar. It never comes close to the value conv's effect.
- **The share measure flatters broad lesions.** With memory wiped in every DeltaNet layer of Qwen 0.8B, the share is 0.76 as reported and 0.63 against the intact baseline (measured by the reviewer).
- **Round 18's strings were not fresh.** This was my error, corrected in round 18b.
- **Several round 17 thresholds were badly set.** One clause could not apply in 450M. 450M's earlier carrier alone also costs a third of copying (0.67, predicted at least 0.85).
- **Weights.** The carrier cannot be found from the conv weights alone (round 11).
- **Training.** The circuit is already complete at Olmicro's first saved checkpoint (step 1,000), so its birth cannot be seen.
- **Why Cheng's models differ is untested.** Their weights are not public. The remaining candidates are their training mix (50 to 70% repetition-filtered paragraphs over 30K steps), their small size, and their learned absolute position embeddings.
- **Software.** The fast fla kernels were not used. The models' own PyTorch paths were.

## Prior state of knowledge

- **Cheng et al. 2026, arXiv 2609.15545, "The Token Before the Value Is the Key"** (code github.com/ckpassenger/bind-match-copy). In their own 79M and 318M DeltaNet hybrids (fla GDN, NoPE attention, learned absolute position embeddings), removing the recurrent layers' query-conv history destroyed recall and removing value history barely mattered. They never lesioned Qwen3.5's convs and never wiped the recurrent state. They also find the signal enters through the receiver's source keys, which agrees with this result.
- **Cheng et al. 2026b, arXiv 2612.01267, "How Do RNNs and Transformers Divide Labor in Hybrid Language Models?"** (posted 1 Dec 2026, the day of this run, found on 2 Dec. I read section 2.2 and Appendices A and C.1 in the PDF). They say the route of the lag-1 shift depends on the layer's head-width ratio. Equal-width (1:1) models, such as their own 79M and 318M, route it through queries. The wide-value (2:1) Qwen3.5 4B routes it through values. For the released model their evidence is a lag-1 ablation of all branches together. A query-against-value lesion was run on their own models only, and no model below 4B appears. **This changes how the result here should be framed.** The value route in released Qwen3.5 is no longer a contrast with their work. It is their claim too. What this run adds is (a) the direct query, key and value lesions on released weights, in seven models, (b) one carrier layer per induction stage, directly in front of the attention layer, (c) that the carrier's recurrent state is not needed for within-window copying, and (d) a case that does not fit their rule. By their configs, Qwen3.5 0.8B and 2B are equal-width (16 key heads and 16 value heads of 128, where 4B and 9B have 32 value heads), and the Olmicro layers are wide-value (value heads of 256 against key heads of 128). All seven use the value route here, including the two equal-width ones (query history removed keeps 0.73 to 0.78 of the recall margin there, value history removed keeps about 0). Notes in `NOVELTY.md`.
- **Zeng, Feng and Chen 2026, arXiv 2611.01909.** Linear-attention layers build the query for a softmax reader in Qwen3.5 and Granite 4.0 (key-value lookup, not induction).
- **Arora et al. 2025 (arXiv 2505.15105) and the H3, Zoology and Based line.** Short convolutions implement the shift needed for associative recall in toy and Mamba models.
- **Olmicro itself.** Nothing on it as of 1 Dec 2026.

## Side results

- **The carrier's memory hurts long-gap recall.** On the round 16 probe, wiping it raises the recall margin in all seven models (1.26 to 1.94 times). On repeated strings, removing the carrier's conv history and wiping its memory hurts less than removing the history alone (Qwen 0.61 against 0.51 and 0.80 against 0.58, repeated on fresh strings).
- **Key-conv history hurts recall too.** On the round 16 probe, removing all key-conv history raises the margin in six of seven models (1.45 to 3.52 times). 275M is the exception (0.73).
- **The end-of-text wipe.** The forget gate wipes DeltaNet memory at end-of-text in 59 of 64 heads (275M). That helps after a change of domain and hurts within one (round 6b, exploratory).
- **Negative eigenvalues.** Writes in the negative-eigenvalue range are used by some heads but barely matter (rounds 6 and 9).
- **Training dynamics.** In 275M, the circuit concentrates into layer 3 by step 2,000, and attention 9 learns its own induction heads much later (round 5).

## A second result. The DeltaNet memory works mostly at short range (rounds 19a to 26, 1 to 2 Dec)

This is separate from the copy circuit above. It asks what the recurrent memory is for on ordinary text.

**The general part, which held everywhere it was tested.**
- **The memory matters a lot.** Wiping it in every DeltaNet layer costs 2.1 to 3.5 nats per token, in all seven models and on three kinds of text (Wikipedia, Python code, fiction).
- **Most of that is short range.** Extra forgetting was added to every DeltaNet layer so that nothing in memory outlives a set half-life. A half-life of 2 tokens gives back 0.40 to 0.67 of the wipe's cost. 16 tokens gives back 0.82 to 0.95, and 256 tokens gives back 0.98 to 1.00. These three claims held in all 21 model-and-text cells of round 22, on passages no model here had seen (`figures/fig8_reach_new_text.png`). Round 20 had confirmed them first on three models.
- **The first DeltaNet group helps new words most.** Shortening only the first group costs new tokens at least as much as seen tokens in all 21 cells.

**The last DeltaNet group holds how the document is written (rounds 21b to 26).**
- **How it was found.** On Wikipedia, shortening the last group to a 4-token half-life costs words already seen in the passage 0.28 to 1.21 nats and new words 0.00 to 0.26, in all seven models (rounds 21b and 22, `figures/fig7_where_reach_lives.png`). On code and fiction the effect was small (`figures/fig9_last_group_new_text.png`), and my written claims about its size failed there in 5 to 7 of 21 cells.
- **Why Wikipedia differed (round 24, exploration).** wikitext-103 writes punctuation with a space in front. Those spaced tokens carry most of the effect. With the formatting undone on the same passages, the last group's cost on seen tokens falls to the level of fiction in all seven models (for example 1.13 to 0.39 nats in 450M, with fiction at 0.32). I had guessed rare names were the main cause, and that was wrong.
- **Confirmed by making the effect appear (round 25, used once).** 16 passages from four novels not used before were rewritten with a space before punctuation. In all seven models the last group's cost on seen tokens rose 2.3 to 14 times, the rise was on punctuation tokens only (1.34 to 4.31 nats, word tokens moved by at most 0.03), and shortening the first group did nothing of the kind. Five of six claims held in all seven models.
- **What the model does without that memory.** At a spaced comma, the intact models give the ordinary comma a probability of 0.01 to 0.04. With the last group shortened they give it 0.24 to 0.38, and the spaced comma falls from 0.25 to 0.47 down to 0.01 to 0.14 (`figures/fig10_format_memory.png`). The model forgets the document's convention and falls back to ordinary punctuation. The sixth claim, about this margin, missed its side conditions in two models. 275M's intact margin was 1.73 nats against a claimed 2, and 1.4B's first group cost 1.03 nats against a limit of 1.
- **Other conventions (round 26, exploration).** Curly quote marks depend on the last group in all seven models (0.41 to 1.37 nats, against 0.07 to 0.34 for the first group). Tabs and 2-space indents do so only in the Olmicro models up to 1.4B. Nothing else is as clean as the spacing convention.
- **A second, smaller job. Rare recurring words.** With formatting out of the way, the last group's cost falls on the rarest third of the seen word tokens (0.31 to 1.35 nats in Olmicro 275M to 1.4B, 0.05 to 0.16 in 2.7B and Qwen) and not on the commonest third (about 0), on every kind of text. Confirmed on the new fiction as claim G6.
- **New words need a shorter reach than seen words on wikitext only.** At a half-life of 4 the gap is 0.06 to 0.19 on Wikipedia and 0.00 to 0.06 on code and fiction. Given round 24, this too is probably the spaced punctuation.
- **One layer holds most of the last group's effect in the smaller models** (275M layer 8, 810M layer 12, Qwen 0.8B layer 21, on Wikipedia). In 2.7B no single layer stands out. This was measured before the format explanation and has not been redone with it.

**Limits.**
- **Text.** Code is one language from one project. Fiction is eight novels in all, four passages each, so its intervals are too narrow.
- **Conventions the model knows.** The spacing convention is one these models have surely seen often in training. A made-up convention was tested in the third result and the state carries much less of it. The quote and indentation results are exploration.
- **Located on 2 Dec.** See the third result below. In 2.7B the convention is not confined to the last group, so "the earlier groups do not" above holds for the first group in all seven models and for all earlier groups in six.
- **The Wikipedia split shares articles.** The split cuts at section headings, so "unused" Wikipedia passages were new sections of partly the same articles (round 20's confirmation shares 5 articles with its exploration, and round 22's Wikipedia set shares 6 with round 21b). The code and fiction sets are fully new.
- **The intervention.** Forcing a short half-life is still an unusual state for the model, and copy tokens behave differently in Olmicro and Qwen, so nothing is claimed about them.
- **One claim in round 21b was a tie.** "The last group is the costliest overall" missed in Qwen 2B by 0.001 nats, which is inside the rounding noise of that model.

**Prior work.** Lee et al. 2026 (arXiv 2610.06750) cut the recurrent state at segment boundaries in Qwen3.5-4B and Nemotron-H and found that hybrids lean more on attention for question answering, with the recurrent layers mattering more for language modelling. They give no reach in tokens, no per-layer split and no token kinds. Liu et al. 2026 (arXiv 2609.14320) and Feng et al. 2026 (arXiv 2610.41994) study decay timescales in models they trained, for long-range retrieval. I read these three through a summary and not in full, so check them before citing. I found no measurement of how short the reach can be made in a released hybrid.

## A third result. The formatting convention is stored in the DeltaNet recurrent state, and can be moved (rounds 27 to 32, 2 to 3 Dec)

The second result showed the convention is lost when the last DeltaNet group forgets faster. This one asks where it is kept and whether the recurrent state alone is enough to carry it.

**Where (round 27a, exploration).** Shortening one layer at a time, the convention sits in one or two layers at the end of the DeltaNet stack, and within the top layer one head gives 0.69 to 1.05 of that layer's effect. It is a long-reach memory. A 16-token half-life in that layer gives back only 0.15 to 0.62 of what wiping it costs, where for the memory as a whole 16 tokens gave back 0.82 to 0.95. In 2.7B a layer one group earlier (layer 23) matters nearly as much as the top layer.

**The transplant (round 28, confirmed once on 24 passages from six unseen novels).** A plain document is run as usual, except that the last DeltaNet group reads the next few words from the recurrent state left by the same text written with spaced punctuation. Every attention layer still sees the plain document (`figures/fig11_transplant.png`).
- **The state is enough.** In six of seven models the transplant moves 0.69 to 0.87 of the gap between the plain and the spaced document, measured as log P(spaced token) − log P(ordinary token). The spaced token's probability goes from about 0.00002 to 0.12 to 0.26, where the true spaced document gives 0.24 to 0.30.
- **It is not tied to the document.** The state from a different novel written the same way moves just as much (0.70 to 0.88). A different novel's plain state moves nothing (at most 0.006), and neither does the first group's state.
- **Mostly one or two heads.** In six models the top quarter of the top layer's heads carry 0.93 to 1.00 of that layer's part.
- **Both ways.** Putting the plain state into the spaced document removes 0.51 to 0.86 of the gap in all seven.
- **2.7B.** The last group moves 0.49 there, the groups before it 0.23, and all DeltaNet layers together 0.84. So "the DeltaNet state carries the convention" holds in all seven models (0.78 to 0.90 with every DeltaNet layer transplanted). "The last group carries it" holds in six. Round 31 below shows that in 2.7B the last two groups carry it.
- **Claims.** Of nine written claims, four held in all seven models (controls, the made-up convention's pattern, the reverse transplant, and the 2.7B prediction about earlier groups). Four held in six and failed in 2.7B. The ninth, a numerical check, failed by the letter in the four bfloat16 models through rounding, as noted before the run. The check it stands for (the plain run passed through the patch path does not move the margin) held in all seven.

**A fixed component (round 29, confirmed once on the same new passages).** The difference between the spaced and the plain state was averaged over 16 passages from four novels and added to the plain state of 24 passages from six other novels.
- **It does what the transplant does.** 0.71 to 0.90 of the gap in six models (0.48 in 2.7B).
- **It is low rank.** Four directions per head give 0.92 to 0.99 of the full effect, in all seven.
- **It is mostly specific.** The component of a different convention raises log P(spaced comma) by 0.8 to 3.0 nats, where the spaced one raises it by 7.2 to 10.6.
- **Taking it out works too.** Subtracting it from a spaced document's state removes 0.51 to 0.84 of the gap in all seven.
- **Claims.** Of six written claims, three held in all seven and three held in six, failing in 2.7B. One of those three failures (the head's half-life) comes from a biased measure the reviewer caught.

**Free writing (round 30, confirmed once on 12 of the new passages).** The model writes 40 tokens greedily after the prefix. Counted are punctuation marks written with a space in front and without.
- **Olmicro 275M to 1.4B.** The plain document with the last group's state from the spaced document writes 412 spaced marks against 12 ordinary ones, and 47 of 48 passages go that way. With the state from another novel it is 407 against 30. With another novel's plain state it is 0 against 243. Adding the fixed component of round 29 gives 337 against 35 (45 of 48 passages), and subtracting it from the spaced document leaves no spaced mark at all.
- **The reverse works in every model.** A spaced document given the plain document's last-group state writes ordinary punctuation, 2 spaced marks against 363 over all seven models.
- **Qwen.** The transplant flips 13 of 24 passages, and the fixed component 6 of 24. So in Qwen the last group's state is always needed to keep the convention and only sometimes enough to start it.
- **2.7B.** The last group's state does not start the convention (3 against 46) but removing it ends it (2 against 47).
- **Claims.** Of seven written claims, five held in every model they covered. The transplant claim failed in Qwen 0.8B on the passage count (6 of 12, not a majority). The fixed-component claim, which was a guess not seen in exploration, held in the four Olmicro models and failed in both Qwen models.
- **An example (810M, a passage of Conan Doyle).** The plain run wrote "... Roylott has been very kind to me, and I have been able to pay him my debt." With the transplant it wrote "... Roylott has been very kind to me , and I have been able to do what I had hoped to do .” “Very well ,” said Holmes , ...".

**Two closing runs (rounds 31 and 32, confirmed once on 24 passages from six further novels, 3 Dec).** Fourteen claims were written after an exploration on used passages, and all fourteen held (`figures/fig12_closing.png`, `results/r31_32_judgement.json`).
- **Olmicro 2.7B keeps the spaced convention in its last two groups.** The last group moves 0.50 [0.49, 0.52] and the second-to-last group alone 0.25. The two together move 0.84 [0.83, 0.85], against 0.86 for all DeltaNet layers, and the layers outside those two groups move 0.00. From another novel the two groups move 0.87, and another novel's plain state −0.01. P(spaced token) reaches 0.22, where the true spaced document gives 0.27. The reverse removes 0.78.
- **2.7B in free writing (12 passages).** With the state of the last two groups the plain document writes 67 spaced marks against 6 and 11 of 12 passages go mostly spaced. With another novel's two groups all 12 do. With the last group alone none does (0 against 49). With another novel's plain state in all DeltaNet layers none does (0 against 54). The reverse writes no spaced mark (0 against 53).
- **A second convention, curly against straight quote marks, all seven models.** The books print curly marks, and the plain form replaces them with straight ones. The last group's state from the curly document moves 0.83 to 0.96 of the preference for the curly mark, on every one of the 24 passages in every model. Another novel's curly state moves 0.83 to 0.96. Another novel's straight state moves at most 0.008 and the first group at most 0.002. The reverse removes 0.79 to 0.97. Speech tags give 0.76 to 0.94 and apostrophes 0.89 to 0.98.
- **In probability the transplant is nearly complete here.** P(curly mark) is 0.57 to 0.63 with the transplant, which is 0.96 to 0.99 of what the true curly document gives, and 0.001 to 0.003 in the straight document.
- **Quotes in free writing (12 passages, seed " He said,").** After the transplant no model wrote a single straight mark (44 to 73 curly marks each). After another novel's straight state, and after the reverse, no model wrote a single curly mark.
- **The place depends on the convention.** In 2.7B the last group alone carries the quote convention (0.96), although it carries only half of the spaced one.
- **Limits of these two runs.** The 2.7B free-writing control is the all-layer plain state. The curly and straight prefixes differ by 0 to 20 characters at the left edge in 8 to 10 of the 24 passages. About half of the quote prefixes end inside open speech. Free writing has no pass-through check of its own. In one free-writing row a run of spaced full stops inflates the mark count (96 against 1), so the passage counts are the fairer numbers. Curly is the printed form, so only the straight form is an edit.

**A made-up convention (rounds 28 and 29, same runs).** Every comma was written as ` ~`, which the models have very likely never seen. The transplant moves 0.66 to 0.80 of the log-margin gap in 450M, 810M and 1.4B and 0.25 to 0.35 in the other four, as claimed in advance. But in probability it gives at most 0.016, where the true tilde document gives 0.10 to 0.34. For a convention the model has only just met, the state holds a signal in the right direction and most of the behaviour comes from elsewhere, presumably attention reading the tildes in the text.

**Limits.**
- **Sufficient is not the same as stored there.** A layer with a short memory that is topped up from below can move a lot by transplant without being where the convention is kept (layer 28 of 2.7B does this). The evidence for where it is kept over hundreds of tokens is the half-life sweep of round 27a, which is exploration. Free writing is greedy, 40 tokens long, and feeds on itself once one mark is written, so the per-passage counts are the fairer number. Round 31 later tested 2.7B in free writing with the last two groups and with all DeltaNet layers (see the closing runs above).
- **Two familiar conventions.** The strong result is for wikitext spacing and for curly quote marks, both known to the models from training. The made-up one behaves differently.
- **Fiction only.** Both the fitting and the test passages are novels from the nineteenth and early twentieth century, sixteen in all.
- **One prefix length** (384 tokens), and the spaced prefix covers 2 to 7% fewer words than the plain one because both are cut to the same number of tokens.
- **Log-margin shares flatter small probabilities.** I give probabilities beside every share for that reason.
- **Exploration first.** Each confirmation followed an exploration on other passages with the same script, and 2.7B's exploration came in after the claims were written.

**Prior work.** Afendulev et al. 2026 (arXiv 2609.04434, Findings of EMNLP 2026) are the direct precedent. They swap the whole recurrent state between two contexts in Qwen3.5 4B and 9B and Falcon-H1 and show that the answer's language and persona follow the recurrent side while the retrieved value follows attention. Their language is set by an explicit instruction, and they swap the whole state or half of the layers. What is added here is a convention the model picks up from the text with no instruction, a measured share, the localisation to the last group and to one or two heads, the cross-document test, the fixed low-rank component, and the small released models. Mia and Amini 2026 (arXiv 2611.40077) scale every decay rate in Qwen3.5 to shorten reasoning, which is the same kind of edit as the half-life used here. Cheng et al. 2026b (section 4) report that the leading directions of the state are shared across documents, which is related to the fixed component. Young 2026 (arXiv 2605.12770), Paulo et al. 2024 (arXiv 2404.05971) and Pióro et al. 2024 (arXiv 2406.08423) steer or reuse recurrent states in other ways. I read Afendulev et al. through a fetched summary with quotes, and the others by abstract, so they need a proper read before citing. The search is recorded in `NOVELTY.md`.

## Pilots that did not lead anywhere (round 19, exploration)

- **Repeating and swapping units (19b).** Running a middle unit twice costs 0.06 to 0.20 nats. Qwen's middle units tolerate swapping and 810M's do not. This is already known for plain transformers.
- **Shared representation space (19c).** All seven models align far above chance on 896 passages (0.72 to 0.84, chance about 0.01), and Olmicro with Qwen is only 0.03 to 0.05 below Olmicro with Olmicro. A bag-of-words control aligns 0.45 to 0.51 with every model and the untrained model already scores 0.25, so much of this is which words a passage holds. It fits Huh et al. 2024 and adds nothing new.

## How to check

- **The base run.** `./reproduce.sh` sets up the environment, fetches Olmicro 275M, 450M and 810M at pinned commits (about 3 GB), and reruns rounds 1, 4 and 7.
- **The transplant.** `MEMORY=1 ./reproduce.sh` also reruns the transplant (round 28), free writing (round 30) and the curly-quote transplant (round 32) on the same three models, on the passages in `texts/`.
- **The Qwen rounds.** `QWEN=1 ./reproduce.sh` also fetches Qwen3.5-0.8B-Base at a pinned commit (1.7 GB) and reruns rounds 15, 16 and 18b on it, in about 25 minutes.
- **The memory result.** `src/r22_prep_texts.py` rebuilds the passages (it needs the CPython 3.13.0 source archive and four Project Gutenberg texts in `bulk/data/r22_raw/`, checksums in `bulk/data/r22_texts.json`). `src/r22_new_text.py <name>` runs one model in 3 to 20 minutes and `src/r22_analyse.py` checks the claims. The format test is `src/r25_prep_texts.py`, then `src/r25_format.py <name> confirm` and `src/r25_analyse.py`.
- **The other rounds.** Every other round is one script in `src/`, named after its round and described in `RESEARCH_LOG.md`.
- **Safety and versions.** Every step runs in a memory cage. Model commits are in `RESEARCH_LOG.md`, rounds 0 and 14 to 18.

## Independent check

Four separate reviews, each given the code and not the conclusions, tested the mechanics directly.

**First review, of the copy-circuit scripts** (Olmicro 275M, 450M, 810M and Qwen 0.8B, tests in `review/`).
- **Confirmed correct.** The tap order, Qwen's q, k, v channel split, the memory wipe, exact restoring of weights after each lesion, the path patching, the loss slices, the induction-score index and the per-head layout.
- **Found.** Round 18's reused strings (fixed in round 18b), the share measure's bias for broad lesions, the small memory cost in Olmicro, and the limits of the probe rebuild. All four are stated above.
- **Not covered.** 1.4B, 2.7B and Qwen 2B, and the scripts of rounds 1 to 6, 9 and 10.

**Second review, of the memory scripts** (rounds 20 and 21, tests in `review/round20_21/`).
- **Confirmed correct.** The extra forgetting scales a value written s tokens back by exactly 2^(−s/h) and changes nothing else. The wrapper is the code path both model families use. Layer selection, token kinds, loss alignment and the arithmetic are right.
- **Found.** The Wikipedia split shares articles between halves, so confirmations on "unused" Wikipedia text were on new sections of partly the same articles, and their intervals are too narrow. This also touches the natural-text test of round 4. The older memory wipe (`A_log = 20`) can leave single tokens unwiped through rounding. Two built-in checks could never fail.
- **Followed up.** Round 22 repeated the memory tests on code and fiction, which are fully new. Round 23 compared the two wipes on every model. On the carrier layer they agree on every token, so the copy-circuit claim that the carrier's memory is not needed stands. With all layers wiped they differ on single tokens in four models and the reported shares move by at most 0.0004.
- **Not covered.** The larger models, 1,024-token runs, and the scripts of rounds 22 and 23, which reuse the reviewed mechanism.

**Third review, of the transplant scripts** (rounds 28 and 29, tests in `review/round28_29/`, run on the CPU while the exploration ran, without reading results).
- **Confirmed correct.** Reading from a given initial state equals continuing the recurrence from it, for both model families' kernels, also when the prefix length is not a multiple of the chunk size and when rows are padded. The saved state is the state after exactly 384 tokens. Every prefix has 384 tokens, the endings tokenise the same after both prefixes, partner passages are always from another novel, and the fitting and test novels do not overlap. Both scripts' numbers were rebuilt by a second route (the model's own cache with swapped states) to within 0.00001. The identity check can fail when the patch is broken.
- **Found.** The head half-life averaged the decay over all positions and so read too short (a second measure was added). The made-up convention's claims are weaker than they sound, because its margin shares the ordinary comma's probability with the spaced one. One claim could hardly fail (rank 1 below rank 4). The numerical identity check would fail in bfloat16 by rounding. The spaced prefix always ends in a spaced full stop one token before the ending, and that token alone moves 0.11 in 275M, while the state without it still moves 0.76 against 0.79.
- **Not covered.** The real Qwen and bfloat16 models, GPU runs, and round 30.

**Fourth review, of the closing-run scripts** (rounds 31 and 32, tests in `review/round31_32/`, run while the confirmation was running and without reading its results).
- **Confirmed correct.** Both scripts were run unchanged on a small random model on the CPU, and every row and every written token matched the model's own cache route with swapped states. The quote tokens are single tokens in both tokenisers. Partner passages are always from another novel, and the 24 new passages do not overlap any passage used earlier.
- **Found.** The judging script tested only half of claim Q8 (fixed before the confirmation was read). The 2.7B free-writing control is the all-layer plain state. The curly and straight prefixes differ by 0 to 20 characters at the left edge in 8 to 10 of the 24 passages. Free writing has no pass-through check, and about half of the quote prefixes end inside open speech. All are stated with the closing runs above.
- **Not covered.** The real models on the GPU, and rounding in the four bfloat16 models during free writing.

