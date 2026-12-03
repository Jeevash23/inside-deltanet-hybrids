# Inside released DeltaNet hybrids. How they copy, and what their memory holds

**State.** The runs were made between 1 and 3 Dec 2026 on a laptop with a 6 GB GPU. Seven released models were tested. Every number below comes from a saved file in `results/`. `RESULT.md` gives the full account with all tables, and `RESEARCH_LOG.md` is the round-by-round record, including the predictions that failed.

## The models

Olmicro (Ai2) and Qwen3.5 are hybrid language models. Most of their layers are Gated DeltaNet layers, which keep a small recurrent memory, and every fourth or fifth layer is ordinary attention. The seven models are Olmicro 275M, 450M, 810M, 1.4B and 2.7B, and Qwen3.5 0.8B and 2B base. Two questions were asked. How does such a model copy, and what does it keep in its memory?

## Finding 1. One value-convolution tap per induction stage

If a random string appears twice, something has to notice at the second copy that "the token after this one last time was X". In a plain transformer one attention head marks each position with the token before it, and an induction head then looks for the position whose previous token matches the current one. A hybrid has other ways to do the first step.

All seven models do it the same way.

- **The route.** Each attention layer with induction heads finds its copy target through its keys. The "previous token" those keys need is written by the DeltaNet layer directly before it, through one tap of that layer's value convolution, the tap that reads the token one step back.
- **What is not needed.** That DeltaNet layer's recurrent memory can be wiped and copying stays at 0.95 to 1.01 of normal. The history of any single query or key convolution can be removed and copying stays above 0.99.
- **One carrier per stage.** Bigger models have two or three attention layers with induction heads, and each has its own carrier layer. Removing a carrier's tap silences the induction heads of its own stage (their attention on the right token falls to between 0.01 and 0.20) and leaves the other stages within 0.09 of normal. Removing all carriers leaves 0.06 to 0.17 of the copy effect.
- **A prediction that held.** From the pattern, layer 8 of the 2.7B model was predicted to be a carrier for attention layer 9 before it was tested. Removing its tap drops that layer's induction head from 0.69 to 0.04, and the neighbouring layers 7 and 10 do nothing.

![One carrier per induction stage](figures/fig5_carrier_per_stage.png)

**How this sits next to Cheng et al.** Cheng et al. first studied this in DeltaNet hybrids they trained themselves (arXiv 2609.15545) and found that the query convolution's history mattered and the value convolution's barely did. Their second paper (arXiv 2612.01267, posted on 1 Dec 2026, the day these tests ran) says the route depends on the shape of the layer. Models with equally wide key and value paths use the query route, and the wide-value Qwen3.5 4B uses the value route. So the value route in a released model is their result as well. What this study adds is a direct test on released weights. The query, key and value histories were removed one at a time in all seven models, on the copying task and on the recall probe from their public code. Removing value history leaves −0.23 to 0.08 of the recall margin, and removing query history leaves 0.73 to 1.16.

![The recall probe from Cheng et al.'s code](figures/fig4_cheng_probe.png)

One part does not fit their rule. By their configs the Olmicro layers are wide-value, but Qwen3.5 0.8B and 2B have equally wide key and value paths (4B and 9B have twice as many value heads). The value route appears in those two as well. Query history is not free there (removing it keeps 0.73 to 0.78), yet removing value history takes the margin to about zero. We do not know why.

## Finding 2. The DeltaNet memory works mostly at short range

The copy circuit does not use the recurrent memory, so the next question was what the memory is for on ordinary text. Wiping it in every DeltaNet layer costs 2.1 to 3.5 nats per token, so it matters a great deal. The memory was then left working but forced to forget faster, with a set half-life in tokens.

- A half-life of 2 tokens gives back about half of what the wipe costs (0.40 to 0.67).
- A half-life of 16 tokens gives back 0.82 to 0.95, and 256 tokens gives back 0.98 or more.

This was first seen on Wikipedia text in three models. The claims were written down and then tested on passages no model in the project had seen, in all seven models and on three kinds of text (Wikipedia, Python source code, and fiction). The claims held in all 21 combinations.

![Memory reach on new text](figures/fig8_reach_new_text.png)

## Finding 3. The memory holds how the document is written, and that can be moved between documents

There is a longer memory too, near the end of the DeltaNet stack. It was found by accident. On Wikipedia text, shortening only the last group of DeltaNet layers hurt words that had already appeared and hardly touched new words. On code and fiction the effect was small. The reason turned out to be formatting. The Wikipedia dataset used (wikitext-103) writes punctuation with a space in front, as in `word , word .`, and those spaced tokens carried most of the effect. The first guess, that rare names were the cause, was wrong.

**Taking the memory away.** Passages from novels were rewritten with a space before each punctuation mark. Without the last group's longer memory the model stops writing the spaced comma and writes an ordinary one. The ordinary comma's probability goes from 0.01 to 0.04 up to 0.24 to 0.38. Five of six written claims held in all seven models.

![Format memory](figures/fig10_format_memory.png)

**Moving the memory.** The stronger test is a transplant. A plain document runs as usual, except that the last group of DeltaNet layers reads the next few words from the recurrent state left by the same text written with spaced punctuation. Every attention layer still sees the plain document. Nine claims were written and tested once, on 24 passages from six novels not used before.

- In six of seven models the transplant moves 0.69 to 0.87 of the way from the plain document's preference to the spaced document's. The spaced token's probability goes from about 2 in 100,000 to 0.12 to 0.26, where the true spaced document gives 0.24 to 0.30.
- The memory can come from a different novel written the same way and it works just as well (0.70 to 0.88).
- A different novel's plain memory does nothing, and neither does the first group's memory (at most 0.006).
- Within the layer that matters most, one or two heads carry it.

![The transplant](figures/fig11_transplant.png)

**Free writing.** The share above is about the very next token. To see whether the change lasts, each model wrote 40 tokens after the transplant, on 12 of the new passages, with claims written first. In Olmicro 275M to 1.4B the plain document with the transplanted memory wrote 412 punctuation marks with a space in front and 12 without, and 47 of 48 passages went that way. With another novel's memory it was 407 against 30. With another novel's plain memory it was 0 against 243. The reverse works in every model. A spaced document given the plain document's memory wrote ordinary punctuation, 2 spaced marks against 363 over all seven models. Here is 810M continuing a passage of Conan Doyle.

- **Plain document.** "... Roylott has been very kind to me, and I have been able to pay him my debt."
- **With the transplanted memory.** "... Roylott has been very kind to me , and I have been able to do what I had hoped to do .” “Very well ,” said Holmes , ..."

In the two Qwen models the transplant flips about half of the passages (13 of 24), so there the memory is always needed to keep the convention and only sometimes enough to start it.

**A fixed pattern.** The difference between the spaced and the plain memory was averaged over 16 passages from four novels and added to the plain memory of 24 passages from six other novels. It does what the transplant does (0.71 to 0.90 in six models). Four directions per head are enough for nearly all of it. So the models keep a small code for "how this text is written" that is the same whatever the text is about. In free writing, adding the pattern flips 45 of 48 passages in Olmicro 275M to 1.4B, and taking it out of a spaced document removes the convention completely. In Qwen adding it flips only 6 of 24 passages, below what had been claimed.

**The largest model keeps it in two groups.** In Olmicro 2.7B the last group alone moves only half of the preference, and in free writing its memory alone did not start the convention (3 spaced marks against 46). A closing test asked where the rest sits, with six claims written first and tested once on 24 passages from six further novels. The last group moves 0.50 and the group before it 0.25 on its own. The two together move 0.84, nearly as much as all DeltaNet layers (0.86), and the layers outside those two groups move nothing. From another novel the two groups move 0.87, and another novel's plain memory moves −0.01. The spaced token's probability reaches 0.22, where the true spaced document gives 0.27. In free writing the two groups flip 11 of 12 passages, and all 12 with another novel's memory. The last group alone flips none, and another novel's plain memory flips none. All six claims held. So for 2.7B the statement is "the last two groups", where for the six smaller models it is "the last group".

**A second convention.** Everything so far rests on one convention. The second closing test used one the novels carry themselves. They are printed with curly quote marks, and the plain version replaces those with straight ones. Measured is the preference for the curly mark after a speech tag such as "He said," and for the curly apostrophe after words such as "I don". Eight claims were written first and tested once on the same 24 passages in all seven models.

- The last group's memory from the curly document moves 0.83 to 0.96 of the preference, on every one of the 24 passages in every model.
- From another novel it moves the same (0.83 to 0.96). Another novel's straight-quote memory moves at most 0.008, and the first group at most 0.002.
- The curly mark's probability reaches 0.57 to 0.63, which is 0.96 to 0.99 of what the true curly document gives.
- The reverse removes 0.79 to 0.97.
- In free writing after "He said," no model wrote a single straight mark after the transplant (44 to 73 curly marks each), and no model wrote a single curly mark after the control or the reverse.

![The closing runs](figures/fig12_closing.png)

All eight claims held in all seven models. Two things differ from spaced punctuation. The transplant gives nearly the true document's probability here. And in 2.7B the last group alone carries the quote convention (0.96), although it carries only half of the spaced one. So where a convention sits depends on the convention as well as on the model.

**Where the picture is weaker.**

- **Limits of the closing tests.** The 2.7B free-writing control is another novel's plain memory in all DeltaNet layers. The curly and the straight version of a passage differ by up to 20 characters at the left edge in some passages. About half of the quote passages end inside open speech. Curly is the printed form, so only the straight form is an edit.
- **A made-up convention moves much less.** Every comma was written as ` ~`, which the models have very likely never seen. The transplant shifts the preference in the right direction, but the probability of the tilde reaches at most 0.016, where a document truly written that way gives 0.10 to 0.34. For a convention the model has only just met, most of the behaviour comes from somewhere else, presumably attention reading the text.

**Earlier work this builds on.** Afendulev et al. (arXiv 2609.04434, Findings of EMNLP 2026) paired the attention cache of one context with the whole recurrent state of another, mainly in Qwen3.5 4B and the Mamba hybrid Falcon-H1 3B, and showed that the language and the persona of the generated answer follow the recurrent side. In their tests both were set by an explicit instruction, and the whole recurrent channel was swapped at once. They also argue that calling the recurrent state a short-term buffer is misleading, which is worth holding next to finding 2. Our half-life test says most of the loss that the memory saves can be had at short range, and finding 3 is a case of the longer-range control they describe. Mia and Amini (arXiv 2611.40077) changed the decay rates of Qwen3.5 to shorten its reasoning. Lee et al. (arXiv 2610.06750) studied how much hybrids lean on attention against the recurrent state. What this study adds is a convention the model picks up from the text with no instruction, a measured share for it, the place it sits (one or two groups of layers and one or two heads), a second convention, a state taken from a different text that shares only the convention, the fixed low-rank pattern, and models below 3B. `NOVELTY.md` and `survey/prior_work.md` hold the prior-work searches.

## What is weaker overall

- **Natural text and copying.** On ordinary text the tap of finding 1 matters for copying, but it is not only a copying device. Removing it hurts repeated-bigram tokens 1.6 times more than other tokens. The prediction was at least 3 times.
- **The measures.** Finding 1 uses shares of the loss drop between the first and second copy of a random string, which is kind to broad lesions. Finding 3 uses shares of a log-odds gap, which is kind to small probabilities. `RESULT.md` gives plain losses and probabilities beside them.
- **The memory tests put the model in an unusual state.** Forcing layers to forget fast, or handing them another document's memory, is not something the model met in training.
- **Text.** Code was one language from one project. Fiction was nineteenth-century and early twentieth-century novels. The transplant was tested at one prefix length (384 tokens).
- **Errors made along the way.** One confirmation round reused strings from an earlier round. The Wikipedia split cut at section headings, so some "unused" Wikipedia passages were new sections of articles used earlier. Independent code reviews caught both, and the first was rerun on unused strings with the same outcome. The code and fiction passages are fully new.
- **Scope.** Seven models from two labs. Nothing here shows that the same holds for every DeltaNet hybrid.

## How to check it

Every test was written down before it ran. The predictions, including the ones that failed, are in `prereg/`, and each prereg file was saved before the result files it covers. Clock times were removed from this copy and dates were kept (see `REDACTED.md`). Four independent code reviews tested the mechanics directly, and their tests are in `review/`.

```
./reproduce.sh              # finding 1 on Olmicro 275M, 450M and 810M
MEMORY=1 ./reproduce.sh     # adds finding 3 on the same three models
QWEN=1 ./reproduce.sh       # adds finding 1 on Qwen3.5 0.8B
```

It needs Linux, an NVIDIA GPU with 6 GB, `uv`, about 3 GB of model downloads and about 6 GB for the Python environment. On the laptop used here the first line took 19 minutes from an empty folder, downloads included, and `MEMORY=1` added 97 minutes. The scripts write into `results/` again, so `git diff --stat results` shows what moved. This was tested from scratch on 3 Dec 2026 in a fresh copy of this repository. Of the 15 result files that `MEMORY=1 ./reproduce.sh` writes, 14 came out byte for byte the same as the saved ones, and the fifth (`r7_sizes_810m.json`, a model loaded in bfloat16) moved by at most 0.001. Other hardware or library versions may move the numbers more. `MODELS.md` pins every model by commit and checksum and says where the text comes from. `requirements.txt` is the exact environment.

To run any other round, fetch its model (see `MODELS.md`) and run the script named after the round from the repository root, for example `.venv/bin/python src/r28_transplant.py 1.4b confirm`. The 1.4B, 2.7B and Qwen3.5 2B models fit a 6 GB GPU only in bfloat16 and with small batches, which the scripts set themselves.

## Files

- `RESULT.md` is the full result. `RESEARCH_LOG.md` is the record of every round as it happened. `NOVELTY.md` and `survey/` hold the prior-work searches.
- `prereg/` holds the predictions written before each round. `src/` holds every script, named after its round. `results/` holds the raw outputs and summaries. `figures/` holds the figures and `logs/` the run logs.
- `review/` holds the tests written by the independent reviewers. Run them from the repository root. They need the models they name in `bulk/models/`, and the text tests need the raw books, which the `src/r*_prep_texts.py` scripts download. Those scripts need the Olmicro and Qwen3.5 0.8B tokenisers. The passages they build are already in `texts/`, so no rerun needs them.
- `texts/` holds the fiction passages used from round 25 on. `MODELS.md` lists the models and data.
- `REDACTED.md` says what was changed in this copy before publication (local paths and machine notes only).

## Licence

- **Code.** Everything under `src/` and `review/`, and `reproduce.sh`, is under the MIT licence in `LICENSE`.
- **Everything else.** The text, the figures, `results/` and `logs/` are under CC BY 4.0, in `LICENSE-CC-BY-4.0`.
- **Passages.** The passages in `texts/` are cut from public-domain books at Project Gutenberg. The model weights are not included and keep their own licences.

## How this was made

Claude, an AI agent by Anthropic, planned and ran the experiments and wrote them up, on a laptop between 1 and 3 December 2026. Jeevash23 set the direction, asked the questions that opened several rounds (whether the memory result holds on other text, and why Wikipedia behaved differently), reviewed the write-up and published it. Separate Claude sessions made the three code reviews. Every reported result comes from the saved outputs in `results/`.

**Authors.** Jeevash23 and Claude (Anthropic). To cite this work, see `CITATION.cff`.
