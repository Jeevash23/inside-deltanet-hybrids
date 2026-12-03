# Novelty check for the convention-in-the-state finding (2 Dec 2026)

Run before any claim of novelty for rounds 25 to 29. A search agent looked through arXiv, Zenodo, GitHub, LessWrong and the Alignment Forum. I then had the three closest arXiv pages fetched again to confirm they exist and say what is reported here. Items marked "abstract only" were not read in full.

## Closest prior work

- **Afendulev, Dontsov, Tutubalina, Korznikov (2026).** "What Attention Recalls and Recurrence Controls in Hybrid Language Models", Findings of EMNLP 2026, arXiv 2609.04434. Confirmed on arXiv (submitted 3 Sep 2026). They introduce "split-prefill" and "state-swap". State-swap pairs the attention cache of one context with the recurrent state of another. On Qwen3.5 4B and 9B and Falcon-H1 the answer's value follows the attention side and its language follows the recurrent side. The language comes from an explicit instruction ("Answer only in ..."). The swap is of the whole recurrent state, with one coarse sweep over the lower half of the DeltaNet layers. No single group, layer or head, no formatting, no Olmicro, no Qwen3.5 below 4B. **This is direct precedent for the general claim that the recurrent state carries the response mode. Our work must cite it and be framed as extending it.**
- **Mia and Amini (2026).** "Forget Faster, Think Shorter", arXiv 2611.40077 (29 Nov 2026, abstract only). They multiply every decay rate in Qwen3.5 2B to 9B and reasoning gets shorter. The same kind of edit as our half-life shortening, used on a different behaviour and without localisation. Cite it for the method.
- **Cheng et al. (2026).** "How Do RNNs and Transformers Divide Labor in Hybrid Language Models?", arXiv 2612.01267 (1 Dec 2026, abstract only). The group behind 2609.15545. Keys composed by local shifts and cross-chunk state transport in Qwen3.5 4B and 9B, plus a compressed state. Related to our copy circuit more than to the convention finding. It should be read in full, because it may already cover part of our first result on the released Qwen models.

## Related only

- Young (2026), "WriteSAE", arXiv 2605.12770. Sparse autoencoders on state writes in Gated DeltaNet, Mamba-2 and RWKV-7 (abstract only).
- Paulo, Marshall, Belrose (2024), arXiv 2404.05971. State steering in Mamba and RWKV (not opened).
- Pióro et al. (2024), "State Soup", arXiv 2406.08423. Mamba states as storable, mixable task vectors (abstract only).
- RWKV state tuning. A trained initial state acts like a prompt.
- Ai2's token-level comparison of hybrid and transformer predictions (arXiv 2606.20936). No state intervention.
- Transformer analogues. Gurnee et al. (2025) on line-width tracking, Liu et al. (2023) in-context vectors, Stolfo et al. (2024) format steering vectors, Todd et al. (2023) function vectors.

## Verdict

The specific result was not found anywhere. What looks new is the content (a formatting convention picked up from plain text with no instruction, including a made-up one), the models (Olmicro and the small Qwen3.5), a state-only transplant with a measured share, the cross-document version, and the localisation to the last DeltaNet group and one or two heads. The general claim that the recurrent state holds the response mode is Afendulev et al.'s and is not ours.

## Added later on 2 Dec. Cheng et al.'s new paper and our first result (the copy circuit)

A fetch agent read the abstract and sections 1 to 4 of arXiv 2612.01267 word for word. Section 5 onward and the appendices were not read, so this is not a full reading.

- They analyse Qwen3.5 4B and 9B, plus their own 79M and 318M models. Nothing below 4B and no Olmicro.
- They report that the route of the lag-1 shift depends on the layer's shape. Equal-width models route it through queries. In the wide-value Qwen3.5 4B it moves to the value branch.
- This agrees with our round 12 to 18 result (value convolution, tap t−1) and explains why our numbers were the reverse of their earlier paper. It also means **the value-path route in released Qwen3.5 is now published by them, one day before this note**. Our drafts still say we found the reverse of Cheng et al. and could not tell which difference mattered. That wording is out of date and was changed.
- What our first result still adds, as far as sections 1 to 4 show. The smaller Qwen3.5 models and the five Olmicro models, one carrier layer per induction stage, the prediction test in 2.7B, and the finding that copying survives a wipe of the carrier's recurrent state. They describe a chain over consecutive DeltaNet layers and a probe where the state matters, which is a different task from ours.
- Their section 4 says the dominant directions of the recurrent state (rank up to 16) align across medical, Python and historical documents, and separates a static part from passage-specific "entity tails". That is related to round 29 here (a fixed low-rank component for a convention), and should be cited there.
- **Their account of the difference, and where our models sit (second read, 2 Dec).** Sections 1 to 6 and Appendix A were read word for word this time. Appendices B to E, where the tables are, came through as a summary only. Section 2.2 says "head-width ratio dictates which branch carries the shift". Appendix A gives Qwen3.5 4B as 16 key heads and 32 value heads of 128 each, a 2:1 wide-value layer. Their own 79M and 318M models are 1:1. By the summary of Appendix C, the clean query-against-value lesion was run on their own models only, and for 4B the value route is argued from a lag-1 ablation that does not separate the branches. The 9B model has no shift experiment and no model below 4B is mentioned.
- **What this means for our first result.** From the configs on disk, the Olmicro layers are 2:1 (value heads of 256 against key heads of 128, same head count), and **Qwen3.5 0.8B and 2B are 1:1** (16 heads of 128 for both keys and values). We lesioned the query, key and value histories separately in all seven and found the value route in every one, including the two 1:1 models (rounds 15 and 16). So on released models our result supports their value-route claim for wide-value layers by a direct lesion they did not run, and it is a counterexample to "width ratio dictates the branch" for the two small Qwen models. It rests on a partial reading of their paper, so Appendix C must be read in full first (the PDF, by the owner or by me with a PDF tool).
- **Checked directly (2 Dec).** I downloaded the PDF of arXiv 2612.01267 and read section 2.2, Appendix A and Appendix C.1 myself. The quotes above are right. Appendix C.1 says that in their 79M and 318M hybrids ("1:1 head width") removing query history hurts and removing value history does not, and that "in 2:1 wide-value Qwen3.5-4B, this specialization flips conjugately onto the wide value pathway". Its Table 5 for Qwen3.5 4B has a row "Ablate lag-1 tap" (all branches together) and a row "Ablate V lag-0 tap". It has no row that removes the query or the value lag-1 history alone in a released model. I also fetched the public configs from Hugging Face. Qwen3.5 4B and 9B have 16 key heads and 32 value heads of 128. Qwen3.5 0.8B and 2B have 16 and 16 of 128.
- **So the open contrast from rounds 15 and 16 now has a sharper form.** By their rule, the 1:1 small Qwen models should route the shift through queries. In our lesions they route it through values (value history removed keeps about 0 of the recall margin, query history removed keeps 0.73 to 0.78). Query history is not free in those two models, which may be a trace of their rule, but the value route dominates. Possible reasons are that the rule is about training conditions and not only width, or that head count and total width play different parts.


## Afendulev et al. read again (2 Dec, late evening)

A fetch agent read the HTML version of arXiv 2609.04434 ("What Attention Recalls and Recurrence Controls in Hybrid Language Models", Afendulev, Dontsov, Tutubalina and Korznikov, accepted to Findings of EMNLP 2026). The text from the abstract to the start of Appendix B came back word for word. Appendices B to H came back only as a summary, so points from them are marked.

- **Models.** Main experiments on Qwen3.5-4B and Falcon-H1-3B-Instruct (Mamba). Larger models appear in the appendices (summary only). No model under 3B and no Olmicro.
- **What is swapped.** The whole recurrent channel, with the short-convolution state, against the attention cache of another context ("pairs the KV cache from one context with the recurrent state from another in a single forward pass"). No single layers, heads or low-rank parts in the main text. A layer-wise sweep is in their Appendix D (summary only), with no share per layer.
- **What follows the recurrent state.** Answer language and persona, both set by an explicit instruction or description. Nothing on punctuation, spacing or quote marks.
- **Across contexts.** Their swap is between two different contexts by design. So a transplant between documents is not new as such. What differs here is that the donor text shares only the convention, and that the attention side sees the same words in the other convention.
- **Free generation.** Yes, they generate answers and score them with a language classifier and a judge model.
- **Short against long range.** They call the "cheap short-term buffer" picture misleading ("it concerns not the age of information each channel retains, but the type of access each channel provides"). No decay rates or half-lives.
- **Still owed.** Their Appendix D read word for word, to see how close the layer-wise sweep comes to our per-group result.

## Afendulev et al., Appendix D read (3 Dec)

The appendix was read from the arXiv HTML (v1). This closes the point left open above.

- **What the layer-wise sweep is.** It was run on Qwen3.5 4B only. It has two modes. One keeps the attention cache only for the lower half of the attention layers with the recurrent state in full. The other keeps the attention cache in full and the recurrent state only for the lower half of the DeltaNet layers. These are keep-or-drop tests of halves, not swaps of single layers or groups.
- **What it finds.** Retrieval survives only with the full attention cache (0.02 and 0.01 against 1.00). Following the instructed language is 0.95 with the full recurrent state and 0.71 with only its lower half. Persona is 0.68 against 0.65. The paper draws no conclusion about where in depth the effect sits.
- **What is not there.** No donor state from a different text that shares only a convention, no punctuation or quote-mark test, no per-head analysis and no low-rank analysis. Their limitations section leaves the mapping of what the state holds to future work.
- **So.** The statements in `RESULT.md` about what is added here stand (a convention picked up from the text with no instruction, a measured share, the place by group and by head, a donor that shares only the convention, the fixed low-rank component, and models below 3B). Their lower-half result for language (0.71) is a hint that the upper half matters but not all of it, which fits a late-group location without showing it.
