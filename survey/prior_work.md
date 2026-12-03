# Prior work survey for the Olmicro GDN study

Written 1 Dec 2026 by a survey agent. Each question was treated as answered until checked. Searched arXiv, the web, GitHub, the Hugging Face API, OpenReview, LessWrong and the Alignment Forum. Zenodo gave nothing relevant.

**Checking level.** [text] means read or searched in full text, [abstract] means abstract or README only, [snippet] means seen only in a search result. Many key papers are from Sep to Nov 2026 and not yet peer reviewed.

## 0. Olmicro itself and other GDN hybrids

**The Olmicro paper.** Samaga, Malik, Morgan, Morrison, Murray, Noukhovitch, Petty, Smith and Merrill (2026), "Olmicro: Scaling Down to Accelerate the Science of Language Models", https://allenai.org/papers/olmicro [text]. It has no interpretability analysis. Appendix C looks at gate saturation at initialisation only. It writes the GDN update as `S_t = α_t S_{t−1}(I − 2β_t k_t k_tᵀ) + 2β_t v_t k_tᵀ` with `β_t = σ(W_β x_t)`. The eigenvalue along `k_t` is therefore negative whenever β_t > 0.5, which means write strength 2β > 1. The paper justifies NoPE by citing Kimi Linear §6.1 and does not test it.

**Community work on Olmicro.** None found. Hugging Face has only the five official models, with no discussions, spaces or derived models. The `allenai/olmicro` repo has one issue (a data 404). The only outside GitHub mention plans to trace Pokémon knowledge across checkpoints (`Rami-Ismael/Battle-Factory-of-Porygon-Pi`, 30 Nov). X, LessWrong and the Alignment Forum gave nothing.

**A training detail that matters for Q5.** `src/olmicro/data.py` builds the pretraining set without setting `generate_doc_lengths`, and olmo-core leaves that off by default. If that holds, documents are packed with no intra-document masking. GDN state would then flow across EOS, so any reset at document boundaries has to be learned. Check this before building on it.

**Other GDN hybrids.** OLMo-Hybrid 7B has one mechanistic study (Q7), Qwen3.5 several (Q1, Q4, Q7) and Kimi Linear's KDA one (Q3). None turned up for Qwen3-Next itself.

## Q1. Which layer type does induction in a hybrid?

**Known.**
- Lieber et al. 2024, "Jamba", arXiv 2403.19887 [text]. 12 induction-like heads across all three attention layers of a 1.3B hybrid, shown by one visual example.
- Bick, Xing and Gu 2025, "Understanding the Skill Gap in Recurrent Language Models: The Role of the Gather-and-Aggregate Mechanism", ICML, arXiv 2504.18574 [text]. Retrieval runs through a few Gather and Aggregate heads. Pretrained hybrids hand the Aggregate role to attention, and SSM heads do the same job with smoother patterns.
- Cheng et al. 2026, "The Token Before the Value Is the Key", arXiv 2609.15545 [text]. In their own 79M and 318M DeltaNet/GDN and SWA hybrids plus Qwen3.5-4B, the carrying (previous-token) step sits in efficient layers before a global-attention receiver, and matching and copying sit inside it. In recurrent hybrids the short-convolution history on the query path matters most.
- Zeng, Feng and Chen 2026, "Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models", arXiv 2611.01909 [text]. In six Qwen3.5 (GDN) and two Granite 4.0 (Mamba-2) models, a block of linear-attention layers builds the query that a softmax "reader" head uses. Transplanting that block's state redirects retrieval in 0.97 to 0.99 of cases. They did not test for induction heads inside GDN layers.
- Wang et al. 2024, "Towards Universality: Studying Mechanistic Similarity Across Language Model Architectures", arXiv 2410.06672 [abstract]. Pure Mamba has induction circuits shaped like a transformer's, with an "off-by-one" write into the state.
- BertaCarner, "Division of Labour: Localising, Tracing, and Bounding the Induction Circuit in Hybrid Mamba–Transformer Models", GitHub, Nov 2026 [README]. In 4-layer toys, the Mamba convolution does the previous-token step and an attention head does lookup and copy.

**Open.** Nobody has looked at a NoPE GDN hybrid, or at one where only 2 of 10 layers are attention. It is untested whether GDN layers 0 to 3 of the 275M model hold a complete induction route of their own, ahead of attention layer 4.

**Status.** Partly known. The general split is known, but the Olmicro case is open.

## Q2. Can one GDN layer with a short convolution do induction alone?

**Known in theory and toys.**
- H3 (Fu et al. 2023, arXiv 2212.14052 [text]) was built to do this in one layer with a shift SSM, a diagonal SSM and a multiplicative readout. Zoology (arXiv 2312.04927) and Based (arXiv 2402.18668) show linear attention needs short convolutions for the local shift.
- Arora, Rathi, Selvam, Csordás, Jurafsky and Potts 2025, "Mechanistic evaluation of Transformers and state space models", arXiv 2505.15105 [text]. In Mamba trained on associative recall, "the short convolution component implements an induction-like associative mechanism", the SSM only retrieves, and one layer is enough. Remove the convolution and Mamba falls back to two-layer attention-style induction on a harder task.
- Okpekpe and Orvieto 2025, "Revisiting associative recall in modern recurrent models", arXiv 2508.19029 [text]. A 1D convolution before Q, K and V lets a one-layer transformer solve MQAR, and a convolution on K or V alone is enough.
- Boesch and Wee 2026, arXiv 2609.16183 [abstract]. Under matched training, the convolution adds about 0.5 recall. Once both models have it, the delta-rule versus diagonal gap shrinks to 0.03.
- Lindqvist and Orvieto 2026, "Eliciting the Recall Capacity of Linear Attention", arXiv 2611.32969 [text]. In synthetic recall, one linear-attention layer (GLA, DeltaNet, GDN or KDA) can retrieve thousands of pairs, with capacity scaling with state size. Ordinary LM training does not reliably teach copying.

**Known in pretrained models.**
- Ensign and Garriga-Alonso 2024, "Investigating the Indirect Object Identification circuit in Mamba", arXiv 2407.14008 [abstract]. In Mamba-370m, the layer-39 convolution shifts names one position forward, and the names are stored linearly in that layer's SSM state.
- Cheng et al. 2026, see Q1. This covers their own pretrained hybrids only.

**Open.** No one has shown a complete one-layer induction head in a released pretrained GDN model. That would be a head where the key convolution puts token t−1 into the key, the delta rule writes the pair (previous → current), and the query at a repeat reads out the next token. It is also unknown when such a head forms during training.

**Status.** Partly known. The mechanism is known in toys and Mamba, but open for pretrained GDN.

## Q3. How do NoPE attention layers get position in a hybrid?

**Known.**
- Haviv et al. 2022, arXiv 2203.16634, and Kazemnejad et al. 2023, arXiv 2305.19466. Causal NoPE transformers learn absolute position from the causal mask.
- Jamba §6.5 [text]. RoPE versus no positional encoding made little difference at 1.3B. The idea that Mamba supplies position is stated as a presumption and not tested.
- Puvvada et al. 2025, "SWAN-GPT", arXiv 2504.08719, EMNLP [snippet]. Probes predict absolute position in NoPE models but not in the SWA/NoPE hybrid.
- Design papers without mechanism analysis. "Rope to Nope and Back Again" (Yang et al. 2025, arXiv 2501.18795) and Meta's Llama 4 iRoPE (April 2025).
- Kimi Team 2025, "Kimi Linear", arXiv 2510.26692, §6.1 [text]. The MLA layers use NoPE and KDA carries all positional bias. NoPE beat RoPE on long context.
- Merrill et al. 2026, "Olmo Hybrid: From Theory to Practice and Back", arXiv 2604.03444 [text]. They hypothesise that GDN gives implicit position and drop RoPE at extension (DroPE).
- Dawes, Alonso, Figliolia and Millidge 2026 (Zyphra), "How Local Mixing Encodes Relative Position in Global NoPE Attention", arXiv 2609.38109 [text]. In their own 120M and 350M models, local layers (SWA, and KDA in an appendix) build a recency bias into the residual stream that global NoPE queries and keys read out. No GDN, and the short convolution is not separated from decay.
- Liu, He and Qiu 2026, arXiv 2610.10114 [abstract]. GLA/GDN hybrids and SWA hybrids carry different positional biases.

**Open.** The mechanism is worked out only for SWA and KDA hybrids trained by Zyphra. It is untested in a GDN hybrid and in any released model. Nobody has separated what the kernel-4 convolution (exact offsets 0 to 3), the decay gate (recency) and the causal mask (counting) each contribute. It is also open whether attention layer 4 of the 275M model encodes absolute position or only relative recency.

**Status.** Partly known.

## Q4. Reading the recurrent state as an associative memory

**Known.**
- Theory. Schlag, Irie and Schmidhuber 2021, "Linear Transformers Are Secretly Fast Weight Programmers", arXiv 2102.11174, and Wang, Shi and Fox 2025, test-time regression, arXiv 2501.12352.
- Lee, Park, Kim and Ko 2026, "How Linear Attention Remembers", arXiv 2609.33093 [text]. Causal analysis of pretrained GLA and GDN (340M, 1.3B), a GDN hybrid and Qwen3.5-4B/9B. Stored facts show "cross-fact causal coupling rather than independent KV-like storage". In hybrids, recall memory moves mostly to the attention KV cache. They do not decode key → value pairs directly.
- Afendulev, Dontsov, Tutubalina and Korznikov 2026, "What Attention Recalls and Recurrence Controls in Hybrid Language Models", Findings of EMNLP [text, first pages]. In Qwen3.5-4B and Falcon-H1-3B, the recurrent state alone gives zero exact retrieval but carries language and persona.
- Zeng et al. 2026, see Q1. Transplanting a GDN state redirects retrieval.
- Young 2026, "WriteSAE: Sparse Autoencoders for Recurrent State", arXiv 2605.12770 [abstract]. SAEs on GDN, Mamba-2 and RWKV-7 states use rank-1 atoms, and their effect on logits is predictable (R² 0.98).
- Lenses on recurrent states exist for Mamba and RWKV (Paulo, Marshall and Belrose 2024, arXiv 2404.05971) and for Mamba-2 (arXiv 2609.32102 [snippet]).

**Open.** No one has read a pretrained GDN state as an explicit table. One test would query S with the convolved key of token A and check whether the readout matches the value of the token that followed A. Nor has anyone tracked such a table over training. The coupling result from Lee et al. warns that a clean table may not exist.

**Status.** Partly known.

## Q5. Gate behaviour at boundaries, and use of negative eigenvalues

**Known.**
- Gu and Dao 2023, "Mamba", arXiv 2312.00752. A large Δ can reset the state at boundaries, and the authors suggested someone check whether trained models do this.
- Jiang and Zhang 2026, arXiv 2606.00930 [abstract]. They describe a "state sink" in Mamba-1 and Mamba-2, where Δ fires on BOS and newline tokens. They also find that causal localisation of it at head level is not unique.
- Li, Lou and Li 2026, "GateSight", arXiv 2610.14754 [text, partial]. In the GDN layers of Qwen3.8-27B, gates behave mostly as a fixed property of each head. Head identity explains 71.7% of the variance in log effective write against 10.2% for the token. The median head half-life is about 24 tokens. There is no analysis by token type, and they take β to lie in (0, 1).
- Grazzi et al. 2025, "Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues", ICLR, arXiv 2411.12537 [text]. They train 1.3B LMs with the extended range but never measure how often negative eigenvalues are used. Olmo Hybrid [text] found GDN scales about the same without them, a hint that text uses them little, but β was not measured. Preconditioned DeltaNet (arXiv 2604.21100) plots learned gates of [0, 2] models in an appendix I could not check.

**Open.** For GDN, three things are unmeasured. The first is per-token maps of α and 2β at EOS, newlines and punctuation. The second is how often 2β > 1 in trained LM text, and on which tokens. The third is how both change over training. If Olmicro packs documents without masking (§0), the EOS reset is a learned behaviour worth testing.

**Status.** Looks open for GDN, partly known for Mamba.

## Q6. When induction and copying emerge over training

**Known.**
- Olsson et al. 2022, arXiv 2209.11895, then Aoyama and Wilcox 2025, arXiv 2511.16893, and Xu 2026, arXiv 2606.02378. All transformer-only.
- Okpekpe and Orvieto 2025 [text]. One-layer recurrent models learn recall smoothly, with no induction-like bump.
- Cheng et al. 2026 [text]. They tracked carrying and matching margins across checkpoints of their own 79M and 318M hybrid pretraining runs (3 seeds) and a controlled 3,600-step run.
- Dawes et al. 2026 [text]. The recency signal that NoPE layers read is present at initialisation and grows.
- Qiao et al. 2026, "Rethinking the Role of Efficient Attention in Hybrid Architectures", arXiv 2606.15378 [abstract]. Larger SWA windows delay the formation of retrieval heads in full-attention layers.
- BertaCarner toys [README]. A Mamba-first hybrid reached 50% recall at about step 750, against 4,500 to 7,900 steps for the other layouts.

**Open.** No checkpoint study exists on a released hybrid suite. By its own paper, Olmicro is the only fully open NoPE hybrid released below 3B. Four questions are untested. Does a convolution-plus-GDN one-layer route form before the attention induction head? Is either change abrupt? Does one displace the other? How does the timing shift across the five sizes?

**Status.** Looks open for released models. Small self-trained runs give partial answers.

## Q7. Recall capacity of recurrent versus attention layers inside one hybrid

**Known.**
- Waleffe et al. 2024, "An Empirical Study of Mamba-based Language Models", arXiv 2406.07887. A few attention layers close Mamba-2's recall gap. Wang et al. 2025, "A Systematic Analysis of Hybrid Linear Attention", arXiv 2507.06457, find recall grows with more full attention, with GDN good at 3:1 to 6:1.
- Afendulev et al. 2026 [text]. Exact retrieval survives through attention alone at 64 to 98% of full accuracy, and through recurrence alone it falls to zero.
- Puigdemont and Cevher 2026, "Probing Hybrid Language Models for In-Context Recall", ICML 2026 Mechanistic Interpretability Workshop, OpenReview Kifvz6d6Rt [abstract]. A sharp, layer-localised recall transition appears in a few attention heads, in their own 340M hybrids and in OLMo-Hybrid 7B.
- Also consistent [abstract]. Zhou et al. 2026, "Attention Amnesia in Hybrid LLMs", arXiv 2606.11052, Cooper et al. 2026, arXiv 2610.18104, Jet-Nemotron, arXiv 2508.15884, and HydraHead, arXiv 2606.20097, all place long-range retrieval in a few attention layers or heads.

**Open.** The coarse answer is known, since attention does long-range exact retrieval. What is missing is a measured curve per layer type inside one model. That means recall by the GDN route and by the attention route as a function of gap from 1 to over 10,000 tokens, and how the crossover gap moves over training and with model size.

**Status.** Partly known.

## Summary table

| Question | Status | Single most relevant source |
|---|---|---|
| 1. Which layer type does induction in a hybrid | Partly known | Cheng et al. 2026, "The Token Before the Value Is the Key", arXiv 2609.15545 |
| 2. One GDN layer plus convolution does induction alone | Partly known (open for pretrained GDN) | Arora et al. 2025, "Mechanistic evaluation of Transformers and state space models", arXiv 2505.15105 |
| 3. How NoPE attention gets position | Partly known (open for GDN) | Dawes et al. 2026 (Zyphra), arXiv 2609.38109 |
| 4. Decoding the state as key → value memory | Partly known | Lee et al. 2026, "How Linear Attention Remembers", arXiv 2609.33093 |
| 5. Gates at boundaries, negative-eigenvalue use | Looks open for GDN | Li et al. 2026, "GateSight", arXiv 2610.14754 (Mamba analogue arXiv 2606.00930) |
| 6. Emergence over checkpoints in hybrids | Looks open for released models | Cheng et al. 2026, arXiv 2609.15545 (own runs only) |
| 7. Recall by layer type within one hybrid | Partly known | Afendulev et al. 2026, "What Attention Recalls and Recurrence Controls in Hybrid Language Models", Findings of EMNLP |

**Most open ground.** Questions 5 and 6, and the pretrained-GDN half of question 2. No released model has had its one-layer convolution-plus-GDN induction route traced over checkpoints against its attention route. Read Cheng et al. 2026 and Zeng et al. 2026 in full before claiming novelty.
