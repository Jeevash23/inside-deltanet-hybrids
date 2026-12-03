# Round 21b. Confirmation of round 21 on unused text and on four models not yet looked at

Written on 2 Dec 2026 after round 21 and before this script ran (see the file's save time against the first result file).

**Text.** `wikitext103_validation.txt`, split into passages as before, shuffled with seed 2102, the first 16 passages that reach 1,024 tokens under each model's tokenizer. Round 10 used part of this file once, for a convolution-tap lesion on 275M. No memory test has used it. It is used once here.

**Models.** All seven. Olmicro 275M, 810M and Qwen3.5 0.8B were explored in round 21. Olmicro 450M, 1.4B, 2.7B and Qwen3.5 2B have never had this test, so for them the claims are true predictions.

**Method.** As round 21. Extra forgetting with a half-life of 4 tokens in one group of DeltaNet layers at a time (a group is the run of DeltaNet layers between two attention layers), then in each single layer of the last group. Cost is the rise in loss in nats per token over the intact model. The check is that a zero extra forgetting reproduces the intact loss exactly.

**Claims.**
- **C1.** In every model, shortening the last group costs more than shortening any other group.
- **C2.** In every model, the last group's cost on seen tokens is at least 2 times its cost on new tokens.
- **C3.** In the three explored models, the named layer costs at least 2 times any other layer of the last group. The layers are 275M layer 8, 810M layer 12 and Qwen 0.8B layer 21.
- **C4.** In every model, the first group's cost on new tokens is at least as large as its cost on seen tokens. This one was close in 275M (0.35 against 0.33), so it is the most likely to fail.

**Not claimed.** Which single layer holds the long-range part in the four new models. That is reported as exploration.

**If a model cannot run** (the 2.7B model needs nearly all of the GPU, and another session's job may take it), it is reported as not run and the claims are judged on the rest.
