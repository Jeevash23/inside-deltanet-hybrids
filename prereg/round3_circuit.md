# Round 3 prediction (written before running)

Task as before, L = 256, 16 strings, exploration seeds.

A. Specificity. Remove the past taps of the v convolution in each DeltaNet layer separately (0, 1, 2, 3, 5, 6, 7, 8).
B. Which tap. In layer 3's v conv keep the current tap plus only t-1, only t-2, or only t-3.
C. Which heads. Mean-ablate each of layer 3's 8 DeltaNet heads (at the o_proj input).
D. Path patching. Take layer 4's normed input from a run where layer 3's v conv keeps only the current tap. Patch it into layer 4's key projection only, query only, value only, or gate only, with everything else clean.
E. Pattern. Induction score of layer 4 head 3 with layer 3's v conv past taps removed.

Predictions.
P1. Layer 3 is the only DeltaNet layer whose v conv past taps matter much (every other layer keeps at least 80% of the drop).
P2. Keeping t-1 alone restores most copying (at least 70%). t-2 alone or t-3 alone restore much less.
P3. One or two layer-3 heads carry most of the effect.
P4. Patching the key input alone reproduces most of the damage (drop under 40% of intact). Query-only patching does little (drop over 80%).
P5. L4H3 induction score falls below 0.2.

Kill. P4 dies if the damage enters through queries or values rather than keys, which would mean the previous-token signal is not used for matching.

(The clock time that stood in the heading was removed for publication.)
