# Round 4. Confirmation (written before running). Used once.

Data never looked at before. Random strings with seeds 50000+L (32 strings per length, L = 256 and 1024). Natural text from the wikitext-103 test confirmation half (articles split by seed 1201 in src/common.py, 24 sequences of 1024 tokens).

Claims and thresholds.
C1. Removing the past taps of layer 3's v conv leaves under 40% of the intact random-repeat drop at L = 256 and at L = 1024. Keeping its t-1 tap (and the current tap) leaves at least 95%.
C2. Wiping layer 3's recurrent state at every step leaves at least 90%.
C3. Patching the damaged layer-4 input into the key projection only leaves under 45%. Query only leaves over 85%.
C4. Every other DeltaNet layer with its v conv past taps removed leaves at least 85%.
C5. Natural text. Call a token "induction-able" when its preceding token appeared earlier in the sequence followed by this same token (an earlier [A][B] and now [A] predicting [B], with A at least 2 tokens back). Removing layer 3's v conv past taps raises the loss on induction-able tokens at least 3 times more than on other tokens. 95% bootstrap interval over sequences for the ratio excludes 1.
C6. The same intervention in layer 2 (control) raises the loss on induction-able tokens by less than half as much as the layer-3 intervention does.

95% bootstrap intervals (2,000 resamples over strings or sequences) are reported for every number.

(The clock time that stood in the heading was removed for publication.)
