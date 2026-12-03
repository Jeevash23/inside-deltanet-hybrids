# Round 2 prediction (written before running)

Same task as round 1 (repeated random strings, exploration seeds, L = 64 and 1024). Interventions on layer 3 only.

A. conv-now-only. Zero the three past taps of layer 3's short convolutions (q, k and v), keeping the current-token tap. Also each of q, k, v alone.
B. no-memory. Set layer 3's A_log to +20 so the forget gate wipes the recurrent state at every step. The output then depends only on the 4-token conv window.

Predictions.
P1. B (no-memory) keeps most copying (at least 70% of the intact loss drop at L = 1024).
P2. A (conv-now-only on q, k and v together) removes most copying (keeps under 40% at L = 1024), similar to ablating layer 3.
P3. Layer 4 has at least one head with a clear induction pattern (mean attention from copy-2 position i to position i-L+1 above 0.3).

Kill results. P1 dies if no-memory hurts copying as much as ablating layer 3. P2 dies if conv-now-only keeps over 70%. Either outcome means the recurrent memory, not the conv, carries the signal.

(The clock time that stood in the heading was removed for publication.)
