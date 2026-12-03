# Round 6b prediction (written before running)

Wikitext exploration articles joined by end-of-text. For each boundary, take the next document's first 64 tokens.
A. Block the reset. At end-of-text positions replace each DeltaNet layer's gate input (a_proj output) with the value at the token before, so alpha behaves like an ordinary token.
B. Leakage. Loss on the next document's first 64 tokens with the previous document present, against the same tokens with only an end-of-text token before them.

Predictions.
P1. Blocking the reset raises the loss on the next document's first 64 tokens by more than 0.05 nats, and by less than 0.02 on tokens 256 onwards.
P2. With the reset intact, the previous document changes the next document's opening loss by less than 0.05 nats in either direction.
Kill. P1 dies if blocking the reset costs under 0.01 nats.

(The clock time that stood in the heading was removed for publication.)
