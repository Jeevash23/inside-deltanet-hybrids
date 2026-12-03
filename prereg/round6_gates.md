# Round 6 prediction (written before running). Gates and negative eigenvalues, 275M main.

Data. Exploration half of wikitext-103 test, articles joined with the end-of-text token (id 100257), 8 sequences of 1,024 tokens.
Measures per DeltaNet head. beta (write strength, range 0 to 2; above 1 makes the update's eigenvalue along the key negative). alpha = exp(g) (fraction of the state kept each step).
Causal test. Clamp beta to at most 1 in all DeltaNet layers (no negative eigenvalues), then in one layer at a time, and measure natural-text loss and the round-1 copy drop (L = 256).

Predictions.
P1. Some heads use beta above 1 on more than 20% of tokens.
P2. Clamping beta at 1 everywhere raises natural-text loss by more than 0.05 nats.
P3. alpha is lower at end-of-text tokens than at ordinary tokens in most heads (the model learned to clear memory at document boundaries), with the median head's alpha at end-of-text below half its median elsewhere.

Kill. P2 dies if clamping costs under 0.01 nats (the range is unused in practice). P3 dies if alpha at end-of-text is no lower than elsewhere.

(The clock time that stood in the heading was removed for publication.)
