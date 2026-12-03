# Round 10 prediction (written before running). Stricter natural-text test of the copying circuit, 275M main.

Data. wikitext-103 test confirmation half, a new sample of 24 sequences of 1,024 tokens (articles 30 to 53 of the confirmation order, never scored before as far as tokens 0..1023 go; round 4 used the first 16 that reached 1,024 tokens, so I start after those).
Strict induction-able token. The token is predicted at position t, the token at t is A, A appeared earlier at position s with s at least 32 tokens back, the token at s+1 equals the target, and A is rare (it appears at most twice in the 1,024-token window and its id is above 1,000). Control tokens. All other tokens.
Intervention. Layer 3's v conv past taps removed (as in round 4). Control intervention. The same in layer 2.

Predictions.
P1. Layer-3 intervention raises loss on strict induction-able tokens at least 3 times as much as on other tokens, bootstrap 95% interval over sequences above 2.
P2. The layer-2 control raises loss on strict induction-able tokens by less than a third of what the layer-3 intervention does.

## Amendment (written before the amended run)

The first run found only one confirmation-half article that reaches 1,024 tokens after skipping round 4's sixteen (n = 1 sequence, 8 strict tokens). I saw its numbers (ratio 2.36 on 8 tokens), which mean nothing at that size. Amended data. The wikitext-103 **validation** split, never used in this run before, concatenated in order with articles separated by a newline, cut into consecutive 1,024-token windows, first 48 windows. Everything else (definition, interventions, predictions P1 and P2, bootstrap over windows) is unchanged.
