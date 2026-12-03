# Round 9 prediction (written before running). Negative eigenvalues on code, 275M main.

Data. 24 Python source files from the local transformers package (models/*/modeling_*.py, shuffled with seed 11, distinct from round 6b's seed-7 sample where possible), 1,024 tokens each from character 2,000 on. Also 24 synthetic bracket strings. Each is a random nesting of ( [ { up to depth 8, 512 tokens, closing brackets only predictable by tracking the stack.
Intervention. Cap beta at 1 in every DeltaNet layer (b_proj output clamped at 0), as in round 6.

Predictions.
P1. On code, the cap raises mean loss by more than 0.02 nats (it cost nothing on Wikipedia).
P2. On code, the rise is at least twice as large on closing-bracket tokens ) ] } as on other tokens.
P3. On synthetic bracket strings, the cap raises loss on closing brackets by more than 0.05 nats.
Kill. All three die if the cap costs under 0.01 nats everywhere. Then the negative-eigenvalue range is unused in this model on these inputs too.
