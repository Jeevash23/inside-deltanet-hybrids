# Round 11 prediction (written before running). Can the carrier be found from weights alone?

For every DeltaNet head in every size (275M, 450M, 810M, 1.4B), shift score = norm of the v conv's t-1 tap weights over that head's value channels divided by the norm of its current-tap weights. No forward passes.
Then, in each size's carrier layer, remove the v conv past taps for one head's channels at a time and measure the share of copying kept (L = 256, exploration strings, seed 256).

Predictions.
P1. In each size, the head with the highest shift score in the whole model lies in the carrier layer.
P2. In each size, within the carrier layer, the head with the highest shift score is the head whose single-head lesion costs the most copying.
Kill. If neither holds in any size, the carrier is not visible in the weights and needs forward passes to find.
