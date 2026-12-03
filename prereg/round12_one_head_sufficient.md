# Round 12 prediction (written before running). Is the one key head sufficient?

In each size's carrier layer, remove the v conv past taps of every head except the key head from round 11 (275M H5, 450M H5, 810M H2, 1.4B H6). L = 256, exploration strings (seed 256). Compare with removing all heads' taps (round 7) and the intact model.
P1. Keeping only the key head's taps keeps at least 80% of copying in every size.
Kill. Under 50% in any size means the key head needs the other heads' taps, and the carrier is a joint product of the layer.
