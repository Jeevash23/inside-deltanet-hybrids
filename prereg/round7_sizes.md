# Round 7 prediction (written before running). Does the circuit hold in the other sizes?

Models. Olmicro 450M (15 layers, attention at 4, 9, 14), 810M (15 layers, attention at 4, 9, 14), 1.4B (20 layers) final checkpoints. Each is an independently trained model of the same recipe. Task as round 1 to 4, L = 256, 16 strings, seed 256 (the exploration strings, but new models).

Predictions, for each size.
G1. The model copies (intact drop above 10 nats).
G2. Exactly one DeltaNet layer is a carrier, meaning removing its v conv past taps keeps under 50% of the drop. It lies before the first attention layer.
G3. In the carrier, keeping the current and t-1 taps keeps at least 95%. Removing q conv or k conv past taps in any DeltaNet layer keeps at least 80%.
G4. Wiping the carrier's recurrent state at every step keeps at least 90%.
G5. The first attention layer has a head with induction score above 0.8. Patching the carrier-damaged input into that layer's keys only keeps under 50%, queries only keeps over 80%.

Kill. Any size where the carrier is a q or k conv, where the carrier needs its state, or where no single carrier exists. That would make the 275M circuit one solution among several, which is still worth knowing.

(The clock time that stood in the heading was removed for publication.)
