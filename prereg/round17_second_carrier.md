# Round 17. Is there a second carrier? (written before running)

**Why.** In Qwen 0.8B and 2B, removing layer 14's v history keeps about half the copying, while removing every v history keeps about 3%. An induction head at attention 11, before layer 14, survives the layer 14 lesion. Olmicro 2.7B also has induction heads at attention 9 and 14 that survive its layer 18 lesion, and 450M had a backup (round 8 S5 failed). The guess is that each of these earlier heads has its own one-layer v-conv carrier, which matters only once the main carrier is gone.

**Method.** Exploration strings (L = 256, seed 256). Remove the main carrier's v history, then also each other DeltaNet layer's v history in turn. The "second carrier" is the layer whose addition hurts most. Then record induction scores with the second carrier removed alone and with both removed. Models are Qwen 0.8B and 2B and Olmicro 450M and 2.7B.

**Predictions.**
- **Q1.** In each model one second layer brings copying with both removed under 20%, and no other layer brings it under 40%.
- **Q2.** The second carrier sits just before the earlier induction layer (Qwen layer 8, 9 or 10, before attention 11). Removing it alone kills the earlier induction head (max score under 0.2) and leaves the later ones above 0.6.
- **Q3.** Removing the second carrier alone keeps at least 85% of copying.

This is exploration only. Anything found here needs fresh strings before it counts.
