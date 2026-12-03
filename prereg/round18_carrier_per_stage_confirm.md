# Round 18. One carrier per induction stage, confirmation (written before running)

**From round 17 (exploration).** Each attention layer that holds induction heads gets its previous-token signal from the v conv of the DeltaNet layer just before it. Qwen 0.8B and 2B have L10 → attention 11 and L14 → attention 15 (and later). 450M has L3 → attention 4 and L8 → attention 9. 2.7B has L13 → attention 14 and L18 → attention 19 (and 24). Removing one carrier removes the induction heads of its own stage only.

**Test.** Fresh strings (seed 70256 for the copying measure, seed 7999 for the induction scores, both unused so far). The carriers are fixed as above. One new carrier is added from the round 17 pattern without having been tested alone, 2.7B L8 for attention 9.

**Claims.**
- **C1.** With both carriers' v history removed, copying keeps under 20% in all four models.
- **C2.** Removing the earlier carrier alone drops the max induction score of its attention layer under 0.2, and leaves the later carrier's attention layer above 0.6.
- **C3.** Removing the later carrier alone drops its attention layer under 0.25, and leaves the earlier one above 0.6 (above 0.4 for 2.7B attention 14, whose intact score was 0.49).
- **C4 (new).** In 2.7B, removing L8's v history drops attention 9's max induction score under 0.2. Removing L7 or L10 instead (controls) leaves it above 0.5.
