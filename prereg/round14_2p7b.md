# Round 14. The 2.7B model (written before running)

Model. Olmicro 2.7B main (30 layers, attention at 4, 9, 14, 19, 24 and 29). It is the one size not yet tested. bf16, with the embedding table on the CPU if the 6 GB card needs it.

**Step A, exploration.** Run round 7's script unchanged (16 strings, L = 256, seed 256). Round 7's predictions G1 to G5 apply as written. The carrier is the DeltaNet layer whose v conv past taps matter most.

**Step B, confirmation.** The carrier and its target attention layer are fixed from step A before step B runs. Run round 8's script on fresh strings (seeds 70000+L) at L = 256. L = 1024 runs only if it fits in memory, and its absence is not a failure. Round 8's claims S1 to S5 apply as written.

**Step C, one head.** Round 12's script picks the key head on the exploration strings (the v head whose taps alone keep the most). Round 13's script then tests it once on seeds 90000+L. The claim is that its taps alone keep at least 90%.

Kill. As round 7. If the carrier is a q or k conv, needs its state, or there is no single carrier, the pattern stops at 1.4B and that is reported.
