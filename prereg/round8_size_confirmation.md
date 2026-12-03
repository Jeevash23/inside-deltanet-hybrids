# Round 8. Confirmation across sizes on fresh strings (written before running). Used once.

Models 450M, 810M, 1.4B (main). Fresh random strings, seeds 70000+L, 16 strings per length, L = 256 and 1024. The carrier layer of each size is fixed in advance from round 7 (450M layer 8, 810M layer 8, 1.4B layer 13) and the target attention layer is the next one (9, 9, 14).

Claims, each size and each length.
S1. Carrier v conv current tap only keeps under 40% of the intact drop.
S2. Carrier v conv current plus t-1 keeps at least 95%.
S3. Carrier state wiped every step keeps at least 90%.
S4. Patching the target attention layer's keys only keeps under 45%, queries only over 85%.
S5. Every other DeltaNet layer's v conv past taps removed keeps at least 85%, and every q and k conv in every layer keeps at least 90%.
