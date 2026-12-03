# Models used

All weights are public. Each was downloaded on 1 Dec 2026 and is pinned here by commit. The SHA-256 is of the weight file.

| Name in the scripts | Hugging Face repository | Commit | Weight file SHA-256 | Loaded as |
|---|---|---|---|---|
| `275m` | `allenai/olmicro-275m-base` | `04437a6ce781aa9fbd3063f74d372cf7e1999c06` | `bb77306893c698ce69e17d66c6eb855da8766147bf6ecff74f2b5afdbe31ff9d` | float32 |
| `450m` | `allenai/olmicro-450m-base` | `24b0186980af347b9bad0ffc5b43363fef50892b` | `31dffca23a3a9c1d260f966943feef888b131919e9364d0cf3cf9a0e8fe78674` | float32 |
| `810m` | `allenai/olmicro-810m-base` | `20b0f7e2f60945e1c301a59587f093e934395854` | `1db8f46856b6d6caaea68e2b4b278c8118100cc98977ad6f70a0471a1ecd3b83` | bfloat16 |
| `1.4b` | `allenai/olmicro-1.4b-base` | `fa0993b51e6b1d0152332f4988edb7ddf9c66aeb` | `4be36b5459eb8a0348f6ebf0536ec85854bee29f8fbd1cd74f021bd178305310` | bfloat16 |
| `2.7b` | `allenai/olmicro-2.7b-base` | `7a7826f1f95306b8e8f11da69a4ae6905dceab89` | `fea6c5fff8fa33771978cdc47eab87f0e2b8f28c284734dde29f5dbdb65ad64a` | bfloat16 |
| `qwen-0.8B` | `Qwen/Qwen3.5-0.8B-Base` | `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` | `c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c` | float32 |
| `qwen-2B` | `Qwen/Qwen3.5-2B-Base` | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` | `928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d` | bfloat16 |

The scripts expect the Olmicro files in `bulk/models/olmicro-<size>-base/main/` and the Qwen files in `bulk/models/Qwen3.5-<size>-Base/`. `reproduce.sh` fetches the three smallest Olmicro models and, on request, Qwen3.5 0.8B. `src/fetch_main.sh` and `src/fetch_round14.sh` fetch the rest from the current main branch, so check the commit against this table. Round 5 also used the public training checkpoints of the 275M model (`src/fetch_ckpts.sh`).

The four models loaded as bfloat16 give slightly different numbers from run to run and from batch to batch (the largest difference in a log-probability was 0.25 to 0.45). The float32 models repeat to about 0.0001.

# Text used

- **Random strings and Wikipedia.** Rounds 1 to 21 use random token strings made by the scripts and the test and validation files of wikitext-103 (raw). `reproduce.sh` downloads the test file.
- **Round 22 passages.** `src/r22_prep_texts.py` builds them from the wikitext-103 validation file, the CPython 3.13.0 source archive and four Project Gutenberg novels (ids 1342, 98, 76, 345). The SHA-256 of each raw file is saved in the passage file the script writes.
- **Fiction passages for rounds 25 to 32.** These are in `texts/`, cut from public-domain novels at Project Gutenberg. `r25_texts.json` uses ids 1260, 2701, 84 and 174. `r28_texts.json` uses 1661, 219, 120, 35, 768 and 215. `r31_texts.json` uses 145, 110, 45, 2641, 1695 and 514. Each file holds the passages, where each was cut and the SHA-256 of the raw download. The scripts read them from `bulk/data/`, and `reproduce.sh` copies them there.
