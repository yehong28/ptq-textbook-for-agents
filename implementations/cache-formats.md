# What does the next query actually read?

A cache format answers three questions. Which tokens have moved out of the floating window? Which data are stored for each of them? Which representation is actually read in the attention product? The answer to one question does not establish the others.

| Source trace | First quantity to recover | Where two implementations can separate |
|---|---|---|
| [SKVQ](traces/SKVQ.md) | The number of value slots in each byte | A fractional target rate can disagree with the physical stride. |
| [ZipCache](traces/ZipCache.md) | The eligible queries for every candidate key | The denominator can reverse a ranking even with identical sampled attention probabilities. |
| [PolarQuant](traces/PolarQuant.md) | Which coordinates share one radius and angle | Pairing adjacent features changes the lookup product when the encoder pairs split halves. |
| [CommVQ](traces/CommVQ.md) | Which axis receives the learned value scale | Scaling before mixing and scaling after mixing give different outputs on the same code. |

## Hold the attention rows fixed

For 20 positions, let the two sampled queries be 9 and 19, counting from zero. Give key 0 probabilities 0.1 and 0.2. Give key 18 probability 0.04 at query 19. Causality masks it at query 9. The remaining probability in each row can go to key 1.

Dividing by the full count of possible causal queries gives key 0 a score of 0.3/20 = 0.015 and key 18 a score of 0.04/2 = 0.02. Key 18 wins. Dividing by the number of eligible sampled queries gives 0.15 and 0.04. Key 0 wins. The [ZipCache trace](traces/ZipCache.md) places the first rule in the computation. A test that starts with an already chosen mask would miss this difference.

## Account for one stored group

In the optional SKVQ path, four two-bit slots fit in a byte. For a group of 128, that means 32 bytes even when only three symbols are legal. Substituting 1.5 into the host allocation formula gives 24 bytes. Before comparing reconstructed values, the host's allocation and the kernel's indexing must agree for every group. The [SKVQ trace](traces/SKVQ.md) separates this packed route from the simulated model path.

For the [PolarQuant example](traces/PolarQuant.md), a group has 128 keys with 128 coordinates each. Pairing opposite halves yields 64 polar pairs. One byte per pair gives 8,192 payload bytes plus 512 bytes for four FP16 statistics per pair position. Storing the same group's values at FP16 adds 32,768 bytes. The combined 41,472 bytes exclude any floating tail and temporary score buffers. A key-only rate cannot establish the complete cache footprint.

## Move a scale across the last multiplication

Take a row code (1, 0), scales (2, 3) and an embedding with rows (1, 2) and (3, 4). Scaling the code first gives (2, 0), whose embedding product is (2, 4). Scaling after the embedding gives (2, 6). With both scales equal the example loses its ability to distinguish the paths. The [CommVQ trace](traces/CommVQ.md) identifies the relevant operands and the rollover boundary in the packed branch.

The [independent arithmetic](checks/cache_formats.py) exercises the four distinctions without loading a model. For the timing of a write and its first read, continue with [the cache chapter](cache.md).
