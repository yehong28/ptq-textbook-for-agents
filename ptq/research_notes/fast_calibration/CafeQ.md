# CafeQ: Calibration-free Quantization via Learned Transformations and Adaptive Rounding

[arXiv:2511.19705v1](https://arxiv.org/pdf/2511.19705v1#page=9) · §6 and Table 3, pp. 8–9

**Block size sharply changes the margin over a random transform without calibration data.**

On Gemma 2 9B, at three bits and subchannel size 256 the random transform scores 52.0 and CafeQ 60.6, versus 63.9 unquantized. At size 128 the scores become 59.0 and 61.7. At four bits G128 the margin shrinks to 62.3 versus 62.4. Embeddings and activations stay unquantized.

**Limit.** The smaller gains could be sensitive to run variation. The reported overhead below 3% is in FLOPs. The starred Gemma 2 2B W4 rows also differ in whether the V/O transform was reversed.

**Comparison to run.** Hold the subchannel and transform sizes fixed. Compare uniform, repeated random transforms, learned transforms and learned rounding separately, logging reversal of the paired V/O transform and wall-clock cost.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
