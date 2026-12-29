# On the Importance of a Multi-Scale Calibration for Quantization

[Primary paper, 2602.07465v1](https://arxiv.org/html/2602.07465v1). Main text §§1–5, Algorithm 1 and Tables 1–3 in HTML. Figure captions only.

## What changed

[§3 and Eq. 2](https://arxiv.org/html/2602.07465v1#S3) average one activation Gram matrix per sequence after dividing it by that sequence’s length. Each sequence gets equal weight. §4.1 fixes C4 calibration at 524,288 tokens against 256 × 2,048, with symmetric weights and one H100 80 GB. The length set in §3.1 is illustrative.

## Check the effect size

[Table 1](maca_table1.csv) reports eight-task zero-shot accuracy over three seeds. I calculated 35 positive mean changes among 36 comparisons. Qwen3-8B-IT GPTQ at 3 bits rises from 43.96% to 49.80%, a **5.84-point** increase. §4.2 says 5.5. LLaMA3.2-3B-IT GPTQ at 3 bits falls by 0.03 points, smaller than either reported standard deviation. Table 2’s four-task LongBench F1 stays at 0.14 for that model at 4 bits. Table 3’s GPTQ 3-bit sequence is 41.73 → 42.65 → 46.45. The incremental gain from normalization is 3.80 points.

## What to replicate

The [reference GPTQ code](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L32-L58) at commit `2d65066e` counts sequences before flattening tokens. Its running estimate is proportional to the sum of unnormalized Gram matrices, so a long sequence contributes more under matching per-token statistics. Eq. 1 of MaCa applies an extra length-dependent factor to a raw Gram matrix as printed. Check the actual implementation before reproducing that baseline.

Cross fixed versus mixed lengths with two weighting schemes on the same documents and attention backend. Log packed-weight equality across rebuilds. The fixed-length control should give equivalent relative weights under both schemes. Failure there would suggest a normalization or numerical confound. See [the calibration execution study](calibration-execution.md).

**Remaining checks** — Figure pixels, exact random draws, versions of the authors’ quantization code and elapsed time.
