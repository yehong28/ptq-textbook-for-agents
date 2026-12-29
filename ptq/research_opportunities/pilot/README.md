# Which GPTQ change affects the result?

In a synthetic layer, fitting a grid to updated weights changed many stored codes and had little effect on average output error. Changing how the short and long calibration sequences were weighted had a much clearer effect. It favored whichever test population gained weight. This is a numerical check of two mechanisms. The inputs are synthetic, and no LLM, CUDA kernel or published accuracy result was reproduced.

**Follow-up.** The [fixed-token partition and sample-size controls](controls.md) test what happens when length is reassigned independently of the activation vectors. They also check a variance-based explanation of the effect. The [cached-activation runner](cached_fits.md) applies three weighting rules to the same inputs and includes 81 synthetic fits.

## Findings

The comparison uses 32 paired seeds at 3 bits, 128 columns per update block and a group width of either 32 or 128. Negative changes indicate lower error.

| Grid refresh against block-start fit | Integer codes changed | Seeds with lower loss | Mean relative change in balanced loss | Paired bootstrap 95% interval |
|---|---:|---:|---:|---:|
| G32, equal token weight | 12.26% | 17/32 | −0.024% | −0.655% to +0.646% |
| G32, equal sequence weight | 14.22% | 17/32 | −0.004% | −0.653% to +0.671% |
| G128, either weighting | 0% | 0/32 | 0% | Exact agreement |

[Seed-level measurements](paired.csv) and [grid comparison](summary.csv) distinguish changed integer codes, scales and dequantized values. Under token weighting, 69.21% of G32 dequantized values change. A scale change affects many entries even if they retain their integer code. The intervals include zero and apply only to these simulated draws. They do not demonstrate equivalence.

The [weighting comparison](weighting.csv) holds the grid implementation fixed and switches from token to sequence weighting. With the reference G32 grid, short-domain loss falls **10.07%** and long-domain loss rises **10.25%**, with that direction in all 32 seeds. Giving each domain half the evaluation weight yields a modest 1.09% mean improvement. Giving the short domain its original 20% token share makes the same change **5.36% worse**. Static and refreshed fits show the same reversal.

With the reference G32 grid, the two policies tie when the short population receives about **44.6%** of evaluation weight (paired bootstrap interval 41.6–47.7%). For each domain take the mean signed difference in normalized loss (sequence minus token). If these are Δshort and Δlong, the crossing is Δlong / (Δlong − Δshort). This calculation uses a ratio of mean differences. The relative changes in the table average within-seed ratios. A change in the task mixture can reverse a conclusion even if the quantized weights are unchanged.

## What was varied

- [GPTQ, p.8](https://arxiv.org/pdf/2210.17323v2#page=8) describes determining group parameters with current weights. In the [saved implementation](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L106-L143) at commit `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`, line 123 fits the grid on the outer matrix. Line 137 updates a clone within each block. At the start of a later group within the same block, these can disagree. Both versions round the current compensated value. Only the data used to fit the grid differ.
- The NumPy implementation uses per-row asymmetric min/max grids including zero, rounding to nearest even, 1% mean-diagonal damping and the upper Cholesky factor of the inverse damped Gram. There is no activation reordering, clipping search or tensor packing. The original [quantizer](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L36-L79) and [GPTQ loop](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L98-L143) were read statically. The experiment uses float64, while the reference routine works in float32.
- Each seed draws 32 output rows and 256 input columns, with independent Gaussian weights scaled by 1/√256. Each of two populations gets its own 12-dimensional Gaussian factor loading matrix A, scaled by 1/√12. Each token is (noise + 2 × latent × A) / √5. This creates equal expected marginal variance but different covariance structure. Eight sequences of 32 positions and eight of 128 yield 256 short and 1,024 long tokens. Each condition reuses the identical rows.
- The [reference accumulator](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L32-L58) sums raw token outer products with a global factor. That factor cancels with proportional damping here because no input column is dead. The reference code replaces zero diagonal entries with 1 before damping. Equal token weights produce a 20/80 Gram mixture. Normalizing per sequence, as investigated in [MaCa](../../research_notes/discovery/MaCa.md), produces 50/50. This setup deliberately confounds sequence length with domain. It cannot tell whether length alone matters.
- Each test population uses 1,024 new tokens. Domain loss is squared output error divided by squared full-precision output norm. Balanced loss averages these two ratios. Bootstrap intervals use 10,000 resamples of whole seeds, preserving all matched arms. The two weighting arms share seeds, so they are not 64 independent trials.

## Replication and rejection criteria

Run from the directory containing `ptq` with Python 3 and NumPy. The saved outputs used Python 3.11.0 and NumPy 1.26.4.

```powershell
python -B ptq/research_opportunities/pilot/gptq_grid.py
python -B ptq/research_opportunities/pilot/weighting.py
```

The first program checks that the two grids agree on a diagonal proxy, scaling a Gram matrix preserves the selected grid in a fixed test, and all-zero weights stay zero. For every seed, the refreshed fit must match a reference run with one group per block. The static policy must also agree across block sizes. For G128 the two dynamic policies must produce identical dequantized weights.

**Next experiment.** Cross document topic with sequence length so that both topics appear at both lengths. First establish deterministic rebuilds using identical masks, positions and kernels, following the [calibration execution check](../../research_notes/discovery/calibration-execution.md). Compare three independently sampled calibration sets on a small model before expanding. Report equal-document, equal-token and target-traffic metrics side by side. If randomizing topic across lengths removes the reversal, the evidence favors a domain-weighting explanation. If the reversal survives with matched content and stable kernels, test position-dependent activation shifts.
