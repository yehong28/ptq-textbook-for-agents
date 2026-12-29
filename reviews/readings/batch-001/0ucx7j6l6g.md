# LSMXQ — Layerwise Salience-Aware Mixed-Precision Quantization for Efficient LLM Inference

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0ucx7j6l6g#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=0ucx7j6l6g) · [Chair](https://openreview.net/forum?id=0ucx7j6l6g&noteId=0YXE7hUAuu) · [Reject](https://openreview.net/forum?id=0ucx7j6l6g&noteId=irR67NMqFH)

## Can a smaller model run faster when the arithmetic stays four-bit?

The authors compress weights below four bits while retaining the ability to multiply on Blackwell’s native FP4 path. Groups of 32 weights use indices into subsets of representable FP4 values. A dynamic program minimizes the sum of Hessian-weighted reconstruction costs while hitting a prescribed index budget and avoiding groups split across 1,024-bit boundaries (§§3.1–3.3, pp. 3–6). It optimizes those local costs within each packing block. There is no corresponding optimum for downstream accuracy or throughput.

Table 8 (p. 9) gives the cleanest example. With 4 GiB of KV cache, Qwen3-32B reaches 1,208.96 tokens/s against native NVFP4’s 1,952.65 on an RTX 5090. With 10 GiB available for cache, the compressed version reaches 2,888.89 tokens/s while native NVFP4 cannot run. A capacity gain reverses a speed ranking. On Qwen3-8B, though, the extra cache brings virtually no gain past 16 GiB (Table 7). Fitting a larger cache only matters when the workload can use it.

## Three independent audits

- [wcTA](https://openreview.net/forum?id=0ucx7j6l6g&noteId=r41qYa8mhx) priced a possible subset identifier per group, asked which precision the baselines use, and requested quality for native NVFP4. [The authors](https://openreview.net/forum?id=0ucx7j6l6g&noteId=xrBWnhj1GK) clarified that each model shares its level subsets across groups for each width. Width codes and two scale levels still add 0.625 bits per weight, putting nominal two-bit groups at 2.625 on average across the configuration, before any unquantized tensors. The manuscript names FP16 for the coarser scale and the reply names BF16, which cost the same. The authors estimate about 0.2 extra bits for GPTQ and SliM-LLM and negligible overhead for QTIP. In vLLM, Qwen3-8B scores 63.18% versus 72.94% for NVFP4. That makes a substantial price for memory visible.
- [D8fe](https://openreview.net/forum?id=0ucx7j6l6g&noteId=wvULgmfsi1) wanted simpler allocators on identical kernels, optimized competitors, and decoding separated from multiplication. [The reply](https://openreview.net/forum?id=0ucx7j6l6g&noteId=58cVR6FiYf) reports 7.6% and 3.8% worse perplexity for two heuristics. Small and intermediate token counts use fused paths. At large sizes a separate kernel expands a layer into scratch space. The authors report 83 μs for Qwen3-8B, accounting for 39% of layer latency at 256 tokens and 11% at 2,048. Marlin uses a different storage budget. Transfer to datacenter GPUs remains open.
- [LPU5](https://openreview.net/forum?id=0ucx7j6l6g&noteId=QFFUb9eZOL) also checked whether the claimed memory could include embeddings and the output head, predicted an instruction bottleneck from a cross-device slowdown, flagged anomalous ARC-Easy baselines and identified calibration-dependent reversals. In Table 32 (p. 20), changing calibration moves Llama-7B 2.5-bit accuracy by 10.72 points. [The response](https://openreview.net/forum?id=0ucx7j6l6g&noteId=9zDtk8LIDc) reports profiling consistent with that bottleneck, a tokenization correction narrowing the QTIP comparison to near parity, and smaller calibration gaps with subsets and sample counts fixed. Subset choice still used the reported WikiText-2 split. A C4 cross-check on one model helps, but evaluation influenced the calibration recipe. The promised revised memory, ablation and deployment tables are absent from this archived version, which ends at Table 43.

## What survives rejection

The [chair](https://openreview.net/forum?id=0ucx7j6l6g&noteId=0YXE7hUAuu) cites storage, specification and fairness, with ratings still negative. No individual follow-up establishes which replies failed to persuade. Preserve three separate comparisons in any systems study. Measure speed with identical live state, capacity with identical physical memory, and quality on exactly the deployed path. Combining their most favorable results can describe a system no one can actually run.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [wcTA](https://openreview.net/forum?id=0ucx7j6l6g&noteId=r41qYa8mhx) | 70 | substantive | Prices the missing subset identity under groupwise selection and asks at what level the choice is shared. The reply resolves the ambiguity. |
| [D8fe](https://openreview.net/forum?id=0ucx7j6l6g&noteId=wvULgmfsi1) | 60 | substantive | Suggests isolating allocator quality with the same format and kernel, then timing decoding separately. No follow-up test by the reviewer. |
| [LPU5](https://openreview.net/forum?id=0ucx7j6l6g&noteId=QFFUb9eZOL) | 70 | substantive | Checks the resident memory against high-precision tensors and uses the cross-device discrepancy to propose a decoding bottleneck. The diagnosis remains a hypothesis. |

<!-- checked pages=1-23 reviews=all discussion=all -->
