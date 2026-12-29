# Which PTQ comparisons can fit a small budget?

**For a short first replication, compare GPTQ and BAQ on OPT-2.7B and measure actual stored bits.** [BAQ Table 2](https://arxiv.org/pdf/2506.05664v1#page=9) lists 517.08 and 797.07 seconds. Their sum is 21.90 minutes of quantization on one A100 80 GB. The table does not state the precision of the timed runs. Treat this as a scheduling reference until the exact configuration is matched. The [histogram discrepancy](evidence/BAQ-p008.md) makes the accounting test useful even before running a large benchmark.

## One comparison per row

The sums below count each listed duration once under sequential execution. The estimates exclude obtaining checkpoints and data, porting code, additional seeds, benchmark evaluation and time waiting for hardware. They are reported timing subtotals under specific paper settings. No hardware was rented or benchmarked.

| Scope | Reported device | Individual run times | Derived subtotal | What is still needed |
|---|---|---|---:|---|
| [BAQ, Table 2](https://arxiv.org/pdf/2506.05664v1#page=9) · OPT-2.7B | 1 A100 80 GB | GPTQ 517.08 s, BAQ 797.07 s | 21.90 min | C4, 128 × 2,048 positions, budget definition and tensor inventory. |
| [FOEM, Table 8](https://arxiv.org/pdf/2507.11017v2#page=7) · Llama-3-8B | 1 A800 80 GB | GPTQ 825.50 s, GPTAQ 1,112.20 s, FOEM 828.90 s | 46.11 min | Results average three sampling seeds (p.5). Table 8 leaves timing aggregation unspecified. This sum cannot price a complete three-seed replication. |
| [SignRound, Table 8](https://arxiv.org/pdf/2309.05516v5#page=12) · Llama-2-7B W4G-1 | 1 A100 80 GB | SignRound 1,041 s, AWQ 1,328 s, GPTQ 1,821 s | 69.83 min | 512 calibration samples per method. Include CPU contention and accuracy evaluation in a real schedule. |
| [FOCUS, Table 6](https://arxiv.org/pdf/2608.01847v1#page=7) · Qwen3-4B FP4 | 1 H20 | MR-GPTQ 29 min, FOCUS 19 min | 48 min | Peak memory 45 and 77 GB. The faster procedure consumes more memory. |
| [PrefixQuant, Table 6](https://arxiv.org/pdf/2410.05265v2#page=12) · Llama-3-8B | 1 A100 80 GB | Identify 0.2 min, initialize 0.7 min, tune W4A4KV4 for 2.2 h | 132.9 min | 20 epochs of tuning. Stopping at 0.9 min produces the untuned arm. |
| [QuaRot, p.7](https://arxiv.org/pdf/2404.00456v2#page=7) · Llama-2-70B | 1 A100 | Transform 5 min, GPTQ 2 h | 125 min | 128 × 2,048 WikiText-2 training positions. VRAM capacity unspecified in the timing sentence. |

These papers mostly give a single duration per configuration. The following medians describe a mix of algorithms on the same model and hardware. Calibration workloads can differ. These ranges do not measure repeatability.

| Source | Workload and method count | Median | Range |
|---|---|---:|---:|
| [SignRound, Table 8](https://arxiv.org/pdf/2309.05516v5#page=12) | Llama-2-7B W4G-1, A100 80 GB, 5 methods | 1,328 s | 19–10,255 s |
| [SignRound, Table 8](https://arxiv.org/pdf/2309.05516v5#page=12) | Llama-2-13B W4G-1, A100 80 GB, 5 methods | 2,630 s | 30–18,186 s |
| [FOEM, Table 8](https://arxiv.org/pdf/2507.11017v2#page=7) | Llama-3-8B, A800 80 GB, 3 methods | 828.90 s | 825.50–1,112.20 s |

The SignRound 70B panel assigns 128 samples to OmniQuant and describes 512 for other methods. Its [p.2 discussion](https://arxiv.org/pdf/2309.05516v5#page=2) explains that HQQ needs no calibration data. The HQQ timings are retained with that qualification at all three sizes. The 70B panel mixes calibration sizes even among methods that need samples. A100, A800, H20 and H200 hours remain separate throughout.

## What fits in memory?

- **CPU only.** The [paired GPTQ mechanism test](../research_opportunities/pilot/README.md) and [FragCal table recheck](../research_opportunities/fragcal/README.md) are runnable now. They test a numerical mechanism and published arithmetic.
- **24 GB.** [TesseraQ Table 5](discovery/TesseraQ.md) lists 17.5 GB and 3.2 h for the 128-sample, batch-one case. Hardware identity is unresolved and this is a reduced recipe. [CMPQ Table 8](https://arxiv.org/pdf/2410.13056v4#page=12) reports 24.2 GB for Llama-2-7B. Confirm units and allocator overhead before promising a fit.
- **One 80 GB accelerator.** Prefer the explicitly single-device A100 or A800 rows above, on the matching hardware. [FOCUS](https://arxiv.org/pdf/2608.01847v1#page=7) reports 85 GB for Qwen3-8B on H20, exceeding 80 GB on the paper's units. An 80 GB card does not automatically support every FP4 recipe.
- **Multiple accelerators.** [VPTQ Table 2 and p.9](https://arxiv.org/pdf/2409.17066v2#page=8) lists 19 hours for each of two Llama-2-70B configurations on four A100 80 GB GPUs. That gives 76 assigned A100-hours for one configuration. The memory column describes inference. [AQLM Appendix D](https://arxiv.org/pdf/2401.06118v4#page=14) gives a 3–4 day eight-GPU quantization scenario and a separate 1–2 day eight-A100 fine-tuning projection for 70B. Hardware identity in the first scenario is less specific.

## Scopes that must stay separate

**Precomputation.** [GuidedQuant Tables 8–9](https://arxiv.org/pdf/2505.07004v4#page=19) list 0.9 h on a single RTX 6000 Ada for 4-bit LNQ with guidance at g=4 on Llama-2-7B. The caching rows also list 0.3 h on one A100 and 0.8 h with four RTX 6000 Ada, plus 7 and 106 GiB of disk. Those are separately listed GPU costs. The ledger avoids inferring another factor of four. Charge reusable caches once only when model, inputs and statistics match.

**Campaigns.** [FragCal Appendix F.4](https://arxiv.org/pdf/2611.11079v1#page=23) estimates 3,000 PVC tile-hours including exploratory work. Its 154.80 process-hours of recorded evaluation cover 142 of 144 dense W4 evaluations and are already inside the campaign. A physical PVC has two tiles. A sum of evaluator wall times cannot be equated to hardware utilization.

**Contradictions.** [ZeroQuant p.8](https://arxiv.org/pdf/2206.01861v1#page=8) describes the same 350M W4/8A16 recovery as 1.1 hours in Table 4 and 3.1 hours in the paragraph. The reported 0.027% of 128 × 32 A100-hours is approximately 1.106 hours, which supports the table value. Both observations remain flagged. [QLLM Table 4](https://arxiv.org/pdf/2310.08041v3#page=9) labels the model 65B while nearby prose mentions 7B. Exclude the five timing rows from model-size regressions until resolved.

## Reading the data

[Compute audit](compute_audit.csv) contains **243 observations from 51 of 96 original works**. It includes calibration, selection, quantization, training, component costs, evaluation, a solver cap and campaigns. Each observation is a reported configuration or claim. Counts of observations are neither independent experiments nor paper counts.

- 223 observations concern elapsed time, 11 list device hours and six list GPU cost with an unresolved convention. The remaining three cover a server range, a sum of process times and a solver limit.
- 161 records across 30 works have a computable device-hour value or bound from elapsed time and an explicit count. This includes projections, unnamed GPU models, PVC tiles, and flagged conflicts. Filter by device, status and scope before use. Device hours describe reserved capacity for the stated duration.
- [Coverage](compute_coverage.csv) lists all 96 works. Of the other 45, ten have unmatched timing leads, 33 have no match under a limited keyword screen, and two have HTML notes alone. Missing entries do not establish that the authors omitted a cost.
- The timing values are numeric. A single reported observation repeats the value in both bounds. A blank bound is open, and a blank device or precision is unresolved. Look up the paper ID in the [catalog](../paper_catalog.csv) for the version, original PDF, notes and matching walkthrough.

Run `python -B ptq/tools/build_compute.py` to rebuild. It checks the presence of each time value on its cited page as a transcription guard. The page match alone cannot verify column alignment. Scopes, caveats and rows are manually specified in the builder. The figures above describe the seed corpus. For focused readings of additions, see [the discovery notes](discovery/README.md).
