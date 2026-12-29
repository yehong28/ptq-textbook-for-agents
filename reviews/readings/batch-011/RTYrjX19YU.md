# REPS: Compressed Expert Replacement for Multiversion MoE Serving
Coverage | Paper: archived extracted text pp. 1–12 of 12 including references. Cited supplement S1–S7 absent. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=RTYrjX19YU) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=RTYrjX19YU&noteId=7rUTcWtAVQ)

## What the representation buys

Two requests can route to expert 3 but require different weights. [Sections 3.1–3.3](https://openreview.net/pdf?id=RTYrjX19YU#page=4) select by request version, layer, expert and projection. Every version shares a compressed parent except for complete replacement records for selected experts. Changing the router, attention or another shared tensor requires a new parent. Both record types use two sign bytes per block of eight weights and one BF16 scale per projection. Two sign planes weighted 1 and 1/2 give four scalar levels in an orthogonal Hadamard basis. At fixed positive scale, nearest assignment separates into scalar decisions after transformation. Scale selection remains separate. [Eq. 5](https://openreview.net/pdf?id=RTYrjX19YU#page=5) reconstructs each coefficient by counting bit disagreements with a Hadamard row. Integer reconstruction feeds BF16 multiplication.

The direct assignment requires no calibration, but useful quality involves further training. [Sections 4.1–4.3](https://openreview.net/pdf?id=RTYrjX19YU#page=6) describe 106.8M continuation targets across eight stages with fixed expert codes, updated shared weights including the router, and later learned gains for the Qwen3-30B-A3B parent. Expert adaptation then freezes shared tensors and scales and trains floating-point latents for selected experts with discrete reassignment. Two bits refers to expert FFNs only.

## Four claims, four controls

- **Storage.** [Figures 1 and 4](https://openreview.net/pdf?id=RTYrjX19YU#page=8) compare structural versions changing four of 128 experts per layer. Sharing reduces four-copy weight allocation from 38.49 to 10.26 GiB. At 256 versions REPS and AQLM use 63.49 and 63.79 GiB. The principal reduction comes from sharing unchanged records. Request state, workspace and CUDA graphs are excluded.
- **Quality.** [Table 1](https://openreview.net/pdf?id=RTYrjX19YU#page=6) shows REPS beating the original BF16 endpoint on three perplexities. Continued training includes C4 and PTB training text and excludes evaluation overlaps by a reported 13-gram filter. AQLM has only 49.152M targets here. The authors state it wins at equal budgets. These rows do not isolate the codec.
- **Adaptation.** [Table 2](https://openreview.net/pdf?id=RTYrjX19YU#page=8) compares a 216 MiB complete replacement against 49.50 MiB rank-132 LoRA. The Code patch reduces target perplexity 12.26% with 0.27% increases on each control, passing all three fixed-initialization data orders. LoRA improves target more but fails retention. Neither passes the PubMed criterion. [Trinity](https://openreview.net/pdf?id=RTYrjX19YU#page=7) gives no fixed-200 successes for either method.
- **Execution.** [Table 3](https://openreview.net/pdf?id=RTYrjX19YU#page=9) keeps the qualified weights, scales and autoregressive decode fixed on A800. At batch eight the Code patch reaches first token in 411.83 ms versus 1,831.33 with the lookup decoder. This isolates backend prefill. [Page 6](https://openreview.net/pdf?id=RTYrjX19YU#page=6) reports whole-request rates reversing against AQLM at 512 output tokens. Under the tested synthetic arrivals, mixed batches meet both latency goals in selected bursts, with no Poisson cell meeting all criteria.

## What the reviews leave unresolved

[8yUP](https://openreview.net/forum?id=RTYrjX19YU&noteId=9ZqACEV17H) values the systems experiment but requests matched ExpertWeave workloads given the quality and inter-token disadvantages. [mBZn](https://openreview.net/forum?id=RTYrjX19YU&noteId=WeDAksK7lp) also asks about the unusual LLVQ row, training of other baselines and capture policy. [Page 5](https://openreview.net/pdf?id=RTYrjX19YU#page=5) explicitly distinguishes eager BF16/NF4 from captured AQLM/REPS. [3qr5](https://openreview.net/forum?id=RTYrjX19YU&noteId=DA0QxAp5xJ) requests training-matched BF16, clearer Trinity axes, patch removal and variable patch counts, and flags missing appendices. The extracted manuscript ends with references. [1xgo](https://openreview.net/forum?id=RTYrjX19YU&noteId=vUpTHSkVd4) credits the decoder intervention but asks whether expert-only customizations are representative, which gains survive other formats and how generation quality changes. The authors’ own released Instruct/Thinking comparison changes shared weights.

[The chair](https://openreview.net/forum?id=RTYrjX19YU&noteId=sjE3AesD3m) cites 1.77–1.80 MB code deltas and 21 versions at 12.27 GiB. The accessible paper describes complete replacement tensors at 216 MiB. The archive contains no author reply establishing the relationship between these figures. Keep serialized changes separate from resident reconstructed records pending verification.

**Textbook experiment.** Fix qualified patches and vary the serving strategy independently of the decoder. Compare against ExpertWeave at equal continuation, capture policy, arrival traces and output lengths. Report retained domains, resident bytes, time to first token and the generation length at which the throughput ranking reverses.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [8yUP](https://openreview.net/forum?id=RTYrjX19YU&noteId=9ZqACEV17H) | 70 | substantive | Compares matched continuation budgets and separate latency measures before requesting a workload-matched alternative. |
| [mBZn](https://openreview.net/forum?id=RTYrjX19YU&noteId=WeDAksK7lp) | 70 | substantive | Checks training text and target counts and identifies where a weaker baseline endpoint was selected. Capture policy also needs clarification. |
| [3qr5](https://openreview.net/forum?id=RTYrjX19YU&noteId=DA0QxAp5xJ) | 60 | substantive | Flags missing appendices and asks how much of the gain over BF16 comes from additional training. Direct verification is limited. |
| [1xgo](https://openreview.net/forum?id=RTYrjX19YU&noteId=vUpTHSkVd4) | 60 | substantive | Questions the prevalence of expert-only updates and the transfer of the decoder benefits. No deployment sample supplied. |

<!-- checked pages=1-12 reviews=all discussion=all -->
