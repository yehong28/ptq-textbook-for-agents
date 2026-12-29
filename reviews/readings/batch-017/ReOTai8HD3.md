# DynamicKV — Predictive and Reversible KV-Cache Precision Allocation for Agentic LLM Inference

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ReOTai8HD3#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ReOTai8HD3) · [Chair](https://openreview.net/forum?id=ReOTai8HD3&noteId=chOMbC77j3) · [Accept](https://openreview.net/forum?id=ReOTai8HD3&noteId=S3sVFnFD9H)

## When will restoring old precision pay off?

A tool result can draw little attention for several turns before it matters again. Its importance also depends on whether four bits already suffice. DynamicKV fits a GRU to next-interval attention and an MLP to damage from lowering one region’s precision. Damage means the largest positive change in reference-token negative log likelihood during a teacher-forced replay. Their product ranks upgrades per additional GPU byte (Eqs. 2–8, pp. 5–6). This is a heuristic score. Both predictors see overlapping features and the product need not be a calibrated probability.

A four-bit base stays on the GPU. Host memory retains a four-bit approximation of the difference between that base and eight-bit KV. Restoring the residual approximates the eight-bit state. Table 2 (p. 9) changes both the hot representation and permission to restore. Tables 6–7 (p. 15) offer a cleaner contrast. Holding the representation, ranking and budget fixed, allowing repeat promotion raises Qwen3-8B MATH-500 from 51% to 61% and BFCL V4 from 44.5% to 55.5%.

## Where plausible deployment objections became measurements

[9ych](https://openreview.net/forum?id=ReOTai8HD3&noteId=uJyc2UUyoa) asks whether a single demotion in otherwise high precision teaches the risk encountered among already degraded neighbors. The [reply](https://openreview.net/forum?id=ReOTai8HD3&noteId=Rus8zRRE74) reports precision-recall area 0.71 in both settings at roughly 22% prevalence. At a common 28.3% GPU KV target, DynamicKV leads the strongest tested baseline by 2.4 points on MATH-500 and six on τ²-bench. Two AIME 2025 seeds yield 58.33% with a wide question-bootstrap interval of 43.33–73.33%. One extra correct answer moves a single run by 3.33 points. The authors also specify training sizes and 128-step decisions. [9ych](https://openreview.net/forum?id=ReOTai8HD3&noteId=Z3hvfudIWl) raises the score to 4.

[Rf2o](https://openreview.net/forum?id=ReOTai8HD3&noteId=TG9UOE7rBx) asks what is new relative to Polestar, asks for competing dynamic methods and demands host accounting. The [reply](https://openreview.net/forum?id=ReOTai8HD3&noteId=dU1S4F12ua) distinguishes directly restoring KV precision from retrieving hidden states for recomputation. The new ThinKV comparison uses a fallback threshold scheme after calibration failed and warrants caution. For four 32K prompts, 5.225 GiB of GPU KV comes with 9.891 GiB process host memory including 4.855 GiB pinned. Timings include scheduling and transfers.

[WrMs](https://openreview.net/forum?id=ReOTai8HD3&noteId=UMwwAvLucx) asks about FP8, engine costs and workload transfer. The [new experiment](https://openreview.net/forum?id=ReOTai8HD3&noteId=wAT18sIVo1) switches from the original 27B/A100 setup to 8B on a modified 4090. At 32K and batch four, decode throughput nearly ties FP8 and end-to-end throughput rises 8.12%. At 8K FP8 leads. Transferring from τ² to BFCL costs three success points. The [reviewer](https://openreview.net/forum?id=ReOTai8HD3&noteId=MyTriVYYm5) requests the reverse. [BFCL to τ²](https://openreview.net/forum?id=ReOTai8HD3&noteId=h4lAHkYutK) loses one point despite risk precision-recall area falling from 0.7992 to 0.6871. [WrMs](https://openreview.net/forum?id=ReOTai8HD3&noteId=A7nVBRsRwC) is satisfied.

## What acceptance supports

The [chair](https://openreview.net/forum?id=ReOTai8HD3&noteId=chOMbC77j3) recommends an oral presentation. The [decision](https://openreview.net/forum?id=ReOTai8HD3&noteId=S3sVFnFD9H) records acceptance. Keep concurrency separate from individual service speed. In Table 1 (p. 9), at each method’s maximum stable batch, 32K aggregate throughput rises from 146.6 to 153.5 tokens/s against BF16 while per-request throughput drops from 12.22 to 5.12. State the deployment objective before choosing the winning configuration.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Rf2o](https://openreview.net/forum?id=ReOTai8HD3&noteId=TG9UOE7rBx) | 60 | substantive | Names a competing restoration design and asks where the host-side cost is counted. |
| [9ych](https://openreview.net/forum?id=ReOTai8HD3&noteId=uJyc2UUyoa) | 70 | substantive | Contrasts isolated demotion with errors among degraded neighbors and updates after the paired comparison. |
| [WrMs](https://openreview.net/forum?id=ReOTai8HD3&noteId=UMwwAvLucx) | 60 | substantive | Requests FP8 and transfer measurements. The follow-up gives little evaluation of the changed platform. |

<!-- checked pages=1-18 reviews=all discussion=all -->
