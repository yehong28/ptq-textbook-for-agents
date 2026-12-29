# The Fixed Cost Is Worth Cutting — End-to-End Speedups for Activation-Sparse LLMs

Coverage | Paper: pp. 1–37 of 37 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only, no archived author replies or follow-ups

[Manuscript](https://openreview.net/pdf?id=2JHUz2a27I#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=2JHUz2a27I) · [Chair](https://openreview.net/forum?id=2JHUz2a27I&noteId=y7m2M6wosQ) · [Reject](https://openreview.net/forum?id=2JHUz2a27I&noteId=rj0fzYe8ML)

## Why do dead neurons still cost time?

If only 6.79% of intermediate rows are live, the arithmetic saved on two feedforward projections looks enormous. On ProSparse-Llama-2-7B those two projections already account for only about 5% of remaining weight traffic. Obtaining the gate itself consumes another 36.8% (Figure 1, p. 3 and Appendix B.1, p. 17). The authors model time as a fixed overhead plus a term proportional to active rows. They use the existing gate to mask weight reads, capture the decode step as a CUDA graph and compress further projections to eight bits. A separate reuse mechanism uses lagged similarities across twelve deep layers to decide whether to reuse earlier outputs (pp. 4–5, 16).

The most instructive result comes from a failure. Splitting a full graph and making decisions layer by layer takes 13.878 ms/token against 11.166 for full computation. In a controlled rerun, replaying the same decisions removes synchronization and cosine calculations without changing sampled logits. Latency falls from 14.163 to 11.992 ms, almost identical to the split path without gates (11.996 ms, Appendix D.4, pp. 27–28). The experiment identifies a critical path. It leaves open how fine-grained decisions implemented entirely on device would perform.

## What could a user infer from the headline?

- [g7ZW](https://openreview.net/forum?id=2JHUz2a27I&noteId=i0FCQNuD57) found the figures and organization difficult to follow, questioned the novelty of familiar components, and pressed for attribution and realistic generation tests. Table 1 (p. 6) and Appendix E.1 (p. 29) separate three benefits. The proposed stack reaches 2.66× over the downloaded eager release and 1.38× over the official graph path. At matched BF16 precision and graph execution the gain is 1.08×. Timing alone cannot establish fidelity. Appendix A.6 (p. 15) lists the gate among quantized projections and then says it remains BF16 in fidelity trials, unlike the final speed trial. The exact configuration needs reconciliation.
- [FJTH](https://openreview.net/forum?id=2JHUz2a27I&noteId=vlkLRapt7k) valued the profiling and temporal observation, saw overlap with standard performance models, and challenged the scope of both speed and fidelity. On 1,319 GSM8K questions, 17 regressions plus 20 repairs yield a 2.81% correctness flip rate with Wilson interval 2.04–3.84%. That interval crosses the 3% threshold. The NLL criterion was relaxed after the original upper bound failed (p. 19). In free-running text the reuse path matches 95.0% of tokens at 7B and 92.4% at 13B (p. 33). The perfect agreement in a teacher-forced probe cannot substitute for these results.
- [jT6E](https://openreview.net/forum?id=2JHUz2a27I&noteId=zWQzzbm6aY) endorsed the cost diagnosis and asked which real workloads sustain reuse. The twelve-model study maps similarity. Only two models exhibit the effect under its common protocol (p. 32). On ordinary text the default 7B gate fires in 6 of 256 positions and speed is unchanged. Its 1.230× result comes from a repetition loop with median divergence of 1.12 nats on reused steps (pp. 20–21, 30). A separate timing harness underlies these measurements (p. 36). Multiplying this speedup into Table 1 would be unsupported.

## What survives rejection

The [chair](https://openreview.net/forum?id=2JHUz2a27I&noteId=y7m2M6wosQ) asked for stronger experiments, novelty and exposition, and mistakenly described training acceleration. The experiments concern decoding. Preserve the replay experiment as a general method for pricing a decision separately from its consequences. Report conditional error whenever a rare decision could disappear in aggregate percentiles.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [g7ZW](https://openreview.net/forum?id=2JHUz2a27I&noteId=i0FCQNuD57) | 50 | mixed | Requests attribution and realistic generation but mixes those issues with organization and broad novelty concerns. No second judgment visible. |
| [FJTH](https://openreview.net/forum?id=2JHUz2a27I&noteId=vlkLRapt7k) | 60 | substantive | Separates the profiling insight from familiar performance modeling and questions which fidelity result supports deployment. Limited process evidence. |
| [jT6E](https://openreview.net/forum?id=2JHUz2a27I&noteId=zWQzzbm6aY) | 60 | substantive | Recognizes the bottleneck while questioning whether temporal reuse persists on other workloads. No independent replication. |

<!-- checked pages=1-37 reviews=all discussion=all -->
