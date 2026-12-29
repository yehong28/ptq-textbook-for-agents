# Federated Fine-Tuning of Code Language Models: A Controlled Comparison of FedAvg, FedProx, and FedAdam Under Language-Heterogeneous Clients
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=78Tj0cLhki) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=78Tj0cLhki&noteId=A1bm6Ov1rq)

## The question the experiment can answer

The authors ask whether the simplest adapter aggregation survives client specialization by programming language, how close collaboration gets to centralized tuning and what it costs. [Sections 3–4, pp. 4–6](https://openreview.net/pdf?id=78Tj0cLhki#page=4) use five fully participating clients simulated sequentially on one GPU. Each trains rank-16 adapters over a frozen NF4 Qwen2.5-Coder-1.5B, 200 examples per client per round, five local epochs and 20 rounds. The alternatives are sample-weighted averaging, a client proximal penalty and adaptive server updates. [Appendix B, pp. 13–14](https://openreview.net/pdf?id=78Tj0cLhki#page=13) derives 18,464,768 trainable parameters. That gives about 37 MB for one bfloat16 adapter in one direction. A round with download and upload on all clients has ten such transfers before overhead. Section 4.2 compares against a full bfloat16 parameter payload, while the actual quantized base stays put.

[Tables 3–5, pp. 7–8](https://openreview.net/pdf?id=78Tj0cLhki#page=7) show FedAvg leading both benchmark means in all partitions. Its HumanEval+ scores are 40.0, 36.4 and 29.1 versus FedAdam's 25.8, 11.6 and 18.3. [Table 7, p. 13](https://openreview.net/pdf?id=78Tj0cLhki#page=13) confirms FedAvg wins each of the nine paired comparisons against this FedAdam configuration. Recomputing the centralized versus by-language paired differences from the listed seeds gives 8.52, 12.79 and 6.09 points, mean 9.13 and nominal two-sided p ≈ 0.043, consistent with Table 5. Correct arithmetic cannot repair the comparison. The by-language FedAdam standard deviation of 1.6 is also smaller than FedAvg's 3.1, contradicting §5.3's across-condition variability claim.

## Why the result lost its interpretation

- [Gt6E](https://openreview.net/forum?id=78Tj0cLhki&noteId=BU9muihIU7) identifies a change of data as well as a change of partition. IID and Dirichlet clients see CodeAlpaca instructions, while language clients see github-code-clean source. The single centralized score of 38.2 cannot describe the matched union of both. [Sections 5.5–6, p. 9](https://openreview.net/pdf?id=78Tj0cLhki#page=9) acknowledge the confound, then repeat a causal federation cost. The reviewer requests a matched centralized run with samples, token counts, steps and schedule, a server sweep, and explicit Dirichlet sampling and weighting. Giving everyone 200 examples may erase the supposed quantity skew or preserve it only in client weights. Table 6's language ordering also needs base and centralized deltas and comparable test rigor.
- [3X8d](https://openreview.net/forum?id=78Tj0cLhki&noteId=Wxs9Qeherz) asks for local-only runs and catches an unspecified operation. Averaging adapter factors separately introduces cross-client products when the resulting factors are multiplied. Averaging reconstructed updates preserves each client's pairing but can increase rank. The reviewer also asks about tuning and figure readability and flags alleged citation errors involving Cai, Kumar and Luo in [pp. 10–11](https://openreview.net/pdf?id=78Tj0cLhki#page=10). The proposed corrections remain reviewer claims. The review's assertion that all learning rates were 0.01 needs qualification. Table 2 gives local AdamW at 0.0002, with 0.01 for the FedAdam server.
- [1Xbu](https://openreview.net/forum?id=78Tj0cLhki&noteId=VoDcUIvBYo) uses the seven-method OpenFedLLM comparison, also acknowledged in [Table 1, p. 3](https://openreview.net/pdf?id=78Tj0cLhki#page=3), to ask what finding survives beyond the original combination of settings. A fixed server learning rate and proximal coefficient test particular defaults. Equal search budgets and training curves are required to infer robustness or diagnose instability.

No author reply is archived. The [chair](https://openreview.net/forum?id=78Tj0cLhki&noteId=NrulqDaGfN) explicitly permits empirical novelty and rejects because the two main inferences lack controls. [Page 10](https://openreview.net/pdf?id=78Tj0cLhki#page=10) discloses author AI assistance with drafting, editing and formatting and describes checking generated code.

## Transfer to PTQ

Keep the narrow practical recommendation for these defaults. To isolate aggregation in a quantized adapter study, partition one identical token pool both randomly and by language. Compare each to its matched pooled and local runs. Then cross factor averaging with update averaging under a stated rank and bandwidth budget. The paper holds base precision fixed, so it supplies no estimate of a quantization penalty.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [Gt6E](https://openreview.net/forum?id=78Tj0cLhki&noteId=BU9muihIU7) | 70 | substantive | Cross-checks fixed subsampling against the claimed quantity skew, asks which denominator sets weights and separates test rigor from retention. The underlying implementation remains unavailable in this exchange. |
| [3X8d](https://openreview.net/forum?id=78Tj0cLhki&noteId=Wxs9Qeherz) | 70 | substantive | Independently identifies factor versus update aggregation and lists specific bibliographic conflicts. The local and server rates are conflated and the replacement citations remain unverified. |
| [1Xbu](https://openreview.net/forum?id=78Tj0cLhki&noteId=VoDcUIvBYo) | 60 | substantive | Matches the prior seven-method comparison to the burden on new empirical claims and requests equivalent search budgets. No sweep or independent troubleshooting is provided. |

<!-- checked pages=1-14 reviews=all discussion=all -->
