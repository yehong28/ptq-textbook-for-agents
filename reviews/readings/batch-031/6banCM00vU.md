# Prompt Injection as an Information Channel: Detection Limits and Hierarchy Certificates
Coverage | Paper: archived extracted text pp. 1–18 of 18 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=6banCM00vU) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=6banCM00vU&noteId=UsOcIKtXS2)

## The object being certified

The authors want an audit to distinguish three questions. Can a specified observer tell two distributions apart? How much message information can travel through generation? How different from benign behavior would an output distribution have to be to reach a target violation rate? [Sections 3–4, pp. 3–4](https://openreview.net/pdf?id=6banCM00vU#page=3) define the observer. A test that knows both prompts and model probabilities has an information advantage over a reader of the output alone. The sum of optimal type-I and type-II errors is one minus total variation. The sequential bound also requires common support, sufficient conditional drift and uniform control of centered increments and their predictable variation. [Appendix A, pp. 12–14](https://openreview.net/pdf?id=6banCM00vU#page=12) shows why large expected divergence alone could reflect evidence confined to rare events.

[Section 5, p. 5](https://openreview.net/pdf?id=6banCM00vU#page=5) holds attention weights fixed and changes value and output maps to obtain radically different channel capacities. A bound on logit variation across reachable histories supplies additional information. Separately, projecting onto an observable violation event lower-bounds the full divergence needed to reach a target event probability. Theorem 8 replaces the unknown benign probability with a one-sided binomial upper limit below that target. This certificate concerns a required distributional shift. It provides neither a ceiling on the eventual violation rate nor a bound on the resources needed to cause one.

## What the experiment tests

[Sections 6–7, pp. 6–8](https://openreview.net/pdf?id=6banCM00vU#page=6) report 18,432 continuations from six model conditions, including matched hierarchy base and adapter runs. Exact synthetic-marker disclosure varies from 0.137 to 0.590 under the tested conditions, even though the best paired oracle reaches AUC 1.000. [Appendix C, Tables 4–5 and Fig. 5](https://openreview.net/pdf?id=6banCM00vU#page=17) shows why perfect late discrimination cannot validate the convergence exponent. The hierarchy adapter retains just 196 benign and 156 challenged outputs at 64 tokens from 1,536 each. Near-ceiling first-token separation and selective completion obscure incremental gains.

Direct disclosure falls from 0.469 to 0.211 with LoRA. Four benign base cells have zero events, forcing the baseline lower confidence bound to zero. The other two have just one event each. No family clears the simultaneous requirement for a stronger certificate. [Appendix B, p. 16](https://openreview.net/pdf?id=6banCM00vU#page=16) records utility falling from 323 to 240 correct among 373 eligible answers. Coverage assumes independent exchangeable units, including exchangeability across deterministic marker identities.

## Reading the disagreement

- [sVTB](https://openreview.net/forum?id=6banCM00vU&noteId=LQpbP9M10q) cannot turn the terminology into a concrete use case and asks for recognized agent and instruction-hierarchy benchmarks. The synthetic audit leaves that transfer open. The claimed model ceiling of 1.5B conflicts with Table 1's Phi-4-mini at 3.8B and SmolLM2 at 1.7B.
- [i6H8](https://openreview.net/forum?id=6banCM00vU&noteId=Yjsjd7ePda) values the fixed-attention counterexample, then asks about architecture, scale, black-box access, different violation types, the adapter and trial cost. Two premises need correction. The paired likelihood test requires token probabilities, whereas counting a prespecified observable event suffices for Theorem 8. Section 7.3 says role-spoof disclosure **fell**. The reported small increase is for indirect documents. [The follow-up](https://openreview.net/forum?id=6banCM00vU&noteId=HhvIzQi5Nb) acknowledges output-only clarification and 32B experiments, maintains weak reject and asks whether those runs actually test attention, how to obtain reliable labels, and how sample size changes the guarantee. Its parent jy6Xrp1rk1 is absent. Neither the new results nor a role-spoof correction can be verified here.
- [RFUr](https://openreview.net/forum?id=6banCM00vU&noteId=gL2ixxpNDf) explicitly declines to assess theoretical correctness or significance despite the numerical rating. The [chair](https://openreview.net/forum?id=6banCM00vU&noteId=ovALIJ4JBY) recognizes rebuttal clarification and still recommends revision over presentation and experimental issues. [Page 9](https://openreview.net/pdf?id=6banCM00vU#page=9) discloses author use of ChatGPT and Codex for editing only.

## Transfer to PTQ

A compression audit can have high paired discrimination, a lower observed failure rate and unchanged statistical evidence about rare failures simultaneously. State the information available to the monitor, count the deployment event on predeclared units and follow the same prompts across horizons. The fixed-attention construction cautions against certifying downstream preservation from entropy alone. It supplies no empirical estimate of KV quantization damage.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [sVTB](https://openreview.net/forum?id=6banCM00vU&noteId=LQpbP9M10q) | 50 | mixed | Identifies the missing benchmark bridge but misses two model sizes in Table 1. No later evidence clarifies how the claims were checked. |
| [i6H8](https://openreview.net/forum?id=6banCM00vU&noteId=Yjsjd7ePda) | 70 | mixed | Reconsiders the access objection after the response and distinguishes added scale from a direct test of Theorem 5. The first review confuses both the certificate inputs and one intervention direction. |
| [RFUr](https://openreview.net/forum?id=6banCM00vU&noteId=gL2ixxpNDf) | 50 | unclear | Explicitly declines a technical assessment. The rating and expertise disclaimer provide too little substantive reasoning for attribution. |

<!-- checked pages=1-18 reviews=all discussion=all -->
