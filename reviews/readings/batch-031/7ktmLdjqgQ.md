# Don't Repeat Yourself: Stopping Verbatim Loops at Sampling Time
Coverage | Paper: archived extracted text pp. 1–26 of 26 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=7ktmLdjqgQ) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=DDP7qeEWWp)

## What changed during review

**Do not cite the submitted 47% as the final result.** The [chair](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=qNagTecm8g) reports that an implementation bug reduced the headline suppression estimate to 30% and that the authors withdrew or reversed claims about Pareto efficiency, the MMLU comparison, the human study, capability preservation and superiority over similar methods. The reviewer scores stayed at 1, 2 and 4. The chair considers the replacement experiments substantial enough for fresh review. No author replies are archived here, so the 30% figure is chair-reported. The exact bug, revised comparisons and new appendices cannot be checked from this record.

## Method and original evidence

[Sections 1–3, pp. 1–3](https://openreview.net/pdf?id=7ktmLdjqgQ#page=1) describe DRY as both a proposal and an evaluation of a sampler already in inference frameworks. The [references, p. 16](https://openreview.net/pdf?id=7ktmLdjqgQ#page=16) identify 2024 implementations. [Appendix A, p. 18](https://openreview.net/pdf?id=7ktmLdjqgQ#page=18) penalizes a token if it would continue an earlier occurrence of the current suffix. The logit subtraction grows exponentially with matching length, starting at length **at least** L in Eq. 1. Configurable structural tokens stop the match. Unpenalized logits retain their values, although normalization changes token probabilities whenever another logit changes.

[Tables 7–9, pp. 20–21](https://openreview.net/pdf?id=7ktmLdjqgQ#page=20) describe 168 test and 72 development prompts, an allowed length of two, a history range of 1,024 and a tuning objective minimizing suffix extension at length four subject to a distinct-4 floor. [Original Table 1, p. 5](https://openreview.net/pdf?id=7ktmLdjqgQ#page=5) reports SER@4 of 0.124 untreated, 0.121 for matched-frequency random intervention, 0.065 DRY and 0.043 hard blocking. Random perturbations test whether changing arbitrary candidates works. A more specific baseline needs to modify equally plausible continuations. A lower exact-match rate can itself indicate failure on a quotation request.

## The three reviews

- [o6bx](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=ugo9ihMr8i) favors the selective intervention and deployment evidence but asks what history must be kept, how runtime varies with the threshold and which structural tokens benefit. [Table 11, p. 24](https://openreview.net/pdf?id=7ktmLdjqgQ#page=24) gives 0.32 ms on a 12.30 ms forward pass at 128K for one model at batch one. Varying context length with a bounded search cannot establish scaling with L. Table 9 reports that removing breakers improves SER@4 from 0.053 to 0.041 while increasing penalties on required structural tokens from 1.2% to 28.4%. Examples and independent format validity checks would explain this trade-off.
- [QoJk](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=CHXDKQTF0S) checks both plotted objectives. Hard blocking has higher distinct-4 too, 0.986 versus 0.975. A third criterion such as valid formatting would be needed to rescue the trade-off. The reviewer flags the GPT-OSS architecture description, prior release, mismatches between Fig. 2 and Table 2 and an unmatched full-stack bar in [Fig. 12 and Table 15, p. 26](https://openreview.net/pdf?id=7ktmLdjqgQ#page=26). [Section 5.6 and Fig. 7, pp. 7–9](https://openreview.net/pdf?id=7ktmLdjqgQ#page=7) show human comparisons only against untreated and repetition-penalty outputs. The discussion extends preferences to two unseen comparators.
- [3V6v](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=eikva6LJ6Z) asks for soft fixed-length and hard breaker-aware alternatives. Their blanket assertion that no breaker ablation exists conflicts with Table 9, but the missing factorial comparison stands. Including the prompt in the blocking history might penalize necessary reuse in reasoning benchmarks. This is a reviewer hypothesis, separate from the chair's unspecified bug. The same reviewer questions contrastive decoding and count inconsistencies. [Page 4](https://openreview.net/pdf?id=7ktmLdjqgQ#page=4) acknowledges identical expert and amateur for the smallest model and describes six bootstrap cells despite a three-by-three model and seed matrix. A plot axis reaching 500 alone cannot establish outputs exceeded the 256-token cap.

[Page 10](https://openreview.net/pdf?id=7ktmLdjqgQ#page=10) discloses author AI help with drafting, editing, formatting and bibliography.

## Transfer to PTQ

The [AWQ runs, Tables 12–13](https://openreview.net/pdf?id=7ktmLdjqgQ#page=24) cannot isolate a precision effect. Cross precision with the sampler on the same checkpoint and prompts, then independently vary history scope, fixed versus variable match length, soft versus hard penalties and breakers. Report required-copy accuracy alongside unwanted repetition. An inference intervention can hide a compression failure or suppress a correct answer.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [o6bx](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=ugo9ihMr8i) | 60 | mixed | Asks concrete questions about retained suffix state and breaker errors. The positive verdict does not confront the conflicting method rankings. |
| [QoJk](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=CHXDKQTF0S) | 70 | substantive | Checks both axes of the claimed frontier and compares the actual human pairings to the discussion. The architectural correction is only a reviewer observation here. |
| [3V6v](https://openreview.net/forum?id=7ktmLdjqgQ&noteId=eikva6LJ6Z) | 70 | substantive | Proposes two close controls and connects history scope to reasoning scores. The suspected bug is unverified and the review overlooks Table 9. |

<!-- checked pages=1-26 reviews=all discussion=all -->
