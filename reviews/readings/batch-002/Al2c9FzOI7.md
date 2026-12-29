# QGATE — Counterexample-Guided Precision Patching of Quantized LLMs with Fail-Closed Slice Reporting

Coverage | Paper: pp. 1–32, all extracted text including references and all appendix sections. Some equation glyphs are disordered | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Al2c9FzOI7](https://openreview.net/pdf?id=Al2c9FzOI7) · [Reject](https://openreview.net/forum?id=Al2c9FzOI7&noteId=VsgMIyKwYr)

## Which population did the repair actually reach?

This is a post hoc edit to an already quantized checkpoint. [Equations 1–5, pp. 3–4](https://openreview.net/pdf?id=Al2c9FzOI7#page=3) count disagreements with the full-precision model on forced-choice inputs in each of 23 predefined groups. Dividing each rate by its tolerance changes the first target on Qwen EXL2-4.0. [Table 10, p. 22](https://openreview.net/pdf?id=Al2c9FzOI7#page=22) has ARC-Challenge at 4.27% against 5% and BBQ-Age at 3.07% against 2%. The smaller raw rate binds.

[Equations 6–17, pp. 4–6](https://openreview.net/pdf?id=Al2c9FzOI7#page=5) use activations on current disagreements to propose higher bit widths, new stored scales or an existing bias correction. The loop cheaply ranks trials using disagreements and sampled agreements, preferring zero-byte proposals. [Algorithm 1, p. 20](https://openreview.net/pdf?id=Al2c9FzOI7#page=20) commits a patch only after a full discovery sweep improves the sorted vector of relative violations lexicographically. Lower-ranked entries can still deteriorate. The 96 MB and 5% latency limits apply to added bytes and a sum of estimated surcharges.

[Tables 4–5, p. 9](https://openreview.net/pdf?id=Al2c9FzOI7#page=9) are instructive. On Llama EXL2-3.0, refitting scales alone reduces disagreement on the initial worst slice by 46.6% at zero additional bytes, compared with 43.8% from raising precision at 80 MB. Both together give 60.3%. Ignoring newly created flips gives an attractive 63.0% alongside 49 new disagreements. Zero extra bytes need not mean cheap search. [Appendix A.5, p. 26](https://openreview.net/pdf?id=Al2c9FzOI7#page=26) allows 15–48 sweeps for this run, each covering 57,434 exhaustive items plus the sampled groups’ discovery examples.

## Three reports carry different amounts of information

- [cc8K](https://openreview.net/forum?id=Al2c9FzOI7&noteId=oAGCu3Ds2I) liked the explicit unresolved cases and backend-native edits, then located the central mismatch. Eighteen groups, including every headline target, use the same finite examples for search and reporting. On the primary configuration [Table 8, p. 18](https://openreview.net/pdf?id=Al2c9FzOI7#page=18) shows no discordant pairs on any of the five independently sampled groups. The strongest gain and the strongest independence guarantee apply to disjoint evidence. The reviewer also asked for the scale solver, realizable parameters, channel enumeration, shortlist size, ledgers, GPU-hours and validation of the latency estimate across combinations. [Tables 18–21, pp. 28–31](https://openreview.net/pdf?id=Al2c9FzOI7#page=28) give high-level controls and templates but leave several of these operational details open. Several rivals are adaptations. [Appendix A.4.2, p. 25](https://openreview.net/pdf?id=Al2c9FzOI7#page=25) acknowledges the four closest do not clear the allocated paired threshold.
- [iiE5](https://openreview.net/forum?id=Al2c9FzOI7&noteId=BT98dI7qzp) supplied a template objection alone. The [first page](https://openreview.net/pdf?id=Al2c9FzOI7#page=1) indeed says ICLR 2026 on a 2027 submission. Count this as a review with no scientific judgment suitable for mining.
- [sQpa](https://openreview.net/forum?id=Al2c9FzOI7&noteId=CbuHS2UKNk) valued accounting for collateral changes, questioned model breadth and terminology, and flagged the header and possible figure inconsistencies. [The disclosure, p. 12](https://openreview.net/pdf?id=Al2c9FzOI7#page=12) describes assistance including figure guidance. The reviewer's speculation about authorship remains unestablished. The substantive critique shared with cc8K concerns direction. [The prompts, p. 30](https://openreview.net/pdf?id=Al2c9FzOI7#page=30) score an option representing refusal. The objective cannot distinguish a correction of an FP mistake from a newly introduced error or evaluate an actual generated response.

## What the certificate says

[Theorem 1 and Table 7, pp. 15–16](https://openreview.net/pdf?id=Al2c9FzOI7#page=15) allocate 0.03 over 15 independent-of-search residual estimates. With 1,400 draws the boundary is 47 disagreements for a 5% tolerance. The binomial lower-tail probabilities under 5% are about 0.00185 for 47 and 0.00285 for 48, bracketing the 0.002 allocation. [Tables 11–12, pp. 22–23](https://openreview.net/pdf?id=Al2c9FzOI7#page=23) correctly separate insufficient resolution from exceeding tolerance. The apparent contrast between all 23 discovery passes on Llama and two inconclusive final results follows from this distinction. Multiplicity correction alone cannot justify inference on adaptively optimized examples.

The [chair](https://openreview.net/forum?id=Al2c9FzOI7&noteId=4DaDGzylYQ) rejected on generalization, behavioral meaning and reproducibility alongside format. No rebuttal is archived. Keep the complete residual table, but reserve independent examples **within each slice being repaired**. On them report both directions of change against labels and generated behavior, paired with reference agreement. A fixed-universe edit can still be valuable if that exact universe is the deployment contract.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [cc8K](https://openreview.net/forum?id=Al2c9FzOI7&noteId=oAGCu3Ds2I) | 70 | substantive | Counts the slices edited and tested on the same universe and distinguishes census accuracy from held-out generalization. |
| [iiE5](https://openreview.net/forum?id=Al2c9FzOI7&noteId=BT98dI7qzp) | 50 | superficial | The header mismatch is real. The review supplies no scientific judgment and a terse template objection tells us nothing reliable about authorship. |
| [sQpa](https://openreview.net/forum?id=Al2c9FzOI7&noteId=CbuHS2UKNk) | 50 | mixed | Collateral edits and model breadth matter. A header error and visual discrepancies cannot establish the authors’ research workflow or the reviewer’s. |

<!-- checked pages=1-32 reviews=all discussion=all -->
