# Don’t Compress Away the Evidence — Secure Provenance Auditing for LLM KV Caches

Coverage | Paper: pp. 1–56 of 56 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=pOPF5E5PhW#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=pOPF5E5PhW) · [Chair](https://openreview.net/forum?id=pOPF5E5PhW&noteId=BI1FTG2xE9) · [Reject](https://openreview.net/forum?id=pOPF5E5PhW&noteId=eEetHeXnvH)

## Who can observe the evidence?

The archived manuscript subtitle on p. 1 is *Preserving LLM Ownership Signals in Compressed KV Caches*. FinCa treats evidence retention and language quality as separate objectives. A designated weight change produces a signal in the inference cache. A cooperating codec reserves capacity for that signal. A trusted monitor has access to aligned internal records and a clean reference (pp. 2–4). Because the codec can itself move a score, Table 1 compares marked and clean checkpoints under the same codec. This is a useful control for bias introduced by the instrument.

Table 3 reports complete two-symbol recovery on twenty held-out WikiText-2 documents per model across ten models. Appendix B specifies 96 tokens. The number twenty refers to the audit split, alongside twelve selection and sixteen calibration documents. Appendix E.1 reports exact recovery as low as 93% in the larger cumulative evaluation on six models. Equations 17–19 distinguish individual errors, whole-document recovery and the continuous statistic used in a sequential decision. Perfect observed recovery alone cannot calibrate false claims or establish identification capacity across licensees.

## Which result requires the specialized platform?

[QMRp](https://openreview.net/forum?id=pOPF5E5PhW&noteId=VIKB3zkOX6) contrasts the introductory motivation with the access in §2 and asks how often a special codec is needed. Table 21 records complete recovery under many adapted policies. Table 5 grants FinCa dedicated precision but leaves the mapping from other verification methods to these cache metrics unclear. That comparison mixes the effect of protection with the choice of method. The review also flags unusual clean perplexities, sensitivity of signal-to-noise ratios to small estimated variances, divergent storage ratios in search and test, and conflicting tuning descriptions. Table 8 indeed varies several parameters called fixed on p. 6. The suggested tokenization error remains conjectural.

[fQs5](https://openreview.net/forum?id=pOPF5E5PhW&noteId=JWkdNo80JF) asks what this much access buys over representation comparisons, how the payload could identify many copies, and what the serial dependencies cost during long prefill. The paper acknowledges the length, capacity and incremental modulation questions on p. 56. The review's reference to Appendix K appears mistaken. The limitations follow J.4. Different outcomes after fine-tuning do not by themselves establish a change in the proposed subspace.

## Audit the denominator before the interpretation

[zsAM](https://openreview.net/forum?id=pOPF5E5PhW&noteId=uznpDsFfKh) asks which fingerprint classes are affected and checks Table 5. Exact recovery of 110% is impossible. Zero bit errors and 78.25% exact recovery conflict if both refer to the same events with unrounded rates. Identical statistics across two settings need explanation but could reflect shared protected precision. Table 6 reports sensitivity and its complement despite promising false-positive trajectories. The review also requests a clearer diagram. An additional inconsistency appears on pp. 46–47. Qwen's INT8 row gives 90% exact recovery where prose claims every symbol recovered.

The [chair](https://openreview.net/forum?id=pOPF5E5PhW&noteId=BI1FTG2xE9) rejects over reporting, comparability and access. No rebuttal is archived. Preserve the matched-control idea for cooperative audits. The missing comparison is against other approaches afforded equally privileged evidence at matched storage and task quality. Page 10 discloses AI assistance including planning, implementation, debugging, script preparation, mathematical exposition and editing, with author verification claimed. Separate code was not assessed.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [QMRp](https://openreview.net/forum?id=pOPF5E5PhW&noteId=VIKB3zkOX6) | 70 | substantive | Cross-checks the access premise against Appendix G and audits search and reporting choices. An anomalous perplexity does not identify a preprocessing error. |
| [fQs5](https://openreview.net/forum?id=pOPF5E5PhW&noteId=JWkdNo80JF) | 70 | substantive | Identifies an alternative use of equal access and a prefill cost specific to prediction dependencies. The reviewer cites a nonexistent appendix letter and offers a speculative drift explanation. |
| [zsAM](https://openreview.net/forum?id=pOPF5E5PhW&noteId=uznpDsFfKh) | 70 | substantive | Checks several distinct metric relationships, separating impossible percentages from contingent inconsistencies. Resolution requires underlying event counts. |

<!-- checked pages=1-56 reviews=all discussion=all -->
