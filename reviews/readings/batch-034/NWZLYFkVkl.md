# Precision Audits for Compiled Transformers with Source-Level Ground Truth

Coverage | Paper: pp. 1–32, all extracted text including references, through Appendix V | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · NWZLYFkVkl](https://openreview.net/pdf?id=NWZLYFkVkl) · [Reject](https://openreview.net/forum?id=NWZLYFkVkl&noteId=GM89dxc9pl)

## Where an exact check still needs a reference

The host factorizes a fixed matrix. CRAFT emits transformer weights for the two substitutions, with runtime right-hand sides. Of 154 source systems, 12 return a known node without executing the solve. [§§3–4](https://openreview.net/pdf?id=NWZLYFkVkl#page=3) therefore distinguish 142 executing programs, a 30-program diagnostic subset and a 40-matrix input test. The question is whether attention fetches the prescribed source value. The proposed oracle checks a float64 score margin against a dot-product error bound and falls back to rational arithmetic when unsure. [Lemma 1](https://openreview.net/pdf?id=NWZLYFkVkl#page=8) uses an integer position gap to derive a sufficient significand budget of about 2 log₂ P + 4.4 bits for this quadratic encoding, with separate storage and range conditions in [Appendix B](https://openreview.net/pdf?id=NWZLYFkVkl#page=14).

[Tables 4–5](https://openreview.net/pdf?id=NWZLYFkVkl#page=6) show 105 of 142 programs break in full bf16. Protecting the address path alone leaves three broken at 17 bits and zero at the seven [tested widths from 18 up](https://openreview.net/pdf?id=NWZLYFkVkl#page=16), consistent with the 359,202-row replay. Median relative solution drift stays around 0.00426. Conversely [Appendix M](https://openreview.net/pdf?id=NWZLYFkVkl#page=21) finds that pruning 0.2% of nonzero coefficients changes 12 of 30 raw solutions with every address still correct. Reporting a single success flag would lose this distinction.

## What each review would require

- [NJZd](https://openreview.net/forum?id=NWZLYFkVkl&noteId=9E2c599naU) declares compiler expertise and limited field confidence. The reviewer wants one end-to-end source example, states why input-dependent loops complicate an oracle and asks whether reference scores use fused operations, what rounds and what happens at range limits. [Appendix T](https://openreview.net/pdf?id=NWZLYFkVkl#page=31) explicitly limits the mechanized work to algebra under assumptions. Rounding rules for simulated widths do not completely specify the oracle’s actual arithmetic. A dynamic reference interpreter could supply a trace per observed input even where a global unrolled certificate is unavailable.
- [FFeM](https://openreview.net/forum?id=NWZLYFkVkl&noteId=Cvz9nb0GXd) asks how the exact winner is checked against source intent. The lemma supports the intended index for its template when that target is present and eligible. The implementation audit should separately verify that the compiler emitted the correct query and mask for the source instruction. The reviewer also asks what the fix buys over fp32 and whether a clean shadow is required. [Appendix D](https://openreview.net/pdf?id=NWZLYFkVkl#page=17) gives 38.9 MB versus 25.9 MB uniform fp32, with timing against bf16. [Tracr score injection](https://openreview.net/pdf?id=NWZLYFkVkl#page=26) uses a clean model. The [standalone decoder rewrite](https://openreview.net/pdf?id=NWZLYFkVkl#page=28) is a distinct intervention. Official ACDC recovers the known topology despite 232/256 wrong int8 outputs in case 47. That establishes a limit on inferring function from topology, consistent with the reviewer’s view of ACDC’s remit.
- [5w6W](https://openreview.net/forum?id=NWZLYFkVkl&noteId=hgz8EcMvfz) challenges undefined terms, script references, CRAFT provenance, slow tiny programs and negative transfer. [Fig. 1](https://openreview.net/pdf?id=NWZLYFkVkl#page=3) does explain the host/compiler split, though the relationship to Tracr’s similarly named component deserves explicit treatment. The 44-variable ceiling is given for the diagnostic subset. [Tracr’s one-bit score tests](https://openreview.net/pdf?id=NWZLYFkVkl#page=25) and [trained controls](https://openreview.net/pdf?id=NWZLYFkVkl#page=29) constrain any wider numerical claim.

## Transfer the verification procedure

[The chair](https://openreview.net/forum?id=NWZLYFkVkl&noteId=Jas1VpjZzy) cites negative reviews and no reply, without resolving these questions. [Appendix V](https://openreview.net/pdf?id=NWZLYFkVkl#page=32) discloses substantial author LLM assistance including oracle implementation, experiments and drafting. For a new PTQ audit, log the intended source target, exact emitted winner, deployed winner and returned value separately. Inject a wrong but easily representable query. If exact and deployed winners still agree, only the independent source test should catch it. Then swap to binary keys under the same contract. [Table 8](https://openreview.net/pdf?id=NWZLYFkVkl#page=9) recovers all 1,024 selectors in bf16 at the price of ten key dimensions versus two. This control locates the failure in the representation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer NJZd](https://openreview.net/forum?id=NWZLYFkVkl&noteId=9E2c599naU) | 70 | substantive | Distinguishes unrolling from an input-dependent execution bound and identifies arithmetic choices that change the oracle margin. No implementation inspection reported. |
| [Reviewer FFeM](https://openreview.net/forum?id=NWZLYFkVkl&noteId=Cvz9nb0GXd) | 70 | substantive | Separates exact-score agreement from source intent and spots both the shadow dependency and fp32 comparison. Does not establish the latter as a claimed speedup. |
| [Reviewer 5w6W](https://openreview.net/forum?id=NWZLYFkVkl&noteId=hgz8EcMvfz) | 60 | mixed | Raises a specific provenance ambiguity with Tracr and traces opaque names into appendices. Overstates the absence of a testbed description and blurs population sizes. |

<!-- checked pages=1-32 reviews=all discussion=all -->
