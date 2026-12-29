# Protecting Images from Autoregressive Editing via Token Discrepancy Maximization

Coverage | Paper: pp. 1–17, all extracted text including references | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · NLc8KJzXBK](https://openreview.net/pdf?id=NLc8KJzXBK) · [Accept](https://openreview.net/forum?id=NLc8KJzXBK&noteId=aDA7fFOaMq)

## A protective effect needs a definition of successful editing

TokenShield aims to preserve an image's appearance while reducing unauthorized editing. A continuous feature can move without changing a discrete token, and a changed token can still be near its predecessor. [Figure 1 and Eq. 2](https://openreview.net/pdf?id=NLc8KJzXBK#page=4) therefore distinguish the fraction of changed assignments from their mean squared displacement. [Equations 8–11](https://openreview.net/pdf?id=NLc8KJzXBK#page=6) integrate over displacement thresholds, replacing each binary failure indicator with a distance gap between the two candidate sets.

There are three distinct claims. The surrogate identifies an optimal discrete choice under conditions. It can also move a particular tokenizer's representations in practice. Whether those changes prevent the requested edit in another system is a separate measurement. [Appendix A.2](https://openreview.net/pdf?id=NLc8KJzXBK#page=13) already shows that loss tending to zero can coexist with full displacement shortfall. At a tie, existence of an optimal candidate among nearest neighbors leaves the actual tie-break open. [Equation 19](https://openreview.net/pdf?id=NLc8KJzXBK#page=14) explains why a feature-level gradient guarantee can disappear after normalization or cancellation. The broad minimizer claim on [page 2](https://openreview.net/pdf?id=NLc8KJzXBK#page=2) needs that scope.

## Three versions of the objection

[EUwY](https://openreview.net/forum?id=NLc8KJzXBK&noteId=9yMuoiFtR0) connects all three gaps. The [common frozen tokenizer](https://openreview.net/pdf?id=NLc8KJzXBK#page=7) need not match each of eight editors. Cross-editor transfer alone cannot distinguish discrete assignment changes from general feature transfer. [Table 2](https://openreview.net/pdf?id=NLc8KJzXBK#page=8) gives Emu Edit mean paired LPIPS 0.636 versus 0.631 for the direct soft comparator, without uncertainty. [Table 9](https://openreview.net/pdf?id=NLc8KJzXBK#page=16) gives target-text similarities of 0.215 versus 0.220. The reviewer requests direct instruction success, content preservation, robustness and matched cost. The reported seconds in §4.3 time editing after protection, leaving preparation cost open.

[Wwth](https://openreview.net/forum?id=NLc8KJzXBK&noteId=mJKMTUoj8S) welcomes the move beyond diffusion editors while questioning reliance on JPEG and the absence of adaptive evaluation. Their challenge to output distance is constructive. A disruption that changes irrelevant details could score well with the requested action intact. The [appendix's additional feature distances](https://openreview.net/pdf?id=NLc8KJzXBK#page=15) offer alternative representations of that same kind of difference.

[K79E](https://openreview.net/forum?id=NLc8KJzXBK&noteId=BdHTZJPmel) makes the false positive concrete. Clothing changes to the requested color while the person's identity also changes. Record both outcomes separately. The two examples in Figure 1 also have 100% flips for all three direct methods. They motivate measuring distance among changed tokens but cannot show unchanged assignments bottleneck protection. The review requests sensitivity to the comparator temperature and number of thresholds. The former is a real tuning issue. Equation 11 uses all distinct intervals with their exact widths, so reducing them would test an approximation to the method.

## Audit the denominator and the outcome

[Section 4.1](https://openreview.net/pdf?id=NLc8KJzXBK#page=7) exempts DCT-Shield from the common pixel budget. Table 1's Emu Edit DICE result is 0.482 versus 0.497 for that method and at most 0.480 for the other external methods. The stated 13/16 DINO wins count all six external methods. At displayed precision I count 14/16 against the five with matching budgets. [Table 4](https://openreview.net/pdf?id=NLc8KJzXBK#page=9) also gives the soft comparator higher input PSNR in all six settings, a reason to compare at matched fidelity.

All three reviews are weak accepts. The [chair](https://openreview.net/forum?id=NLc8KJzXBK&noteId=7vWOk28AVA) credits a rebuttal showing lower instruction following on EditAR. No author note is archived to check its protocol or size. Preserve that as a chair-reported result on one editor. In future studies first restrict to instructions the clean system can execute, pair randomness, blind the outcome judges and cross-tabulate requested change against unintended damage. The difference between failure and a successful but damaged output is the key unresolved quantity. [Page 10](https://openreview.net/pdf?id=NLc8KJzXBK#page=10) discloses generative AI for image data and LLM assistance for prose.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer EUwY](https://openreview.net/forum?id=NLc8KJzXBK&noteId=9yMuoiFtR0) | 70 | substantive | Checks the appendix exceptions, comparator margins and timing denominator. Cannot identify the path behind transfer. |
| [Reviewer Wwth](https://openreview.net/forum?id=NLc8KJzXBK&noteId=mJKMTUoj8S) | 60 | substantive | Names relevant robustness work and a proxy failure case. Does not quantify its prevalence. |
| [Reviewer K79E](https://openreview.net/forum?id=NLc8KJzXBK&noteId=BdHTZJPmel) | 70 | substantive | Builds a concrete semantic counterexample and reads Figure 1 against the motivation. Threshold selection is partly specified by construction. |

<!-- checked pages=1-17 reviews=all discussion=all -->
