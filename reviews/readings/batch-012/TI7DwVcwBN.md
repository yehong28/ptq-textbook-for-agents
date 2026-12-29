# Nonlinear Error Cancellation at Fixed ReLU Rounding Endpoints

Coverage | Paper: pp. 1–56 of 56 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=TI7DwVcwBN#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=TI7DwVcwBN) · [Chair](https://openreview.net/forum?id=TI7DwVcwBN&noteId=gv4TnFfNLL) · [Reject](https://openreview.net/forum?id=TI7DwVcwBN&noteId=p0EhimQyig)

## Which correlations can change bias?

A neuron with preactivation close to zero can switch its ReLU gate under rounding. Making each weight unbiased leaves the probability and size of those switches undetermined. The paper fixes a two-layer, bias-free network on three Gaussian inputs. It asks what can be gained by changing only the dependence between choices of the original adjacent rounding endpoints. A separate supplement mentioned on pp. 8 and 12 falls outside this 56-page archive.

Table 1 (p. 3) is the key to the answer. Fixing the complete distribution of rounding choices within each neuron fixes the expected output of that neuron. Since the outputs add, coupling neurons can then change only the variance part of expected squared error (Eq. 13). Allowing correlation between two coordinates **inside** each neuron can also change the mean. Here two groups have opposite signs and different hidden scales. The chosen covariance makes their scale-adjusted transverse variances cancel in the leading ReLU boundary term (Eqs. 9–12, p. 4). A fixed-gate proxy gives exactly the same expected loss under both local laws when neurons are independent (Eq. 125, p. 40).

Coordinating rounding counts along ordered directions then bounds variance by a constant times h²/m², for step h and width m (pp. 12–15). At sufficiently small dyadic steps with mh bounded below, the best complete product-row law has expected loss of order h⁴ log(1/h), versus h⁴ when only scalar marginals are fixed. At fixed finite width the arithmetic family instead has ordinary optimum of order h² (pp. 15–19). These are different experiments.

## The reviews reveal a misunderstanding worth correcting

[1bpe](https://openreview.net/forum?id=TI7DwVcwBN&noteId=qukRLLBSKX) cannot identify the central objects or application and asks how humans checked the manuscript. [RGKN](https://openreview.net/forum?id=TI7DwVcwBN&noteId=2PCjz2NT52) sees a tractable problem but requests a new introduction and questions the contribution of the test log. The review itself illustrates the cost of exposition. The product-row class allows arbitrary dependence **across** neurons. The modified-row class fixes a particular internal correlation. The broader scalar class permits arbitrary dependence consistent with the individual marginals.

[92Sn](https://openreview.net/forum?id=TI7DwVcwBN&noteId=X9hyfxTbcS) considers the paper apparently sound but asks about depth and biases. The density extension (Theorem 15, pp. 31–34) retains the planar construction and assumes known densities. Lemma 11 (p. 20) even gives a three-bit setting where plausible pairwise covariances have no joint distribution. No reply is archived. The [chair](https://openreview.net/forum?id=TI7DwVcwBN&noteId=gv4TnFfNLL) cites readability, comparisons and author responsibility in the [rejection](https://openreview.net/forum?id=TI7DwVcwBN&noteId=p0EhimQyig). The archived p. 8 explicitly assigns responsibility to the authors. That textual discrepancy is separate from the unanswered question about human checks.

## A better first figure

Show the two-by-two comparison from Table 3 (p. 7) before the theorem. At width 1,024 and step 1/64, changing the local law cuts squared bias from 0.006128 to 0.003367 in h⁴ units. Coupling across neurons cuts product-row variance from 6.467809 to 0.067332. In the twelve paired cases the bias improves every time, yet the modified prefix law loses on total expected loss three times (Table 5, p. 48). Measure how much bias is available to remove before building a practical algorithm around asymptotic bias cancellation.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1bpe](https://openreview.net/forum?id=TI7DwVcwBN&noteId=qukRLLBSKX) | 50 | mixed | Undefined objects and missing motivation impede evaluation. The question about author checking provides no reviewer-process evidence. |
| [RGKN](https://openreview.net/forum?id=TI7DwVcwBN&noteId=2PCjz2NT52) | 50 | mixed | Locates references that require later definitions and questions what a test log contributes. The review is largely about accessibility. |
| [92Sn](https://openreview.net/forum?id=TI7DwVcwBN&noteId=X9hyfxTbcS) | 50 | mixed | Asks about depth and biases, but some extension is already in the appendix. Technical reassessment is limited. |

<!-- checked pages=1-56 reviews=all discussion=all -->
