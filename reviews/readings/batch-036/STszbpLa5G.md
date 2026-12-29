# QuoVLA: Quotient Space for Vision-Language-Action Models
Coverage | Paper: archived extracted text pp. 1–12 of 12 through references. Cited appendices absent from archived PDF. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=STszbpLa5G) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=STszbpLa5G&noteId=dDctD7mmlJ)

## Can a quantizer learn which distinctions matter for an action?

[Equations 2–6, pp. 3–4](https://openreview.net/pdf?id=STszbpLa5G#page=3) fix one Bayes-optimal conditional action law. If the original representation is sufficient for that choice, grouping points with identical laws produces the coarsest partition preserving it. A separate squared-risk bound asks whether variation removed from the baseline within learned classes outweighs discarded action information and prediction changes. The target is conditional. If every learned input has its own class, the within-class benefit can vanish even with impressive task success. Preserving a conditional mean would also be weaker than preserving the whole law.

[Equations 7–13, pp. 4–5](https://openreview.net/pdf?id=STszbpLa5G#page=4) apply scalar quantization inside a Transformer feed-forward layer and at the output of a residual adapter before the language backbone. Visual, text and state features are jointly trained with the policy. A per-token maximum sets the scale, so identical integers can still produce distinct floating point prefixes. A trainable gate changes the surrogate gradient. [Equations 14–20, pp. 5–6](https://openreview.net/pdf?id=STszbpLa5G#page=6) use a shared, stop-gradient raw route to penalize excess first and second differences in predicted flow velocities. The reference bypasses the entire adapter. Relative temporal complexity (RTC) can change because of additional processing as well as rounding. It concerns predicted flow across the chunk, with no direct guarantee about physical motion. This is task-supervised feature quantization rather than deployment PTQ.

[Tables 4–5, p. 8](https://openreview.net/pdf?id=STszbpLa5G#page=8) report 352 successes in 400 robot attempts compared with 258 for π0.5. The apple task contributes 52 of the 94 additional successes. Fixed-checkpoint trial uncertainty differs from variability over training runs. LIBERO averages 99.6 at eight bits, 82.6 at four, 97.1 for the unquantized variant with a gate and 98.45 without adaptive STE. [Figure 3, p. 9](https://openreview.net/pdf?id=STszbpLa5G#page=9) offers more specific evidence. Under semantic perturbations, representation and action distances both fall to 0.03 while success reaches 99%. Under changed tasks action distance grows from 0.56 to 1.24, yet only 24% succeed. Changing actions and choosing the right action remain different endpoints.

## Three challenges to the explanation

- [VGxa](https://openreview.net/forum?id=STszbpLa5G&noteId=KmDAAXIsgl) accepts the value of paired diagnostics and asks how to test approximation to action classes beyond a few perturbations. A quantization × RTC comparison in otherwise identical runs would distinguish a benefit of the precision bottleneck from temporal regularization or an interaction.
- [CRwF](https://openreview.net/forum?id=STszbpLa5G&noteId=0XNkGzsVXe) asks whether Eq. 6 is positive in practice and why coordinatewise rounding should privilege action equivalence. Jointly learned embeddings can in principle map nuisance changes into small coordinates, but the ideal partition alone gives no evidence that this occurred. The reviewer also asks which RTC weight was used, flags unreconstructable control labels, questions splits behind unusually favorable Hard results, and notes π0.5's [LIBERO-Plus macro decline, Table 2](https://openreview.net/pdf?id=STszbpLa5G#page=7) from 86.5 zero-shot to 77.4 after fine-tuning. That warrants a matched rerun. The methods text places the adapter before contextual language processing, resolving the intended order behind the reviewer's figure question.
- [edaD](https://openreview.net/forum?id=STszbpLa5G&noteId=oeQX38edpf) explicitly flags the absent appendix, requests Eq. 25 and proposes a fixed versus learned gate control in addition to RTC ablation. This matters because a gate ending near 0.35 might merely reduce upstream step size. CRwF describes appendix results, including a sub-point RTC effect, but this archive ends at references on p. 12. Appendix A.1–A.12, including the full task table, risk definitions and certificate details, cannot be checked here.

The [chair](https://openreview.net/forum?id=STszbpLa5G&noteId=n3a0uQKfDk) credits broad empirical coverage, withholds acceptance over attribution and the theoretical gap, and notes no rebuttal. [Page 10](https://openreview.net/pdf?id=STszbpLa5G#page=10) discloses author generative AI use for language polishing.

## A stronger test of selective compression

Generate matched simulator states varying one nuisance at a time, then change only the required goal. Estimate reference action distributions through repeated demonstrations. Track integer collisions, scale differences, distances **after** dequantization, predicted distributions and task success. Repeat with fixed gates matched to the learned gate and with the same adapter trained without quantization. A reduction in nuisance sensitivity surviving those controls while goal-conditioned success holds would support selective compression even if exact equivalence classes are rare.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [VGxa](https://openreview.net/forum?id=STszbpLa5G&noteId=KmDAAXIsgl) | 60 | substantive | Separates the temporal penalty from the putative bottleneck with a factorial comparison. Offers less detail on how to validate the ideal partition. |
| [CRwF](https://openreview.net/forum?id=STszbpLa5G&noteId=0XNkGzsVXe) | 70 | substantive | Checks the sign of the unmeasured risk criterion, baseline reversals, control provenance and adapter placement. Appendix-specific assertions cannot be verified here. |
| [edaD](https://openreview.net/forum?id=STszbpLa5G&noteId=oeQX38edpf) | 60 | substantive | Connects missing Eq. 25 to the untested risk claim and suggests matching fixed gates. The proposed paired test still needs an independent action reference. |

<!-- checked pages=1-12 reviews=all discussion=all -->
