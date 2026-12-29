# Balancing Fairness and Accuracy in Data-Restricted Binary Classification

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=iVaxLjVRQN#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=iVaxLjVRQN) · [Chair](https://openreview.net/forum?id=iVaxLjVRQN&noteId=9ZRZzg2lyW) · [Reject](https://openreview.net/forum?id=iVaxLjVRQN&noteId=hvR2RogfmT)

## A benchmark for what could be achieved given a fitted distribution

The authors ask how much accuracy an ideal classifier must sacrifice to honor multiple fairness definitions. The four scenarios cross access to the sensitive attribute at prediction time with a requirement that transformed feature distributions agree across groups. They partition the feature space by vector quantization. Each cell receives a probability of a positive decision. They optimize those probabilities subject to group rates and bounds on differences between neighboring cells, then hold the decision map fixed and optimize a stochastic remapping of cells (Eqs. 3–11, pp. 5–6). The latter penalizes distributional discrepancy. Residual discrepancy in Table 1 shows that exact independence need not hold at the chosen weights.

The [separate supplement, printed pp. 13–32](https://openreview.net/attachment?id=iVaxLjVRQN&name=supplementary_material), was also checked in full as extracted text, including Appendices A–M and the table entries. Figure images were unavailable. The [chair](https://openreview.net/forum?id=iVaxLjVRQN&noteId=9ZRZzg2lyW) wanted explanations for the empirical patterns and a clearer contribution. No author response is archived.

## Which objections survive the definitions?

[wq6f](https://openreview.net/forum?id=iVaxLjVRQN&noteId=3HmpIJmWBH) asks why synthesize data and whether the scoring formulas make sense. Cell probability is the mass assigned to a whole region. Under the common decision rule in §3.1, equal group distributions of cells imply equal positive rates by averaging that same rule. Likewise, if the positive and negative joint masses match in every cell, every randomized cell decision has expected accuracy one half. Appendix C uses joint masses in the objective. The concern about notation is justified, but neither proposed contradiction establishes a failure.

[5mdp](https://openreview.net/forum?id=iVaxLjVRQN&noteId=3mvGSxQXFS) distinguishes a probability of acting from a predicted probability of the label and suggests adding cell information to an existing postprocessor. Compare at the same held-out accuracy before enforcing constraints. The review's proposed equivalence between equal accuracy and demographic parity fails even with binary decisions. A perfect classifier has equal accuracy but different positive rates whenever groups have unequal class prevalence. Appendix B defines predictive equality through false positives, distinct from positive predictive value.

[ENEz](https://openreview.net/forum?id=iVaxLjVRQN&noteId=NeULXOxivV) asks why the strict equal-accuracy and predictive-equality pairing costs about 3% on Adult and 10% on Law upon withholding the sensitive attribute (p. 8), and whether penalty weights, additional criteria or additional groups change the answer. Appendix K already considers three group criteria with individual fairness. Multiple pairwise bounds on linear rates still give linear constraints. Positive predictive value adds a variable denominator. The reviewer also identifies a key distinction. Even if the deployed rule omits the attribute, fitting or auditing the group constraints requires group statistics.

[VFAT](https://openreview.net/forum?id=iVaxLjVRQN&noteId=j4fTaF2Ad4) separates approximation, generator estimation and attainment by a learned classifier. [Appendices A, H, J and L](https://openreview.net/attachment?id=iVaxLjVRQN&name=supplementary_material#page=16) sharpen the issue. The authors fit CT-GAN, generate one million examples and optimize with 256 cells. Their comparison with real data uses only 48, 20 and 59 cells on Adult, Law and Dutch Census. Observation 1 assumes equal occupancy. Even perfect sampling from a fitted generator cannot correct bias in that generator.

## Test the arithmetic before interpreting the frontier

With column-stochastic T, input mass p and output scores s, expected positives equal sᵀTp. Appendix D.2 (printed p. 20) ends with pᵀTs instead. Those expressions can differ for asymmetric mixing. Check against explicit enumeration on two unequal cells, then test the fitted policy on real held-out cases at several resolutions. A finite optimization can be precise while the population frontier remains uncertain.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [wq6f](https://openreview.net/forum?id=iVaxLjVRQN&noteId=3HmpIJmWBH) | 60 | mixed | Proposes limiting cases for the probability formulas and asks for generalization. The proposed contradictions miss the common scoring rule and the joint masses. |
| [VFAT](https://openreview.net/forum?id=iVaxLjVRQN&noteId=j4fTaF2Ad4) | 70 | substantive | Separates the cost of partitioning from the cost of fitting a generator and asks about generalization. The proposed density estimator would also require validation. |
| [5mdp](https://openreview.net/forum?id=iVaxLjVRQN&noteId=3mvGSxQXFS) | 60 | mixed | Identifies a more direct postprocessing comparison and a score ambiguity. Conflates equal accuracy and equal positive rates. |
| [ENEz](https://openreview.net/forum?id=iVaxLjVRQN&noteId=NeULXOxivV) | 70 | substantive | Uses the measured disparity between datasets to ask what drives the cost and distinguishes prediction from audit access. The question about additional criteria overlooks Appendix K. |

<!-- checked pages=1-12 reviews=all discussion=all -->
