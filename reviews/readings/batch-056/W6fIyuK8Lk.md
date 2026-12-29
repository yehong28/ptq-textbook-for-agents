# Drift Type and Magnitude Detection in Image Classification Neural Networks

Coverage | Paper: pp. 1–19, all extracted text including references, including Appendices A.1–A.13 | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · W6fIyuK8Lk](https://openreview.net/pdf?id=W6fIyuK8Lk) · [Reject](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=ZhxWelTC12)

## Estimate the nuisance variable before the severity

A classifier can lose confidence because the stream contains more hard classes, even when camera conditions are unchanged. [Equation 1, p. 4](https://openreview.net/pdf?id=W6fIyuK8Lk#page=4) expresses confidence given predicted class as a mixture over true classes. To distinguish this from image corruption, [Equations 2–7, pp. 5–6](https://openreview.net/pdf?id=W6fIyuK8Lk#page=5) calibrate thresholds where neighboring severities produce distinct cumulative confidence distributions. Stack the ordinary and thresholded confusion matrices, fit latent class counts by least squares for each candidate severity, then rank by residual norm. A second network votes on known corruption families. Quantization means discretizing severity here.

There are two reproducibility hazards. [Section 3, p. 6](https://openreview.net/pdf?id=W6fIyuK8Lk#page=6) selects the **highest** network-plus-residual score after **more than** half the types indicate corruption. [Algorithm 1, p. 15](https://openreview.net/pdf?id=W6fIyuK8Lk#page=15) uses argmin and at least half. A large voting share with small residual should win under the stated intent. Add a test where all network votes and the best residual agree, then check a tied gate and a zero minimum residual.

## Which scope objections matter?

* [zwwk](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=DNwzQpMxr6) criticizes the introductory detour, names competing temporal definitions of type and questions the lone comparator. The scalar objection is weaker. Equation 1 can mix probability laws with scalar weights, and p. 4 actually equates type with effect type. The problem is how broadly the results are advertised.
* [7nHb](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=S93Wwlsk1f) identifies the logical limit of supervised recognition of a fixed menu, requests real webcam data, statistical justification, a separate algorithm and a downstream use. The algorithm is in the appendix. A set of noise parameters on [p. 7](https://openreview.net/pdf?id=W6fIyuK8Lk#page=7) still leaves open whether equal severity changes imply equal risk or action.
* [URgh](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=WNrkHhJ2W4) asks about timestamps, ordering of testing and learning, the threshold heuristic and a pipeline diagram. This is offline calibration and batch inference. [Appendix A.13, p. 19](https://openreview.net/pdf?id=W6fIyuK8Lk#page=19) slides a 1,000-image window by 200 over ordered synthetic levels and takes the majority as truth. It does not evaluate detection delay with repeated changes. Requiring a change specifically in the conditional label law goes beyond the stated covariate problem.
* [DDRT](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=rH3z14LIOR) explicitly skipped the appendix, questions provenance of the borrowed estimator and requests contemporary comparisons and precise architecture reporting. A method's original venue says little about suitability. One baseline and unstable estimates forcing a 20-superclass CIFAR100 shadow model do limit the conclusion.

The [chair](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=M6zH8rLHvt) notes unanimous below-threshold votes and no rebuttal before [rejection](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=ZhxWelTC12). Preserve the test under varying class proportions. [Table 2, p. 9](https://openreview.net/pdf?id=W6fIyuK8Lk#page=9) cuts high-skew CIFAR10 Gaussian average error from 2.32 to 0.62 grid steps, but MNIST Poisson worsens from 1.19 to 1.52 there despite the text singling out low skew. [Table 3, p. 10](https://openreview.net/pdf?id=W6fIyuK8Lk#page=10) changes grid resolution and p. 7 reports severity assuming correct type. Evaluate the whole pipeline on unseen mixtures in physical units and score decisions about intervention, including false alerts from class mix alone.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer zwwk](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=DNwzQpMxr6) | 60 | mixed | Checks definitions against table entries and a specific equation. Mistakes a possible mixture of distributions for a forced scalar. |
| [Reviewer 7nHb](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=S93Wwlsk1f) | 60 | substantive | Identifies an operational consequence of quantifying severity and proposes a concrete real stream. Misses the separate algorithm in Appendix A.5. |
| [Reviewer URgh](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=WNrkHhJ2W4) | 60 | mixed | Asks whether the evaluation actually alternates testing and training. A changing label conditional is too restrictive for the stated task. |
| [Reviewer DDRT](https://openreview.net/forum?id=W6fIyuK8Lk&noteId=rH3z14LIOR) | 60 | mixed | Explicitly limits the reading to the main text and identifies a broken architecture description. Venue-based criticism offers little guidance about a fair test. |

<!-- checked pages=1-19 reviews=all discussion=all -->
