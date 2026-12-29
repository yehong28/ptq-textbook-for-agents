# Fast Learning Beyond Finite Variance — Fractional Bernstein Geometry under Heavy-Tailed Losses

Coverage | Paper: pp. 1–68 of 68 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 16 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=poibTlGTMV#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=poibTlGTMV) · [Chair](https://openreview.net/forum?id=poibTlGTMV&noteId=Fhmb4SnnWz) · [Reject](https://openreview.net/forum?id=poibTlGTMV&noteId=lhgH4NIDKI)

## A sharp bound for which experiment?

If every squared distortion has infinite expectation, subtracting expected distortions is undefined. The authors subtract losses on each observation first. The common quadratic term cancels and a first moment suffices for comparing bounded codebooks (Lemma 5.1, pp. 6, 39–42). Across M candidates the learner minimizes the worst pairwise median-of-means loss difference. A bound on the centered relative loss’s q-th moment by B times excess risk to the power γ yields the sample exponent (q−1)/(q−γ). The proof needs only comparisons to the unknown optimum. The rule itself uses all pairs without needing q, B or γ (Theorem 3.1, pp. 4, 16–19).

The matching lower bound builds a binary packing with rare informative labels. Loss amplitude determines the risk gap, while event probability controls distinguishability. Each hard distribution has finite absolute risks (Appendix C, especially pp. 20–23, 28). The quantization application is a separate upper bound. A centroidal partition gives exact quadratic growth before reassignments. A weighted boundary condition limits how much switching can undo it (pp. 47–51). In a separated symmetric Student-t example the boundary constant falls as O((s/a)^ν) with separation, giving exponent 2(q−1)/q for 1 < q < ν ≤ 2. The dictionary must contain the true centroidal codebook and lie in its local basin (Theorem 6.4, p. 8 and pp. 58–68).

## What changed in discussion?

[NyNN](https://openreview.net/forum?id=poibTlGTMV&noteId=l1k4zRTCFw) asks how to build that dictionary and compute the constants. The authors report an [independent pilot and finite net](https://openreview.net/forum?id=poibTlGTMV&noteId=GlpLAQjDpF), initially assuming a known midpoint, and give [sufficient separation and curvature certificates](https://openreview.net/forum?id=poibTlGTMV&noteId=ho45xK74I6). Their [simulation](https://openreview.net/forum?id=poibTlGTMV&noteId=A6CJ2s7gkA) reports 95th-percentile excess risk 0.0874 versus 0.2797 for empirical risk minimization at n = 8,192 on 45 candidates. Median performance can favor the latter. The [new lower bound](https://openreview.net/forum?id=poibTlGTMV&noteId=Rid2XLCQIc) embeds difficult centroid estimation in a nonparametric class with balanced clusters and an empty separating slab.

[GuLe](https://openreview.net/forum?id=poibTlGTMV&noteId=LITm9IDfsy) points to prior robust k-means and weak-moment results, objects to repetition and asks whether γ can exceed q/2. The [weighted absolute-deviation example](https://openreview.net/forum?id=poibTlGTMV&noteId=ru7ljuuwai) uses a cusp to obtain q/m for q < m < 2. The [authors’ literature and simulation response](https://openreview.net/forum?id=poibTlGTMV&noteId=NXbigtoet5) distinguishes input moments and reports a boundary slope of −1.507 at ν = 1.5. A fitted slope cannot prove minimax sharpness.

[f3sV](https://openreview.net/forum?id=poibTlGTMV&noteId=A1TvwfdzMp) asks what new statistical phenomenon warrants the formulation. The [approximation term](https://openreview.net/forum?id=poibTlGTMV&noteId=4Iy6RIoE1Y), [global bounded-class claim](https://openreview.net/forum?id=poibTlGTMV&noteId=VlAZe3tze3) and [numerical results](https://openreview.net/forum?id=poibTlGTMV&noteId=1wirskPmOb) lead to an instructive [update](https://openreview.net/forum?id=poibTlGTMV&noteId=v6CgZNaPGD). The reviewer accepts the dictionary fix but maintains weak reject. A generic mean-estimation obstruction still leaves the actual Student-t rate open.

The [authors agree](https://openreview.net/forum?id=poibTlGTMV&noteId=qpWBPKkLsz), then report an [asymmetric extension](https://openreview.net/forum?id=poibTlGTMV&noteId=jZJazVXBqQ) and a [faster parametric rate](https://openreview.net/forum?id=poibTlGTMV&noteId=8TwAU9Fd9e) of log(1/δ)/n on a separated known-shape Student-t family. Their [synthesis](https://openreview.net/forum?id=poibTlGTMV&noteId=tQ89p8hUSs) distinguishes the information assumed in the two experiments. The archive ends at Appendix H. The new proofs through Appendix Q and simulations are revision claims. No further reviewer verdict on those final additions is archived. Page 10 discloses AI assistance in editing, literature search and organization.

The [chair](https://openreview.net/forum?id=poibTlGTMV&noteId=Fhmb4SnnWz) emphasizes limited additional insight beyond standard concentration and a fixed point. The transferable question is whether a lower bound preserves the distributional information that makes the advertised application special. Here that question elicited a different claimed optimal exponent.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [NyNN](https://openreview.net/forum?id=poibTlGTMV&noteId=l1k4zRTCFw) | 60 | substantive | Separates the constructed lower bound from squared quantization and asks for computable constants. The subsequent certificates are author reports. |
| [GuLe](https://openreview.net/forum?id=poibTlGTMV&noteId=LITm9IDfsy) | 70 | substantive | Identifies adjacent work and probes the unexplored γ above q/2 regime. The reply disputes how far one cited result relaxes input moments. |
| [f3sV](https://openreview.net/forum?id=poibTlGTMV&noteId=A1TvwfdzMp) | 70 | substantive | Reassesses the revised approximation theorem, credits the fix and isolates the remaining lower-bound mismatch. No update evaluates the late parametric claim. |

<!-- checked pages=1-68 reviews=all discussion=all -->
