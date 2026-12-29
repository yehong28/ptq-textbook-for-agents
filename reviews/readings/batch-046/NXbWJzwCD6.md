# Mono4DEditor — Text-Driven 4D Scene Editing from Monocular Video via Point-Level Localization of Language-Embedded Gaussians

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix E and the final figure captions. Visual outputs were not independently assessed | Reviews: 4/4 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · NXbWJzwCD6](https://openreview.net/pdf?id=NXbWJzwCD6) · [Reject](https://openreview.net/forum?id=NXbWJzwCD6&noteId=biFyyfhciK)

## What the language layer buys

An image mask picks pixels. Several surfaces can contribute to one pixel, so a loss restricted to those pixels can still change background geometry. The proposed solution attaches compact language features to moving Gaussians and restricts **which parameters can update**. SAM2 crops supply CLIP targets quantized into a 128-entry video codebook. Rasterized eight-dimensional Gaussian features predict index maps by cross-entropy [pp. 4–5](https://openreview.net/pdf?id=NXbWJzwCD6#page=4), [Appendix C](https://openreview.net/pdf?id=NXbWJzwCD6#page=16). Threshold a text match, recover missed primitives by rendering the complement inside the target mask, then correct false positives outside it. The optimizer fits a flow- or scribble-guided video edit with other primitives frozen [Eqs. 8–12](https://openreview.net/pdf?id=NXbWJzwCD6#page=6).

The most discriminating result in [§4.3](https://openreview.net/pdf?id=NXbWJzwCD6#page=9) compares the DAVIS background against the reconstruction ceiling of 31.68 dB. Direct SAM2 masking gives 30.74 and point selection 31.42. The mIoUs of 0.955 and 0.957 concern full-scene and selected renderings against ground truth. [Table 2](https://openreview.net/pdf?id=NXbWJzwCD6#page=10) uses the query mask itself and gives **0.71 both with and without recall refinement** at displayed precision. Precision refinement contributes the clearer gain. Keep those targets and the separate iPhone comparison distinct.

## What moved and what stayed open

- [Lvm5, 6](https://openreview.net/forum?id=NXbWJzwCD6&noteId=ocJLLzYqMT) credits localization, questions representation novelty and monocular scope, requests separate preference dimensions and asks what happens when an edit outgrows the mask. [The answer](https://openreview.net/forum?id=NXbWJzwCD6&noteId=C68BTbjZ3O) concedes the cat-to-bear example retains the original silhouette [Figure 11](https://openreview.net/pdf?id=NXbWJzwCD6#page=22). Prompt fidelity receives 51.72% first choices while background preservation leads only 37.59 to 35.52 [Table 3](https://openreview.net/pdf?id=NXbWJzwCD6#page=17). [The reviewer explicitly maintains support](https://openreview.net/forum?id=NXbWJzwCD6&noteId=PTvQKyIGD7), [acknowledged by the authors](https://openreview.net/forum?id=NXbWJzwCD6&noteId=n8ssMwLm9P). Honest failure disclosure and disaggregated evidence were compatible with a positive vote.
- [QzYn, 4](https://openreview.net/forum?id=NXbWJzwCD6&noteId=rrCeZjN5zb) asks whether existing masks suffice, whether texture improvements come from VACE, and requests harder localization, background metrics and perturbations. [The SAM2 comparison and teapot example](https://openreview.net/forum?id=NXbWJzwCD6&noteId=EmZ87m3Q4E) sharpen the case. A visibility-weighted vote over frames to select primitives remains a stronger cheap alternative to test. [The pose correction response](https://openreview.net/forum?id=NXbWJzwCD6&noteId=lVw1Mhx2Sf) reports mIoU 0.922 to 0.957 and names reconstruction as the first failure. It does not isolate synthetic track noise.
- [1b5t, 4](https://openreview.net/forum?id=NXbWJzwCD6&noteId=gEoB3P7srQ) asks for scene counts, broader baselines, a matched image editor, quantization cost and accuracy, timing, upstream errors and multiview extension. [The first response](https://openreview.net/forum?id=NXbWJzwCD6&noteId=T8XD6k4hcJ) gives nine iPhone edits and seven DAVIS ablations, explains baseline input requirements and adds InstructPix2Pix [Figure 10](https://openreview.net/pdf?id=NXbWJzwCD6#page=21). Dense float32 targets for the hypothetical 100 frames consume 37.5 GiB. That estimate cannot establish the semantic price of quantization. Stream targets or fit a smaller clip and compare query rankings and memory at several codebook sizes. [Multiview fusion](https://openreview.net/forum?id=NXbWJzwCD6&noteId=swRXvxQ14Q) remains prospective.
- [8PKA, 6](https://openreview.net/forum?id=NXbWJzwCD6&noteId=I3X1laMi9i) asks for external model substitutions, failures, runtime and metrics beyond CLIP. [The reply](https://openreview.net/forum?id=NXbWJzwCD6&noteId=M5bpwHjevJ) reports about 70 minutes and 30 GB for editing, excluding reconstruction, with under a minute for rendering. Pose optimization helps in one pipeline. Replacing pose, depth or flow estimators independently would test upstream robustness. The reply gives 31.32 for the pose comparison and 31.42 for the mask comparison. The setting difference needs labeling.

[The general response](https://openreview.net/forum?id=NXbWJzwCD6&noteId=Szx1ORjJAc) and [author recap](https://openreview.net/forum?id=NXbWJzwCD6&noteId=Gth8yA3stE) treat necessity as settled. [The chair](https://openreview.net/forum?id=NXbWJzwCD6&noteId=CG8LS9b3fo) credits the new comparison, retains concerns about incremental novelty and monocular ambiguity and speculates that a negative reviewer might change their score. Only one reviewer returned.

## Transfer

For any selective update method, compare restricting the loss, restricting the parameters, and selecting those parameters with the existing cheap signal. Fix the generating model, input, target strength and optimization budget. A strong result on untouched regions can then be assigned to the selection mechanism even if perceived texture comes from elsewhere.

[Appendix A](https://openreview.net/pdf?id=NXbWJzwCD6#page=15) discloses manuscript writing assistance by LLMs.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Lvm5](https://openreview.net/forum?id=NXbWJzwCD6&noteId=ocJLLzYqMT) | 70 | substantive | Specifies a geometry failure case that the authors reproduce and returns after their response. The favorable follow-up offers little additional analysis. |
| [Reviewer QzYn](https://openreview.net/forum?id=NXbWJzwCD6&noteId=rrCeZjN5zb) | 70 | substantive | Separates the source of texture from the location of updates and proposes lifting masks directly. No independent implementation of that control. |
| [Reviewer 1b5t](https://openreview.net/forum?id=NXbWJzwCD6&noteId=gEoB3P7srQ) | 70 | substantive | Cross-checks case counts and asks for a matched editor and a quantization tradeoff. The multiview question broadens scope. |
| [Reviewer 8PKA](https://openreview.net/forum?id=NXbWJzwCD6&noteId=I3X1laMi9i) | 60 | mixed | Connects dependence on external priors to estimator substitution. The metric request is broad and no reassessment follows. |

<!-- checked pages=1-22 reviews=all discussion=all -->
