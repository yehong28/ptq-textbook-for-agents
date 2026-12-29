# GCP-VQVAE: A Geometry-Complete Language for Protein 3D Structure
Coverage | Paper: archived extracted text pp. 1–21 of 21 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=PZv9h0uZAb) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=PZv9h0uZAb&noteId=SmiIkvTXi3)

## A codec can make excellent use of an uninformative alphabet

The authors aim to preserve orientation and handedness in discrete descriptions of a backbone while discarding global pose. [Sections 3–4](https://openreview.net/pdf?id=PZv9h0uZAb#page=3) connect a pretrained geometric encoder to a Transformer, a 4,096-entry nearest-neighbor bottleneck and a decoder with a rotation head. The training pool contains about 24 million examples. [Equations 4–9](https://openreview.net/pdf?id=PZv9h0uZAb#page=6) combine an angular gradient surrogate, codebook and commitment losses, an orthogonality penalty and three reconstruction terms. The design bundles representation, optimization and decoder capacity. It leaves the marginal value of each open.

[Table 2](https://openreview.net/pdf?id=PZv9h0uZAb#page=7) reports mean RMSD 0.8033 Å and TM-score 0.9747 on 2,261 held-out experimental chains. FoldToken-4 and ESM-3 are far behind at 17.4449 and 18.9335 Å. Those numbers warrant an evaluation audit. FoldToken's evaluation was reimplemented and uses 256 symbols. ESM-3 evaluation was reconstructed from released code and weights. Gaujac has no number on this split and sees a length-filtered subset elsewhere. [Section 3](https://openreview.net/pdf?id=PZv9h0uZAb#page=4) calls the exclusion criterion structural similarity where Table 1 describes sequence identity. CASP16 uses predictions. The general 2,048-residue ceiling differs from [the actual scoring windows](https://openreview.net/pdf?id=PZv9h0uZAb#page=16) of 512 and 1,280. Comparable windows, masks, atom sets and alignment conventions are prerequisites to interpreting the gap.

[Table 4](https://openreview.net/pdf?id=PZv9h0uZAb#page=8) gives 0.5978 Å for 1,314 complete chains and 1.0885 for the other 947. [Figures 8–14](https://openreview.net/pdf?id=PZv9h0uZAb#page=18) show dependencies on length and missingness. The authors trace two extreme examples to their own augmentation or masking, with more missing positions than reported length. The worst example, 19.5731 Å, has zero missing residues. Missingness explains only part of the tail. [A.5](https://openreview.net/pdf?id=PZv9h0uZAb#page=21) estimates 22.9× compression for 512 residues with a pose header against raw float coordinates, an accounting calculation for the payload. A.6 discloses author use of LLMs for copy-editing.

## Four different requests behind the novelty objection

- [t2D4](https://openreview.net/forum?id=PZv9h0uZAb&noteId=e8SLdBP3uA) credits reconstruction and documentation. The reviewer asks what distance and direction losses add over aligned error, why use learned VQ over scalar discretization, how expensive the pair representations are, and where newer comparators and downstream evidence enter. [Algorithm 2](https://openreview.net/pdf?id=PZv9h0uZAb#page=13) makes even the loss comparison hard to reproduce. Its distance calculation groups coordinates differently and uses a cap of 25 where p. 6 describes a 3L-square matrix and 5. Training pair costs alone do not establish serving costs.
- [UGkJ](https://openreview.net/forum?id=PZv9h0uZAb&noteId=zuxUiSepAh) asks about the definition of locality, similarity of examples sharing a code and the encoder ablation. [Page 5](https://openreview.net/pdf?id=PZv9h0uZAb#page=5) describes removing frame information, but gives no paired numbers. The authors do discuss possible uses on pp. 8–9. Their evidence concerns reconstruction.
- [bAXG](https://openreview.net/forum?id=PZv9h0uZAb&noteId=49H8FlUbvj) breaks token quality into utility, sensitivity to nearby inputs, code distinctiveness and balanced use. This is the strongest objection to treating a reconstruction win as evidence for a useful vocabulary. The validation claim of 100% utilization is real, yet even one assignment per rare symbol could meet a coverage criterion. [A.3](https://openreview.net/pdf?id=PZv9h0uZAb#page=15) describes EMA updates and replacement of dead codes. Reconcile that with the gradient losses in Eq. 9 and report counts and effective vocabulary size after replacement. The reviewer also requests DPLM2 and attribution across architecture, losses and codebook.
- [a8Ba](https://openreview.net/forum?id=PZv9h0uZAb&noteId=UaC9Ej9Rkm) sees a practical lossy codec, asks whether its symbols reproduce simple angle clusters, and raises stability to perturbations, benchmark choice and transfer. The description of pristine evaluation overlooks the gap analysis. Natural missingness and controlled changes to the same observation answer different questions.

The [chair](https://openreview.net/forum?id=PZv9h0uZAb&noteId=wrwuh7Uy4S) records no rebuttal and concurs that useful reconstruction leaves breadth and differentiation unresolved.

## Textbook implication

Transfer the distinction to PTQ. At fixed payload compare code usage entropy, collisions between meaningfully different inputs, stability on equivalent inputs and downstream loss. Hold the decoder fixed where possible and include a simple partition control. A low reconstruction error with a powerful contextual decoder is compatible with the decoder supplying much of the useful information. This paper does not determine whether that happened.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [t2D4](https://openreview.net/forum?id=PZv9h0uZAb&noteId=e8SLdBP3uA) | 60 | substantive | Separates extra losses, alternative discretization and cost. Quadratic cost is asserted without a measured breakdown. |
| [UGkJ](https://openreview.net/forum?id=PZv9h0uZAb&noteId=zuxUiSepAh) | 50 | mixed | Asks about code neighborhoods and encoder ablation. Overlooks the paper's discussion of possible uses. |
| [bAXG](https://openreview.net/forum?id=PZv9h0uZAb&noteId=49H8FlUbvj) | 60 | substantive | Maps an external benchmark to four distinct failure modes. Leaves the already reported utilization statistic uninterpreted. |
| [a8Ba](https://openreview.net/forum?id=PZv9h0uZAb&noteId=UaC9Ej9Rkm) | 70 | substantive | Offers a specific angle-clustering account of the codes. The clean-input criticism misses the analysis of missing coordinates. |

<!-- checked pages=1-21 reviews=all discussion=all -->
