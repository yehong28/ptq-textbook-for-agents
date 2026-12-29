# Representation Matters in 2-Bit QAT — Finite Barnes–Wall Representations for Large Language Models

Coverage | Paper: pp. 1–19, all extracted text including references and appendices. No author reply archived despite references to rebuttal in review and chair report | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · N06RTPfhCQ](https://openreview.net/pdf?id=N06RTPfhCQ) · [Accept](https://openreview.net/forum?id=N06RTPfhCQ&noteId=9GYW8q7V6j)

## What makes an initial model trainable?

For data-limited weight-only QAT, this paper separates the discrete model used in the first forward pass from the continuous weights the optimizer can move. [Section 3.1](https://openreview.net/pdf?id=N06RTPfhCQ#page=3) assigns each block of 16 projection weights a 28-bit rank in a finite BW16 constellation and a four-bit gain index. [Appendix A](https://openreview.net/pdf?id=N06RTPfhCQ#page=13) describes deterministic search, rank and recovery without storing every point. [Sections 3.2–3.4](https://openreview.net/pdf?id=N06RTPfhCQ#page=5) compensate each block for errors already introduced elsewhere in its row, fit gains to this finite codec, freeze them and repeat the sequential pass. Use the resulting compensated targets as continuous proxies, with hard projections in the forward pass and identity surrogate gradients.

The cleanest experiment keeps the *entire initial hard model identical*. [Table 12](https://openreview.net/pdf?id=N06RTPfhCQ#page=19) starts both calibrated variants on Qwen3-0.6B at NLL 3.9668. Starting the optimizer at each reconstructed codeword gives 5, 5 and 9 record changes after 100,000 supervised labels, with no measurable NLL gain. Starting at the compensated target gives 358,788–360,260 changes and mean NLL 3.2946. [Appendix D.2](https://openreview.net/pdf?id=N06RTPfhCQ#page=18) counts events, including repeat changes to the same block. [Table 6](https://openreview.net/pdf?id=N06RTPfhCQ#page=16) specifies just seven optimizer updates. This is strong evidence for sensitivity to starting position under a short schedule. It leaves open whether a different learning rate, raw full-precision proxies or other offsets inside each decision cell would work.

## What four readers separated

- [CHCP](https://openreview.net/forum?id=N06RTPfhCQ&noteId=CS0X5mNUJX) credited a deployable fixed-width representation and the equal-label and equal-time controls while finding continuous proxies familiar. The proposed comparison with original weights matters. Unless those weights produce the same hard records, that comparison mixes a changed forward pass with a changed optimizer state. Test both a practical raw-weight start and a separate control with residuals perturbed inside the original cell. CHCP also asked about scale, harder tasks, serving and geometry versus support size. [Table 1](https://openreview.net/pdf?id=N06RTPfhCQ#page=7) gives Product-E8, jointly shaped E8 and BW16 about 83, 182 and 237 million active points under equal payload. Their Qwen3 initial NLLs are 4.9885, 4.6073 and 4.0133. The best two differ by only 0.0396 at 1M labels. Storage parity establishes a representation comparison while geometry remains confounded with support size. CHCP records raising 2 to 3, without isolating a decisive test.
- [m1K8](https://openreview.net/forum?id=N06RTPfhCQ&noteId=3G7huiCKPL) valued the implicit codec but asked for QuIP#/QTIP-style fine-tuning, approximate rounding, higher bit widths, transform details and a scalar-track FP16 reference. One algebraic doubt clears directly. [Eq. 9](https://openreview.net/pdf?id=N06RTPfhCQ#page=4) sums only over j greater than k, so replacing L by L−I leaves every term unchanged. The two reported BW16 NLLs at 100K also use [different holdouts](https://openreview.net/pdf?id=N06RTPfhCQ#page=17), 128 spans for representation and 64 for initialization. Comparing 3.3345 to 3.2946 cannot measure gain calibration. The within-ablation contrast is 3.3057 versus 3.2946.
- [uD19](https://openreview.net/forum?id=N06RTPfhCQ&noteId=yySdlv8EAj) valued matched-time comparisons and asked about dimensionality, independent E8 gain calibration, the compressed inference path, larger-model costs and LC-QAT scheduling. [Tables 7–9](https://openreview.net/pdf?id=N06RTPfhCQ#page=16) give development tuning, source schedule and frozen E8 gains. The precise short-budget adaptation, equivalent fitting effort and cost curve across dimensions remain unclear from those tables.
- [vBtP](https://openreview.net/forum?id=N06RTPfhCQ&noteId=DiiKLTRJMF) found the identical-start experiment and independent reload persuasive. [Table 3](https://openreview.net/pdf?id=N06RTPfhCQ#page=8) starts scalar alternatives at NLL 11.60–14.17 versus 3.63. Rotations, compensation and initialization need matching before assigning this gap to representation alone. The closer lattice comparison uses one seed. The active QAT timer excludes initialization, export and reload. [Tables 4](https://openreview.net/pdf?id=N06RTPfhCQ#page=9) and [13](https://openreview.net/pdf?id=N06RTPfhCQ#page=19) show 4,200 versus 290 seconds at equal labels and a remaining NLL lead of 0.081 over LC-QAT at equal time on seed zero.

## Keep the distinction

[The chair](https://openreview.net/forum?id=N06RTPfhCQ&noteId=w4poKTWyUf) reports added controls, 8B tests and load and inference timings. Their values cannot be recovered from this archive. Crucially, the chair says weights expand to BF16 at load. A two-bit payload, 2.029 realized target bits and 4.610 whole-model bits on Qwen3-1.7B are file-size claims. The strongest reusable lesson is the controlled optimizer-state intervention. For any discretized model, match the initial executable artifact, perturb only the latent state, then measure both early transitions and held-out loss.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [CHCP](https://openreview.net/forum?id=N06RTPfhCQ&noteId=CS0X5mNUJX) | 60 | substantive | Recognizes matched labels and time while distinguishing the exported representation from familiar continuous optimization. |
| [m1K8](https://openreview.net/forum?id=N06RTPfhCQ&noteId=3G7huiCKPL) | 60 | substantive | Asks how approximate rounding and a scalar alternative change the comparison. Later evidence is incomplete. |
| [uD19](https://openreview.net/forum?id=N06RTPfhCQ&noteId=yySdlv8EAj) | 70 | substantive | Identifies independent gain calibration for the competing codebook as well as representation dimension and execution. |
| [vBtP](https://openreview.net/forum?id=N06RTPfhCQ&noteId=DiiKLTRJMF) | 70 | substantive | Singles out identical starting points and independent reload as informative controls for a representation claim. |

<!-- checked pages=1-19 reviews=all discussion=all -->
