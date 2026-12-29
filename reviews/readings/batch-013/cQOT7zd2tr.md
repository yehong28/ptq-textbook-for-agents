# Foundation Neural-Network Quantum States for Molecular Potential Energy Surfaces in Second Quantization

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=cQOT7zd2tr#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=cQOT7zd2tr) · [Chair](https://openreview.net/forum?id=cQOT7zd2tr&noteId=KgySf4a1cm) · [Reject](https://openreview.net/forum?id=cQOT7zd2tr&noteId=j036SEuX1E)

## What if the apparent learning problem is an inconsistent coordinate system?

Here second quantization means representing electron states by orbital occupations. This is a corpus match outside numerical PTQ. The useful analogy is comparing representations across settings where the same index may acquire a different meaning.

Along a molecular path, an independent orbital solver can change signs or swap the order of orbitals at crossings. Physically nearby states can therefore have very different coefficients in the chosen representation. The authors match orbitals by overlap within compatible classes, align signs, and transform the integrals consistently. A conditional autoregressive network learns amplitudes and a second network predicts phases. One model per system trains by energy minimization at sparse anchors. New geometries require orbital preparation and sampling but no parameter updates (pp. 3–5, 14–15). Chemical accuracy means agreement within 1.6 millihartree of the reference in the same finite orbital space.

The decisive comparison uses three paired nitrogen runs (Fig. 3, p. 7 and Table 6, p. 18). Matching architecture and optimization, mean absolute error on 36 intervening queries falls from 33.609–36.806 to 0.049–0.085 millihartree. Some of the worst unaligned errors coincide with ordering changes. On carbon monoxide, differences among conditioning architectures are comparable to seed variation. The alignment intervention carries the evidence. Separate predictions of dipoles, quadrupoles and occupations without property labels support reuse beyond fitting a scalar energy curve.

## What the comparisons leave open

[CXoa](https://openreview.net/forum?id=cQOT7zd2tr&noteId=EwptGv4jz4) asks what exceeds existing geometry conditioning and whether the speedup survives a strong sequential baseline. The [authors](https://openreview.net/forum?id=cQOT7zd2tr&noteId=8VyHoi96gR) acknowledge prior matching methods and emphasize preserving the meaning of coefficients in a shared occupation model. Table 7 (p. 19) gives 1.612 versus 0.664 GPU-hours for frozen evaluation including training versus sequential warm starts at 41 points. At 161 points the ranking flips, 1.644 versus 1.948. The reply reports just 6.91 seconds for CPU preparation there. These are fixed schedules, separate from the main accuracy checkpoints. The 986-fold figure compares marginal query cost with independent retraining.

[pdZ5](https://openreview.net/forum?id=cQOT7zd2tr&noteId=KpT1RcDgLK) requests eigenvector continuation and frozen predictions away from training paths. The [reply](https://openreview.net/forum?id=cQOT7zd2tr&noteId=UJSGFI1M0k) reports rapid enumerated queries on small systems, considerable preparation and sampled overlap instability on a larger system. CPU task-hours and GPU-hours need an explicit exchange rate to establish a winner. Six radial perturbations of the original angle-trained H₄ model stay within tolerance. A separate model trained on single-axis distortions also handles combined perturbations.

[6XTF](https://openreview.net/forum?id=cQOT7zd2tr&noteId=m7R0cyjIrZ) asks for harder geometries and larger spaces. The [reply](https://openreview.net/forum?id=cQOT7zd2tr&noteId=YWWa0fJics) reports successful tests on lithium selenide and longer nitrogen and carbon monoxide scans. The longer scans use additional anchors. They test extended training coverage, leaving extrapolation of the old checkpoints unresolved.

## What survives

The [chair](https://openreview.net/forum?id=cQOT7zd2tr&noteId=KgySf4a1cm) cites only small one-dimensional tests despite the [reported additions](https://openreview.net/forum?id=cQOT7zd2tr&noteId=oAj1tGm80e), whose revised appendices are absent here. The [rejection](https://openreview.net/forum?id=cQOT7zd2tr&noteId=j036SEuX1E) leaves a strong within-method result and an unresolved comparison against alternative methods. In a transfer study, first stabilize coordinate conventions, then compare against a competing representation at equal target error over the expected number of queries.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [CXoa](https://openreview.net/forum?id=cQOT7zd2tr&noteId=EwptGv4jz4) | 60 | substantive | Separates the prior conditioning idea from a strong sequential comparison. No independent run. |
| [pdZ5](https://openreview.net/forum?id=cQOT7zd2tr&noteId=KpT1RcDgLK) | 70 | substantive | Identifies a specific continuation alternative and tests the scope of frozen predictions away from training paths. |
| [6XTF](https://openreview.net/forum?id=cQOT7zd2tr&noteId=m7R0cyjIrZ) | 50 | substantive | Harder geometries and larger spaces are useful scope tests but provide limited evidence about the reviewer's process. |

<!-- checked pages=1-20 reviews=all discussion=all -->
