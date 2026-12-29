# Quantized One-Step Generative Modeling via Cell-Margin Quantization-Aware Training

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=VseZJ6MGKd#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=VseZJ6MGKd) · [Chair](https://openreview.net/forum?id=VseZJ6MGKd&noteId=loYtIeZt62) · [Accept](https://openreview.net/forum?id=VseZJ6MGKd&noteId=z4kVLBrtI5)

## An accepted paper with two different targets

CM-QAT trains a one-step quantized generator to land in its full-precision teacher’s cell in a frozen feature space. Hierarchical k-means defines a sequence of decisions. The first wrong branch incurs a margin loss even if a later comparison among the teacher’s children looks correct (Eqs. 9–10, p. 6 and Appendix C.1, pp. 16–17). The full recipe also uses histogram, student-margin, log-norm and alignment terms (Eq. 12, p. 7).

The small-error counterexample on p. 13 moves a fixed mass across a nearby boundary. Its cell error stays large while actual transport cost vanishes. This separates *cell fidelity* from distributional fidelity in both directions of interpretation. Proposition 3 also gives a direct displacement bound on feature-space transport. None of these results predicts an FID improvement. Lemma 4’s smooth-flow assumptions generally fail for hard activation quantization, as Appendix C.3 acknowledges.

## What elicited new evidence?

[3RCm](https://openreview.net/forum?id=VseZJ6MGKd&noteId=lYfMTSp6oz) explicitly used AI to analyze the paper and improve understanding, says the concerns were personally formulated, and used the tool to polish them. The strongest question asks what happens to semantic groups underrepresented in constructing the partition. The [authors](https://openreview.net/forum?id=VseZJ6MGKd&noteId=FbbyQQxhMs) keep training pairs fixed and retain roughly 10% of teacher-predicted cats and dogs in the construction set, replacing the rest with other groups. Across three CIFAR-10 W4A8 seeds, FID moves from 24.51 to 24.94. Held-out displacement grows by 0.0113 for affected groups versus 0.0038 elsewhere, with inconsistent differential effects across seeds. This tests partition composition separately from exposure during training.

A [27-run sweep](https://openreview.net/forum?id=VseZJ6MGKd&noteId=ETne2gN0xS) gives mean FIDs of 23.74–25.80. Its default 24.51 differs from Table 1’s 20.48 (p. 8). The additional study uses an Endpoint-QAT initializer and a fixed adaptation budget. The encoder reply describes ImageNet’s normalized 2,048-dimensional ResNet features where Table 3 (p. 20) lists 4,096. [Larger models and video](https://openreview.net/forum?id=VseZJ6MGKd&noteId=fh5IHJ2gRz) remain outside scope. [Promised revisions](https://openreview.net/forum?id=VseZJ6MGKd&noteId=KbRoqQPcQS) are separate from this manuscript.

## What survives excluding the disclosed review?

[3dBq](https://openreview.net/forum?id=VseZJ6MGKd&noteId=qkmJUHrXhI) independently asks for the encoders and points to the central attribution problem. Table 1 mixes distillation from 128 evaluations with quantization. Compare against distillation followed by quantization. Table 2’s native one-step ImageNet teacher offers a cleaner baseline. W4A4 FID falls from 29.07 for Endpoint-QAT to 5.99. Yet p. 18 specifies W4A8 warm starts for extreme settings and Algorithm 4 (p. 21) specifies teacher initialization. Equal starting checkpoints and training steps need verification. High-bit gaps of 0.09 and 0.60 need repeated runs, severe single-scale failures in Fig. 3 need explanation and ImageNet W2A8 failed (p. 9).

[gPDy](https://openreview.net/forum?id=VseZJ6MGKd&noteId=k8bGcrKcau) asks for MeanFlow objectives, guidance, sample counts, comparability to external backbones and RobuQ. The [follow-up](https://openreview.net/forum?id=VseZJ6MGKd&noteId=G5zwaPxu5d) reports partial resolution and holds the rating. Neither archived note format contains the referenced protocol reply. The [chair](https://openreview.net/forum?id=VseZJ6MGKd&noteId=loYtIeZt62) requests clearer controls and component evidence. The [decision is accept](https://openreview.net/forum?id=VseZJ6MGKd&noteId=z4kVLBrtI5). Excluding 3RCm leaves the comparison critique intact but removes the clearest prompt for the composition intervention. Keep the authors’ measurements separately attributable. Page 10 discloses author AI use in implementation, proof writing, drafting and editing, with translation listed as inapplicable.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [3RCm](https://openreview.net/forum?id=VseZJ6MGKd&noteId=lYfMTSp6oz) | 60 | substantive | Explicit AI-assisted analysis and polishing, with personal formulation and review of concerns asserted. Independently testable partition size and composition questions, although the origin of individual ideas cannot be verified. |
| [gPDy](https://openreview.net/forum?id=VseZJ6MGKd&noteId=k8bGcrKcau) | 60 | substantive | Distinguishes the native MeanFlow objective from imported results and updates which protocol concerns remain. The underlying reply is absent from the archive. |
| [3dBq](https://openreview.net/forum?id=VseZJ6MGKd&noteId=qkmJUHrXhI) | 70 | substantive | Cross-checks the warm-start note against Algorithm 4 and separates one-step distillation from compression. Unequal initialization remains a hypothesis pending run provenance. |

<!-- checked pages=1-25 reviews=all discussion=all -->
