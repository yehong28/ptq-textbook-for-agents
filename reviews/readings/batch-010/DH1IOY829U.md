# Rank Trajectories for Adversarial Robustness via Quantized Tensor Train

Coverage | Paper: pp. 1–16, all extracted text including references and proof appendix | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · DH1IOY829U](https://openreview.net/pdf?id=DH1IOY829U) · [Reject](https://openreview.net/forum?id=DH1IOY829U&noteId=zikeEyvIfr)

## Did the discovery enter the deployed method?

Here “quantized” means reshaping the binary coordinates of image pixels into coarse-to-fine tensor modes. There is no low-bit model conversion. [Sections 3–4, pp. 3–5](https://openreview.net/pdf?id=DH1IOY829U#page=3) reconstruct images at successively greater tensor-train ranks and record the last class change and how the final confidence margin compares with the largest reconstructed margin. The authors calibrate the maximum of two percentiles on clean images. The exact-rank theorem concerns continuously sampled directions. It cannot establish an effective-rank difference in real examples. [Tables 9–10, p. 16](https://openreview.net/pdf?id=DH1IOY829U#page=16) measure spectra of perturbations in isolation, while only a perturbed image is available to the detector.

That gap motivates a real behavioral test. [Figure 2, p. 7](https://openreview.net/pdf?id=DH1IOY829U#page=7) shows correct predictions at rank 8 on 57.8% of selected CIFAR-10 adversarial examples and zero by rank 24. [Appendix B, p. 15](https://openreview.net/pdf?id=DH1IOY829U#page=15) selects correctly classified originals and successful attacks. The two endpoint accuracies therefore follow by selection. The informative observation is where the change occurs. [Tables 2–3, p. 8](https://openreview.net/pdf?id=DH1IOY829U#page=8) show combined AUCs of 0.813 and 0.889 when one statistic at a time is challenged, falling to 0.245 under joint adaptation. The 2,000-image repeat gives 0.254 with a bootstrap interval of 0.231–0.278.

The certified system uses a separate singular-value shrinkage filter. [Section 5, pp. 5–6](https://openreview.net/pdf?id=DH1IOY829U#page=5) and [Appendix A, pp. 12–14](https://openreview.net/pdf?id=DH1IOY829U#page=13) establish a distance bound and show a single sweep computes the stated operation. Smoothing needs measurability. Its predictions never use the trajectory statistics. [Table 4, p. 9](https://openreview.net/pdf?id=DH1IOY829U#page=9) reports average certified radius rising from 0.349 to 0.491 at noise level 0.5 on CIFAR-10, but only 0.400 to 0.402 at 0.25. The filter has no trained parameters. [Appendix B, pp. 14–15](https://openreview.net/pdf?id=DH1IOY829U#page=15) describes 30 epochs of additional classifier adaptation for the filtered system. Equivalent continuation on plain smoothing is not specified.

## Where the reviewers differed

- [ZFmZ](https://openreview.net/forum?id=DH1IOY829U&noteId=D3Zd2zIovF) valued the trajectories above the familiar spectral contrast. The novel observation is absent from the proposed defense. They called for matched fine-tuning, competing learned and fixed denoisers including wavelets or JPEG, broader certified baselines and a reason to emphasize nonexpansiveness when certification does not require it.
- [RwKr](https://openreview.net/forum?id=DH1IOY829U&noteId=UgxUsZxMdr) wanted an explicit hypothesis, a small tensorization example, clearer notation and metric direction, and an explanation of which settings justify inference costs given competitive detectors. The apparent choice of five versus eight levels follows directly from widths of 32 and 256 under the prescribed reshape. Ordering and rank-grid sensitivity remain separate questions. A radius improvement needs a deployment interpretation and timings across repeated smoothing samples.
- [rLUE](https://openreview.net/forum?id=DH1IOY829U&noteId=8VxLnToxjl) credited honest evaluation under adaptation and explicitly made a more favorable judgment conditional on a comparison with another denoising-based certified system. Plain smoothing is already present in Table 4. A competing denoiser would identify the specific value of this filter.

[The chair](https://openreview.net/forum?id=DH1IOY829U&noteId=hoit3cxzY9) reports one score increase and says most of the original gain disappeared under matched evaluation. No rebuttal or follow-up is archived here, so the matched numbers, changed conditions and reviewer identity cannot be recovered from these notes. The chair agreed with ZFmZ about the disconnect.

## What travels to PTQ

Trace the paper’s most interesting measurement to the exact decision it changes. If it changes none, assess it as a diagnostic. For a compression method built around such a diagnostic, keep the recovery schedule fixed and substitute a simpler decision rule. Report the value of measuring the signal separately from the value of additional training. A diagnostic can deserve further study even when the engineering result shrinks.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ZFmZ](https://openreview.net/forum?id=DH1IOY829U&noteId=D3Zd2zIovF) | 70 | substantive | Finds the novel trajectory measurement absent from the proposed procedure and asks for matched training. |
| [RwKr](https://openreview.net/forum?id=DH1IOY829U&noteId=UgxUsZxMdr) | 60 | mixed | Asks which settings justify the added inference cost. Other concerns mainly address notation and explanation. |
| [rLUE](https://openreview.net/forum?id=DH1IOY829U&noteId=8VxLnToxjl) | 60 | substantive | Credits the adaptive evaluation and specifies the alternative comparison that would change the judgment. No subsequent test visible. |

<!-- checked pages=1-16 reviews=all discussion=all -->
