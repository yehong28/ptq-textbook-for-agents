# OAPC | The control for a useful signal differs from the control for a useful method

[Submission](https://openreview.net/pdf?id=DVoL8ayhwA#page=1) · [Rejected](https://openreview.net/forum?id=DVoL8ayhwA&noteId=PLqnRWRyS8) · 21 extracted pages, three reviews, chair and decision. The chair mentions new experiments without archived responses. No code or separate figure inspection.

This is spatial quantization of frozen features, adjacent to model compression. The authors explicitly build a diagnostic. Optimize N continuous centers per image for 200 steps, using attraction weighted by the L2 norm of each feature plus short-range repulsion. Evaluate with hard nearest-center pooling and expand region means to reconstruct the map [pp. 4–5](https://openreview.net/pdf?id=DVoL8ayhwA#page=4). A score based on the norm can change under a constant channel offset even when every reconstructed residual stays the same at fixed assignments. That observation already rules out interpreting raw magnitude as uniquely dictated by the reconstruction loss.

## Four controls, four decisions

1. **Is the reference bad?** A 4 × 8 grid makes free placement look useful on three representations. Transposing to 8 × 4 cuts the fixed-grid error by 1.77% and 1.65% on two of them. The favorable orientation [Table 6](https://openreview.net/pdf?id=DVoL8ayhwA#page=14) was chosen across this same sample, so this measures sensitivity. Synthetic gains also vary with the exact budget. Correcting boundary sticking changes where centers go without yielding a general advantage [Table 8](https://openreview.net/pdf?id=DVoL8ayhwA#page=15).
2. **Does the statistic carry information?** Swap only the density fed to the same projected optimizer with matched initialization. Raw magnitude improves mean relative reconstruction error in 23 of 24 settings, with 20 passing the reported Holm adjustment [Table 16](https://openreview.net/pdf?id=DVoL8ayhwA#page=19). The three seed IDs support only a limited sensitivity check.
3. **Is changing the input useful given a better solver?** Compare with one cached, image-independent Lloyd layout. Only one of 24 point estimates favors projected OAPC, by .02%, with an interval crossing zero. Yet [Table 14](https://openreview.net/pdf?id=DVoL8ayhwA#page=18) shows weighted spatial k-means ahead of uniform Lloyd at every listed budget on ResNet and ViT, behind on all ConvNeXt rows. This weakens any general dismissal of the signal. Match starts, restarts and stopping rules before comparing solvers. On the 30 timed images the forward-clamped optimizer takes median 893.15 ms against 4.20 for the reusable layout.
4. **What does the task reward?** [Hotspot overlap](https://openreview.net/pdf?id=DVoL8ayhwA#page=17) on ConvNeXt moves from 8.0% to 42.1% after standardization. The [mask test](https://openreview.net/pdf?id=DVoL8ayhwA#page=21) moves from a resolved −.0067 micro-IoU deficit relative to uniform Lloyd to an unresolved +.0007. Feeding ground truth into routing helps on both backbones. That supplies a positive control and leaks label geometry. Separately trained broadcast decoders can exploit this structure. Check a constant feature field under the same mask-derived partition and tell the decoder only what the proposed pipeline would actually expose.

## Where the reviewers disagree

[CRrY](https://openreview.net/forum?id=DVoL8ayhwA&noteId=IBWBOdYHxt) sees broad value in breaking the fixed-grid confound but questions local minima and feature depth. The hotspot study already covers three ResNet stages, while the actual decoder experiment uses just one per backbone. [NwEk](https://openreview.net/forum?id=DVoL8ayhwA&noteId=JC6QWzWYNE) asks whether a local convolution favors uniform coverage. Test the same tokens through a position-aware token readout with comparable capacity. The paper's 28 × 28 maps have hundreds of channels, and latency limits deployment without defeating the stated diagnostic purpose. [yiHf](https://openreview.net/forum?id=DVoL8ayhwA&noteId=LH4n14Cdmd) asks whose current decision rests on the tested assumption. The [chair](https://openreview.net/forum?id=DVoL8ayhwA&noteId=fVu30sq9ME) shares that concern and objects to the vocabulary. The strongest response would identify a widely used rule and show when one should switch it off.

**Transfer to PTQ.** A new sensitivity score can improve a weak allocator and still lose to a fixed feasible schedule. Run both tests. Then put the new score in the strongest solver and predict where the sign reverses. Count independent model families separately from several budgets on the same inputs.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [yiHf](https://openreview.net/forum?id=DVoL8ayhwA&noteId=LH4n14Cdmd) | 60 | substantive | Connects opposite comparisons to solver limitations and asks which practice would change. The paper itself states both comparisons and no follow-up is visible. |
| [NwEk](https://openreview.net/forum?id=DVoL8ayhwA&noteId=JC6QWzWYNE) | 60 | mixed | Points to the decoder's spatial bias. A linear probe would change more than locality, and the stated dimensions are inaccurate. No process evidence. |
| [CRrY](https://openreview.net/forum?id=DVoL8ayhwA&noteId=IBWBOdYHxt) | 60 | substantive | Distinguishes representational failure from poor local optimization and proposes deeper features. Understates the existing cross-depth diagnostic. No later reassessment is available. |

<!-- checked pages=1-21 reviews=all discussion=all -->
