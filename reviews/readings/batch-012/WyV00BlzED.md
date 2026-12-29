# Post-Extraction Compression of Pathology Foundation-Model Embeddings — Storage, Fidelity, and Downstream Utility

Coverage | Paper: pp. 1–10, all extracted text including references. Referenced appendices A and B absent from the extraction | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · WyV00BlzED](https://openreview.net/pdf?id=WyV00BlzED) · [Reject](https://openreview.net/forum?id=WyV00BlzED&noteId=tQigrw6m1b)

## How much does preserving a prediction leave out?

The object is a store of frozen patch descriptors used later by multiple consumers. The authors [pp. 1–3](https://openreview.net/pdf?id=WyV00BlzED#page=2) explicitly use existing codecs. They fit each symmetric integer scale on the entire archive, pack two INT4 entries per byte and try a one-bit residual sign per coordinate plus a per-patch FP32 mean absolute residual. That gain minimizes squared error for the sign direction. Worst-case stability instead depends on the largest *patch* error and the downstream network. For gated pooling, [Theorem 1 and Eq. 13, p. 4](https://openreview.net/pdf?id=WyV00BlzED#page=4) bound attention variation via the oscillation of logit perturbations, then compare twice the classifier perturbation bound with each predicted class margin. The formula has no explicit bag length, though a maximum over patches can grow with length.

On CONCH v1.5 at 10×, [§4 and Table 1, pp. 4–6](https://openreview.net/pdf?id=WyV00BlzED#page=6) separate 88 test patients with 167 slides. Mean retrained macro-AUROC changes from 0.8364 to 0.8400. Averaging probabilities *before* scoring yields a different +0.0063 and a patient-bootstrap interval [−0.0005, 0.0164], above the stated −0.01 engineering floor. The zero-shot change with the original ensemble is +0.00044, without that same reported interval. [Figure 2 and §5.4, p. 7](https://openreview.net/pdf?id=WyV00BlzED#page=7) complicate a one-number verdict. Residual signs improve seed-1 attention overlap from 0.9214 to 0.9547 but cost another 15.90 ms of CPU decoding per bag. Plain INT4 retains 99.05% of top-ten neighbors after mean pooling and only 83.15% after max pooling. Other slides from the same patient remain eligible. Attention and neighbor overlap measure fidelity to a reference system.

## How the three objections differ

- [CxAf](https://openreview.net/forum?id=WyV00BlzED&noteId=BIy4WEh0hC) valued patient-level inference and the range of measurements, but wanted a clearer central advance and broader evidence. The useful finding is how different consumers respond to one stored representation. The proof alone offers no tested choice of bit width.
- [DCgV](https://openreview.net/forum?id=WyV00BlzED&noteId=tJD7nqHfdC) found the bound and operational measurements complementary and questioned whether a single encoder, disease cohort and classification pipeline represent other stains, tasks or small target objects. Vary the spatial aggregation or object scale first. The contrast between mean and max supplies a specific reason to expect a difference. A global slide score has limited sensitivity to local errors. Separate disease, stain and encoder changes to learn which one matters.
- [uj35](https://openreview.net/forum?id=WyV00BlzED&noteId=8eYytkm4gS) noticed the pooling reversal and the low effective rank. Fifty components explain 97.9% of sampled variance [Figure 3, p. 8](https://openreview.net/pdf?id=WyV00BlzED#page=8). A matched-file PCA comparison should count coefficients and amortized basis storage, then evaluate on the same consumers. Five sampled bags with ten decode repeats omit load-to-score tails. The reviewer also requested train-only calibration, reuse of the original classifier with a patient-level interval, and the number of slides actually certified. All three are unanswered. [The chair](https://openreview.net/forum?id=WyV00BlzED&noteId=oUcAeIOeza) records no response.

## Two checks worth transferring

Separate a closed archive from an incoming stream. Freeze train-only ranges, count clipped coordinates and measure the worst patch error on each incoming bag. Report certified fraction beside observed flips and split both by bag length. A zero certificate rate would limit practical use of the bound even if every observed prediction were stable.

Reconcile bytes before generalizing the rate. The 8.95× figure is a sampled file ratio. Raw packed INT4 at 768 dimensions is 384 bytes per patch before metadata versus 3,072 FP32 bytes. The separate 11.04× NPZ result spans three scales [p. 5](https://openreview.net/pdf?id=WyV00BlzED#page=5). Demand a payload and container breakdown to explain any excess over eightfold. The ten extracted pages end with references, despite references to Appendices A and B. Their proof details and protocols cannot be checked here.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [CxAf](https://openreview.net/forum?id=WyV00BlzED&noteId=BIy4WEh0hC) | 60 | substantive | Credits the patient-level analysis while asking what advance transfers beyond the experiment. Scope is limited by the missing material. |
| [DCgV](https://openreview.net/forum?id=WyV00BlzED&noteId=tJD7nqHfdC) | 60 | substantive | Connects the bound to deployment while identifying dependence on a single encoder and cohort. No external replication. |
| [uj35](https://openreview.net/forum?id=WyV00BlzED&noteId=8eYytkm4gS) | 70 | substantive | Relates the low effective rank to the reversal under pooling and asks for a matched-size alternative. |

<!-- checked pages=1-10 reviews=all discussion=all -->
