# Observation-Aware QIM for Gaussian Splats

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. The chair mentions a rebuttal, but no author replies or follow-ups appear in this archive

[Manuscript](https://openreview.net/pdf?id=bXpH3h8p52#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=bXpH3h8p52) · [Chair](https://openreview.net/forum?id=bXpH3h8p52&noteId=yPKCKvwDkV) · [Reject](https://openreview.net/forum?id=bXpH3h8p52&noteId=rmE9ljlGZy)

## When a fair control answers only half the question

The authors want to distinguish recipient copies of a 3D scene whose geometry stays fixed. They write an identifier into the spherical-harmonic coefficients that determine each primitive’s color at different viewing angles. The same change in coefficient norm can be conspicuous from one camera and imperceptible from another. A matrix built from viewing directions and the contribution of each primitive to the rendered image weights the cost of the write. Solving for the least costly update at a given quantization target is classical. The renderer-specific result is a bound on the combined image change even when primitives overlap and colors are clipped (Theorems 1–2, pp. 3–4, proof p. 11). The bound covers fixed rendering conditions on declared views. It gives no guarantee of invisibility from a new angle or of successful identification.

At approximately equal mean training-view error across fourteen scenes and five keys, exact recovery after eight-bit export rises from 10/70 with a Euclidean or diagonal cost to 70/70 with the proposed metric (Tables 2 and 11, pp. 7, 17). The angular control already reaches 65/70. Weighting by actual contributions makes a clearer difference under coarse rounding, 36/42 versus 9/42 with three keys. Treat scenes as the replication unit. The same scenes recur under different keys.

## Three meanings of matched

[YgXS](https://openreview.net/forum?id=bXpH3h8p52&noteId=U6B36O11Bf) asks whether equalizing held-out distortion would allow the Euclidean baseline a larger margin. The question matters because clean held-out MSE in Table 11 is 5.53 times the Euclidean mean. The common-budget comparison in Table 1 (p. 6) gives similar held-out means but different training errors. The four-scene sweep in Table 10 approximates the requested comparison, with held-out MSE of 3.09 versus 2.83 in units of 10⁻⁸ and 12 versus zero recoveries. A full matched test remains missing. The reviewer also asks about camera availability, multiple recipients and the loose certificate. Even cost depends on scope. The subsecond write follows substantial preprocessing and key setup (Table 17, p. 21).

[N3ZX](https://openreview.net/forum?id=bXpH3h8p52&noteId=V1kfaciM4z) challenges comparisons of an error-corrected identifier with other methods’ bit accuracies. Table 3 (p. 8) does contain raw slot accuracy. It is a different unit from decoded message bits. At four bits the proposed method recovers every identifier despite lower raw accuracy than either baseline. A fair comparison needs the same coding allowance and both endpoints. The requested joint curves of image quality and identification under coordinate changes are also useful.

[w3S1](https://openreview.net/forum?id=bXpH3h8p52&noteId=s00wpd3nPn) asks how much apparent fragility comes from matching geometry. Supplying true correspondence and frame restores perfect raw reading across 96 diagnostics (pp. 17–18). This locates a bottleneck while leaving end-to-end reliability unresolved. In the separate transfer experiment, moving from float32 to float16 coordinates costs nine of 27 successes (Table 13). This reviewer also questions extrapolation to new views, recipient access to camera information and broad claims over other readers.

## What survives

The [chair](https://openreview.net/forum?id=bXpH3h8p52&noteId=yPKCKvwDkV) credits improvements during rebuttal, including registration and collusion analysis. Those exchanges are absent from the archive. The [decision](https://openreview.net/forum?id=bXpH3h8p52&noteId=rmE9ljlGZy) is rejection. The strongest result concerns controlled changes to a distortion metric under a declared camera distribution. For PTQ the analogue is to compare methods twice, once at matched calibration error to test the mechanism and again at matched unseen-input quality to establish practical value.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [N3ZX](https://openreview.net/forum?id=bXpH3h8p52&noteId=V1kfaciM4z) | 60 | mixed | Identifies a mismatch between identifier and bit accuracy. A raw slot measure is already available, limiting the objection. |
| [YgXS](https://openreview.net/forum?id=bXpH3h8p52&noteId=U6B36O11Bf) | 70 | substantive | Recognizes that matching held-out distortion could let a competing method change its margin. A concrete alternative explanation. |
| [w3S1](https://openreview.net/forum?id=bXpH3h8p52&noteId=s00wpd3nPn) | 70 | substantive | Separates correspondence and frame errors from intrinsic reading failure using the alignment controls. |

<!-- checked pages=1-22 reviews=all discussion=all -->
