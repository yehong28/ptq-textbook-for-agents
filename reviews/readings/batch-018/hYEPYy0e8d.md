# DepthQuant — Depth Error Propagation for Mixed-Precision Bit Allocation

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix E. The later controls are in the thread | Reviews: 3/3 | Discussion: 22/22 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · hYEPYy0e8d](https://openreview.net/pdf?id=hYEPYy0e8d) · [Accept](https://openreview.net/forum?id=hYEPYy0e8d&noteId=cFtNULBqzQ)

## How far should error be followed?

[Figure 1, p. 2](https://openreview.net/pdf?id=hYEPYy0e8d#page=2) flips signs of initial quantization error channels at near-fixed norm on five samples. Last-layer error varies by nearly a factor of two. This motivates retaining direction. It leaves the best observation depth open.

[Equations 5–9, p. 5](https://openreview.net/pdf?id=hYEPYy0e8d#page=5) use eight random probes on a linearization through the source block and its successor to rank group upgrades by response reduction per bit. The [proof, pp. 12–13](https://openreview.net/pdf?id=hYEPYy0e8d#page=12) gives unbiased energy estimates for a fixed linearization. Neither correct ordering nor accurate nonlinear response follows. [Table 24, p. 20](https://openreview.net/pdf?id=hYEPYy0e8d#page=20) reports marginal-gain rank correlations of 0.979–0.998 yet one top-three overlap of only one. [Table 25, p. 21](https://openreview.net/pdf?id=hYEPYy0e8d#page=21) checks against output divergence on isolated candidates.

[Equation 12, p. 6](https://openreview.net/pdf?id=hYEPYy0e8d#page=6) uses dynamic programming to minimize summed isolated-layer KL costs on frozen paths with capped deviations. The total matches stage one's realized parameter bits, excluding metadata. Stage three fits row ranges inside sequential GPTQ. [Tables 22–23, p. 19](https://openreview.net/pdf?id=hYEPYy0e8d#page=19) audit five maps and six pair settings. These support the surrogate locally. They leave global optimality and transfer from RTN probes to the deployed quantizer open.

## The second question that changed a vote

[gAmd](https://openreview.net/forum?id=hYEPYy0e8d&noteId=MUnrmVNOof) wanted a global competitor, a broader search, shared reconstruction, stronger two-bit baselines and larger models. The [first answer](https://openreview.net/forum?id=hYEPYy0e8d&noteId=IDAz2nsD06) compared final NLL gradients and a longer linearization. The [second](https://openreview.net/forum?id=hYEPYy0e8d&noteId=MpkUEXiNz8) showed a wider window could cost 9.79 versus 2.75 hours with mixed returns. At two bits Qwen3-4B held-out joint KL fell from 1.89148 to 1.78339 after redistribution. The [third](https://openreview.net/forum?id=hYEPYy0e8d&noteId=y95hlJlisF) added MMLU, SFMP, 32B and 70B, and a counterexample to the headline. Uniform SignRoundV2 W2A16 beats DepthQuant's six-task score 61.45 to 57.12 on Qwen3-8B and 63.38 to 57.75 on Qwen2.5-7B. It also wins C4. DepthQuant wins WikiText-2.

The [reviewer held their score](https://openreview.net/forum?id=hYEPYy0e8d&noteId=rCnO6iJe3t). NLL gradients differ from direct output KL. Why would proximity to the endpoint make a prediction worse? The [new test](https://openreview.net/forum?id=hYEPYy0e8d&noteId=An7c5982I2) compared equal-size upgrades against held-out KL ordering. Direct calibration KL wins both late-layer comparisons, loses four earlier ones and costs 28–64 times as much as the short score on timed layers. At layer 8 the cosine between predicted and measured projections falls from 0.852 for the short horizon to 0.027 at full depth. This supports a failure of linearization over distance. It does not explain every difference between direct KL and the proxy. [gAmd raised the score](https://openreview.net/forum?id=hYEPYy0e8d&noteId=lNQoBa3uOY) and [authors acknowledged](https://openreview.net/forum?id=hYEPYy0e8d&noteId=8zIsWeDhrQ).

## Separating components and costs

- [tiEq](https://openreview.net/forum?id=hYEPYy0e8d&noteId=MJVFD5gbf8) noticed that local range refinement drove much of [Table 6, p. 9](https://openreview.net/pdf?id=hYEPYy0e8d#page=9) and requested seed variance. [Three independent reruns](https://openreview.net/forum?id=hYEPYy0e8d&noteId=VG7xJsDcjL) gave 67.72 ± 0.11 on Qwen3-4B at three bits. [Reconstructing all four maps](https://openreview.net/forum?id=hYEPYy0e8d&noteId=zW5A8OZcZp) with identical GPTQ and then giving every map the new range search improves competitors too. DepthQuant's advantage on Qwen3-8B narrows from 1.87 to 1.32 points. The [AWQ swap](https://openreview.net/forum?id=hYEPYy0e8d&noteId=MpkUEXiNz8) leaves 0.79. Maps retain original budgets including AMQ's distinct convention. [tiEq raised the score](https://openreview.net/forum?id=hYEPYy0e8d&noteId=JGlNukxeXt), [acknowledged here](https://openreview.net/forum?id=hYEPYy0e8d&noteId=QCsEcqErZH).
- [TTzJ](https://openreview.net/forum?id=hYEPYy0e8d&noteId=Ozs6nHoZ8I) asked about offline cost, dequantization, scale and activations. [Table 27, p. 22](https://openreview.net/pdf?id=hYEPYy0e8d#page=22) separates a cached run from a 10.4-hour 8B probe. [70B measurements](https://openreview.net/forum?id=hYEPYy0e8d&noteId=i0Dtd3UBih) total about 171 elapsed hours at two bits with four GPUs during candidate evaluation. [Packed inference](https://openreview.net/forum?id=hYEPYy0e8d&noteId=9QZHS2MOLQ) yields 13.71 versus 12.06 tokens/s against GPTQ at essentially equal stored size on one 3090, batch one. Activation quantization is a proposed extension. No reviewer follow-up is archived.

The [authors' summary](https://openreview.net/forum?id=hYEPYy0e8d&noteId=dCK9RTohJU) lists the additions. The [chair](https://openreview.net/forum?id=hYEPYy0e8d&noteId=tHCnDtWzKO) explicitly requires the lost two-bit comparisons and offline cost. Preserve the component that survives shared reconstruction. Correct the blanket win. Whenever the proxy deteriorates with a longer horizon, separately measure approximation error at each endpoint and ranking against held-out decisions.

Additional thread records · [Authors 12](https://openreview.net/forum?id=hYEPYy0e8d&noteId=20SohMXZqm) · [Authors 13](https://openreview.net/forum?id=hYEPYy0e8d&noteId=0djnpIe7YY) · [Authors 14](https://openreview.net/forum?id=hYEPYy0e8d&noteId=Zwpq7V2Hyr) · [Authors 15](https://openreview.net/forum?id=hYEPYy0e8d&noteId=4LWFrMffog) · [Authors 16](https://openreview.net/forum?id=hYEPYy0e8d&noteId=gT4PcLreo4) · [Authors 17](https://openreview.net/forum?id=hYEPYy0e8d&noteId=5p9ey0FI8Y) · [Authors 22](https://openreview.net/forum?id=hYEPYy0e8d&noteId=tTrAZHQhcf) · [Authors 23](https://openreview.net/forum?id=hYEPYy0e8d&noteId=HvSwMbDfsL)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [gAmd](https://openreview.net/forum?id=hYEPYy0e8d&noteId=MUnrmVNOof) | 70 | substantive | Asks for a global competitor under shared reconstruction and updates after the comparison and broader search. |
| [tiEq](https://openreview.net/forum?id=hYEPYy0e8d&noteId=MJVFD5gbf8) | 70 | substantive | Locates the large contribution of local refinement in the ablation and reassesses after the repeated runs. |
| [TTzJ](https://openreview.net/forum?id=hYEPYy0e8d&noteId=Ozs6nHoZ8I) | 60 | substantive | Calls for offline probing and dequantization costs at scale. Limited evidence of independent checks. |

<!-- checked pages=1-22 reviews=all discussion=all -->
