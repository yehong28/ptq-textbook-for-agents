# PV-Tuning and the sampling unit

[Malinovskii et al., arXiv 2405.14852v2](https://arxiv.org/pdf/2405.14852v2). The main value for calibration work is the distinction in [Appendix H, pp. 24–25](https://arxiv.org/pdf/2405.14852v2#page=24) between drawing a document then a fixed-length excerpt, and concatenating tokenized documents before dividing the stream into blocks. Document sampling gives short and long eligible documents equal probability. Packing weights each document roughly by its token count, while introducing cross-document boundaries.

The authors report a preprocessing effect as large as **0.15 perplexity** in some cases. Appendix H does not identify a full paired table for that number. [Sections 3.4 and 4.1, p. 7](https://arxiv.org/pdf/2405.14852v2#page=7) say that preprocessing is matched within comparisons and that §4.1 retains the earlier sampling scheme. Appendix H describes packed data as the default unless specified. The optimizer ablation in Table 1 cannot estimate a sampling effect.

## What the released code can and cannot tell us

These are static checks of local Git snapshots. The [AQLM README](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/README.md#L11-L14) records the PV-Tuning integration. The checkouts are later reference implementations. There is no run manifest tying these exact revisions to a paper table.

| Path | Verified behavior |
|---|---|
| [AQLM RedPajama loader, lines 22–40](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/datautils.py#L22-L40) | Repeatedly draws documents uniformly until the tokenized length exceeds the context length. Selects an offset from 0 through length minus context minus 1, inclusive. The final valid offset is excluded. |
| [AQLM training preparation, lines 469–524](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/finetune.py#L469-L524) and [grouping, lines 269–284](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/datautils.py#L269-L284) | Pre-tokenized blocks bypass grouping. Otherwise the path can split long strings, tokenize per example, concatenate within each map batch, create fixed blocks and drop the batch remainder. Worker and batch boundaries can change which tokens survive. |
| [GPTQ WikiText-2, lines 10–30](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py#L10-L30) | Concatenates text before sampling random offsets. Consecutive windows can overlap. |
| [GPTQ C4, lines 54–80](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py#L54-L80) | Chooses a document first. The eligibility test permits exact context length, but the inclusive random upper bound then becomes −1. The same expression omits the last valid offset in longer documents. This is a code edge case, with no evidence that it affected the published runs. |

### A numerical example

Consider two documents with 4 and 8 tokens and a context length of 3. Each row in the table represents a different sampling law. The fractions measure expected token exposure from the short document.

| Sampling rule | Short-document share | Reason |
|---|---:|---|
| Uniform eligible document, then fixed window | 1/2 | Each document contributes one window with equal probability. |
| Uniform over all mathematically valid within-document windows | 1/4 | There are 2 starts in the short document and 6 in the long one. |
| Packed stream cut into four blocks | 1/3 | Four of twelve tokens come from the short document. One block crosses a boundary. |

In general a document of length L contributes max(0, L − W + 1) valid windows at context length W. Weighting by that number differs from weighting by L. A sampler that first chooses a document proportional to L and then a window still underrepresents edge positions within the document. An experiment about token exposure should retain histograms of actual sampled positions and cross-document windows. [The validator](validate.py) enumerates this example and checks the exact-length edge.

## The optimizer ablation

[Table 1, p. 8](https://arxiv.org/pdf/2405.14852v2#page=8) uses LLaMA 2 7B. The [21-row extract](pv_tuning.csv) includes all representations and tuning strategies. Below, accuracy is the mean of five zero-shot tasks. The two rightmost columns are calculated differences in percentage points.

| Representation | Effective bits per weight | Calibration only | STE | Subspace PV | PV with STE | PV minus STE | Adding STE to PV |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPTQ | 2.14 | 29.00 | 50.61 | 52.17 | 51.90 | +1.56 | −0.27 |
| VQ | 1.58 | 43.42 | 52.58 | 53.36 | 55.22 | +0.78 | +1.86 |
| AQLM | 2.01 | 53.20 | 57.04 | 57.81 | 58.19 | +0.77 | +0.38 |

Subspace PV beats straight-through estimation on these three means. Adding STE to PV helps two of the three means. Under GPTQ, the combination improves WikiText-2 perplexity from 8.49 to 8.43 while C4 worsens from 10.78 to 10.82 and accuracy falls 0.27 points. The gain from calibration-only GPTQ to PV is 23.17 points. That includes global recovery and starts from a severely degraded checkpoint.

[Appendix K, pp. 26–27](https://arxiv.org/pdf/2405.14852v2#page=26) describes KL distillation from the original model using the RedPajama billion-token sample. It gives a batch of 2²⁰ tokens, equivalent to 256 full 4,096-token sequences for LLaMA 2 or 128 full 8,192-token sequences for LLaMA 3. This is a **batch size**. The available source pool and the cumulative tokens consumed in optimization are distinct quantities. The P step trains continuous parameters, including unquantized weights in the described implementations. The discrete V step changes the codes. The paper tunes learning rates per method and constrains changes in the subspace updates.

For a clean sampling experiment, freeze the initial encoded checkpoint and vary the recovery sampler first. Then repeat with a different calibration sampler at the initial compression step. Cross the two independently, retain a zero-update checkpoint for each starting point, match optimizer steps and measured tokens, and report the same accuracy and perplexity panel throughout. Track code changes and actual effective storage for each representation.

[Combined comparison and controls](README.md) · [Local arithmetic checks](validate.py)
