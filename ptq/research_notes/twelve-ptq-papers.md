# Twelve PTQ papers and what I take from them

These summaries use the existing reader notes. Page and table references follow those notes. The interpretations are mine.

## GPTQ

Suppose a weight lands between two grid points. Rounding it changes the output, but the remaining weights still have some freedom to compensate. GPTQ uses calibration activations to estimate which combinations of weight changes produce similar output changes. It rounds weights in sequence and adjusts the unrounded weights after each decision. Algorithm 1 on page 5 also makes a practical concession: it groups work so that large matrix operations can replace many small memory updates. My take is that this is why GPTQ remains an informative baseline. A new method has to explain which error it captures beyond local reconstruction, or which part of the same job it does more cheaply. [GPTQ reader note](../papers/GPTQ.md)

## AWQ

AWQ’s clearest experiment costs almost nothing to understand. On OPT-6.7B, three-bit round-to-nearest gives perplexity 23.54. Keeping 1% of channels in high precision gives 11.39 when channels are selected by activation magnitude and 22.37 when selected by weight magnitude. Full precision gives 10.86. The selection rule matters enormously in this example. The deployed algorithm uses that observation to choose channel scales, so the table is a diagnostic experiment rather than a benchmark of the final implementation. I’d teach that distinction explicitly. It explains how an apparently compelling mixed-precision result motivated a method that can still use a uniform low-bit kernel. [AWQ, Table 1, p. 4](../papers/AWQ.md)

## SmoothQuant

SmoothQuant starts with an inconvenient implementation detail. Giving every input channel its own activation scale helps accuracy, but putting those scales inside the reduction dimension complicates integer matrix multiplication. The paper moves some of the range variation into the weights before inference. Multiplying a weight channel by a scale and dividing the corresponding activation channel by the same scale preserves the full-precision computation. Quantization then sees a different distribution on each side. The parameter controlling the transfer matters because an excessively enlarged weight channel can create its own rounding problem. I’d introduce the kernel constraint before the algebra. Otherwise the reader has little reason to care which side gets the scale. [SmoothQuant, Fig. 3 and Eq. 2, p. 3](../papers/SmoothQuant.md)

## RPTQ

Two channels can each occupy a narrow interval while the union of their intervals is wide. A shared quantizer then spends levels on values neither channel visits. RPTQ groups channels with compatible ranges and arranges the computation around those groups. This offers a different diagnosis of poor activation quantization from the familiar story about a few giant values. The distinction is experimentally useful: a histogram pooled over the whole layer can conceal exactly the structure RPTQ exploits. I would treat its calibration-size claim cautiously. The reader note flags tension between the main discussion and the appendix over which sample counts were actually tested. [RPTQ, Fig. 1, p. 2, and App. A.5](../papers/RPTQ.md)

## Outliers and Calibration Sets Have Diminishing Effect

Paglieri and colleagues report that replacing RedPajama calibration with nonsensical inputs damages four-bit GPTQ on OPT-6.7B substantially more than on the other models they test. The comparison changes again under SmoothQuant W8A8. The useful question is how much a particular model and quantizer depend on the statistics those inputs estimate. Even a deliberately poor calibration set can be adequate for an insensitive statistic. The reader had captions and author descriptions for these plots, so I would cite the reported direction and leave the size of the effect open until someone inspects the bars. [Calibration study, §4.1 and Figs. 1–2, p. 4](../papers/CalibrationOutliers.md)

## FragCal

FragCal asks what happens when calibration documents are selected using evidence about which task families lose accuracy. At two bits, SignRound V2 gains 1.83 percentage points in mean ten-task accuracy across six models. The baseline matters. On the same two-bit panel, all twelve GPTQ and AWQ model–method combinations fall below the paper’s functional threshold. A weak response to better data near that floor has a different interpretation from a weak response in a usable model. My takeaway is to report both comparisons: hold precision fixed to understand deployment choices, then compare functioning baselines to understand the mechanism. They answer different research questions. [FragCal, pp. 4–5 and Table 18, p. 18](../papers/FragCal.md)

## AQLM

AQLM gives a group of weights a representation assembled from learned codebook entries. This gives the model a richer set of possible reconstructions, but the codebooks themselves occupy memory. The reported average for one family of configurations moves from 2.07 bits on the 70B model to 2.29 bits on the 7B model. That difference matters when comparing techniques advertised at roughly two bits. A method can look better on a larger model partly because its fixed representation costs are spread across more weights. I’d want any comparison to publish the checkpoint bytes alongside perplexity, especially when the claimed gain comes from a fraction of a bit. [AQLM, §4.4, p. 9 and Table 9, p. 16](../papers/AQLM.md)

## GuidedQuant

GuidedQuant gives local reconstruction errors different importance according to their relationship to the model’s end loss. Its headline table shows how much the starting quantizer matters. On Llama-2-7B with the 4K WikiText evaluation, adding guidance takes the reported LNQ perplexity from 23.31 to 8.83. Adding it to QTIP takes perplexity from 6.82 to 6.11. Both improve, but the first comparison begins with far more recoverable loss. I’d resist attaching a single expected gain to gradient guidance. The more interesting question is which directions a given baseline systematically undervalues and whether the guidance identifies those directions consistently. [GuidedQuant, Table 1, p. 1](../papers/GuidedQuant.md)

## First-Order Error Matters

The paper revisits what happens to still-unquantized weights after earlier rounding decisions have already displaced them from their initial values. The reader’s derivation highlights a revealing endpoint: at one setting of the interpolation parameter, the correction restores the remaining latent weights to their full-precision values and effectively undoes earlier compensation. This makes the interpolation itself interesting. A cheap follow-up would hold the quantization order and calibration set fixed, sweep the interpolation strength, and record both immediate reconstruction loss and final perplexity. That would show whether a local improvement persists through the remaining rounding decisions. [First-Order Error Matters, Algorithm 1, p. 3 and Table 6](../papers/FirstOrderError.md)

## ResQ

ResQ spends extra bits on a subspace of the activations. It estimates that subspace with principal components, keeps its coefficients at higher precision, and rotates within the resulting subspaces. This is appealing when an important direction cuts across several original channels. But two interventions arrive together: the representation changes and some coefficients receive more bits. The note’s reading of Table 4 suggests that the gain specifically attributable to PCA is often small at four bits. I’d use that ablation to frame the paper. The system-level result can be valuable even when the most mathematically distinctive design choice explains only part of it. [ResQ, Eq. 5, p. 4 and Table 4](../papers/ResQ.md)

## KIVI

Keys and values sit beside each other in the cache, but the attention calculation uses them differently. Key errors alter the scores that determine where attention goes. Value errors alter what is retrieved after those scores are set. KIVI uses per-channel quantization for keys and per-token quantization for values. A particularly useful observation in the note is that per-channel value quantization can look slightly better under raw reconstruction error while per-token quantization better preserves the attention output. I would use this as a worked example whenever choosing a proxy metric: even the winning axis can reverse when the measurement moves one operation downstream. [KIVI, §3.2, pp. 4–5 and Table 2](../papers/KIVI.md)

## “Give Me BF16 or Give Me Death?”

This evaluation makes a strong case for keeping workload details attached to every ranking. In its W4A16 comparison, AWQ leads GPTQ slightly on the academic aggregate at both reported model sizes, while GPTQ leads on the real-world aggregate. The serving measurements add another dependency: the speedup over BF16 varies with accelerator, model size, and precision. A speed figure stripped of those conditions cannot tell a deployment team what to expect. My practical reading is to choose a quantizer using the tasks that matter, then time that checkpoint on the hardware and request pattern that will actually serve it. [Evaluation, Table 1, p. 4 and Table 6, p. 8](../papers/BF16Tradeoffs.md)
