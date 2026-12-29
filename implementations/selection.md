# Which tokens count?

A calibration example can be chosen by its words, represented by a pooled embedding, rounded by a token-specific grid and scored under a label mask. Recording the text alone leaves all four operations ambiguous.

| Source trace | What to keep with the experiment |
|---|---|
| [COLA](traces/COLA.md) | Token IDs, attention mask, pooling rule, selected record and cluster size |
| [ZipCal](traces/ZipCal.md) | Candidate population, concept sets, selection order and domain allocation |
| [Evaluating Quantized LLMs](traces/qllm-eval.md) | Conversion flags, actual replaced modules, per-token scale and integer zero point |
| [Quantization strategy evaluation](traces/quant_eval.md) | Tokenized candidates, active label positions, summed loss and reduction |

## Separate pooling from selection

Two content vectors (1, 0) point along the first axis. If two padded positions contribute (0, 2) each, an unmasked mean is (0.5, 1). Its cosine with the content-only mean is about 0.447. The attention mask alone does not define the pooling denominator. In the [COLA pipeline](traces/COLA.md), a second weighting decision follows clustering. With one representative per cluster, an unweighted average assigns a singleton half the mass when the other cluster has 99 members.

The [ZipCal trace](traces/ZipCal.md) illustrates a separate distinction. Consider concept sets A = {a,b,c,d}, B = {a,b,c} and C = {z}. Summing inverse document frequencies gives 2.5, 1.5 and 1. Static ranking takes A and B. After selecting A, the marginal coverage of B is zero while C adds one. A greedy coverage step takes A and C. Saving only the first choice would make both procedures look identical.

## Separate the grid from the nominal precision

The four-bit per-token path in [qllm-eval](traces/qllm-eval.md) uses a zero point even though the helper name contains `absmax`. For (−1, 0, 1, 14) the range divided by 15 is one, so all four entries survive. A symmetric step of two with ties to even would remove the two unit magnitudes. For (2, 3, 4, 5), the calculated step is 0.2, the clipped zero point is zero and the largest representable value is three. This second input distinguishes the implementation from an asymmetric rule that always expands the interval to include zero.

## Separate the answer from its delimiters

The [multiple-choice implementation](traces/quant_eval.md) assumes a fixed number of tokens at the boundaries of an assistant reply. Changing the tokenization of a newline can add a newline and an end marker to the scored positions even when both arrays have matching lengths.

The final reduction matters independently. Two answer tokens with losses 0.6 and 0.6 have smaller **mean** loss than one token with loss 0.9. Their **sum** is larger. Storing the chosen answer alone loses the distinction. The [arithmetic and source checks](checks/selection.py) cover this reversal and optionally compare the four preprocessing functions and twelve supplied ZipCal summary tables. For work on downstream error, continue with [calibration](calibration.md) and [evaluation](../core/evaluation.md).
