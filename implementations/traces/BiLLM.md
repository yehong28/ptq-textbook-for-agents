# BiLLM chooses a mask on scores, then fits signs on weights

If a reimplementation picks the same salient columns and still gets different codes, inspect the input to each search. In the Hessian example the program evaluates partitions on a nonnegative matrix of sensitivities. It applies the resulting masks to signed weights. Only the second operation determines the final reconstructed values.

Static reading at `dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb`. [BiLLM, Algorithms 1–2 and Eq. 14](https://arxiv.org/abs/2402.04291v2)

## Which diagonal enters the score?

The [released LLaMA example](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.sh#L1-L3) specifies the metric explicitly.

```text
python3 run.py meta-llama/Llama-2-7b-hf c4 braq --blocksize 128 --salient_metric hessian --device "cuda:0"
```

Omit the metric and the [parser](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L207-L237) selects magnitude. The LLaMA path sets [length 2,048](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L21-L30) with 128 examples by default. The [first-block capture](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L62-L99) and [replay loop](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L112-L173) move one decoder block at a time. Hooks observe all selected linears together. After conversion the driver replays the block on its incoming states and swaps buffers. The next block sees the errors inherited from its predecessors. With 4,096 hidden coordinates and two bytes per scalar, the two activation buffers alone occupy 4 GiB.

For weights W with m outputs and d inputs, [BRAGPTQ](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L37-L84) flattens the tokens and accumulates twice the Gram matrix divided by the count of examples. It zeros weights in unobserved columns, replaces their zero diagonal entries with one, then adds 1% of the resulting mean diagonal. The same variable H then comes to hold the upper triangular factor U of the damped inverse, with UᵀU equal to that inverse.

[The caller](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L86-L98) supplies a diagonal block of U. The [metric function](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/structure.py#L8-L20) computes S[i,j] = W[i,j]² / U[j,j]². Replacing U[j,j] by the diagonal of the full inverse changes the result. For U with rows [1,2] and [0,1], both diagonal entries equal one, but UᵀU has diagonal [1,5]. Equal weights tie under the code and differ by a factor of 25 if the full inverse diagonal is squared. The factor formulation is important when reconciling the paper's Eq. 3 with its blocked pseudocode.

## What gets two signs?

The [first search](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L28-L54) ranks the columns of S by their absolute column sums and takes the top 50. It evaluates candidate counts **1 through 49**. For each count, it fits two residual orders on both the selected columns and their complement. The score is the ordinary mean squared reconstruction error on S. A strict improvement replaces the current best, so exact ties preserve the earliest candidate.

That call also constrains dimensions. A final block containing 49 columns cannot supply the 50 entries required by top-k. The quantizer's divisibility assertion on the configured group size is insufficient to guarantee this. A reduced numerical test should keep at least 50 input columns per block.

The [second search](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/autosearch.py#L56-L76) sets selected entries to zero before taking 81 empirical quantiles from 10% through 90%. Those zeros participate in the quantiles. It fits the two ordinary groups with one order each and keeps the selected group at two. [Mask construction](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/utils/mask.py#L7-L18) sends equality to the upper ordinary group and explicitly excludes selected columns from both ordinary masks. Even the nonsalient split therefore depends on U. The magnitude branch would have passed the signed weight matrix into the search instead.

## What one residual order means

The [final fit](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L115-L146) uses the current **weights** with orders (1, 1, 2). In [high_order_residual](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/binary.py#L16-L37), each row and mask gets a mean μ over its active residuals and a scale a equal to their mean absolute deviation from μ. The increment is μ + a sign(residual − μ). Empty-mask statistics are replaced by zero. A centered value of exactly zero has sign zero, so an exact serializer needs a convention for representing that tie.

For one selected row slice [−2, 0, 1, 5], μ = 1 and a = 2. The first reconstruction is [−1, −1, 1, 3] with squared error 6. The residual is [−1, 1, 0, 2]. Its mean is 0.5 and its mean absolute deviation is 1. The second reconstruction adds [−0.5, 1.5, −0.5, 1.5] and leaves squared error 1. The calculation differs from applying a zero-centered sign function twice.

## Where compensation stops

The inner loop reads precomputed group reconstructions and collects normalized errors. There is no assignment updating the remaining columns of W1 inside the loop. Only the matrix multiply at [line 146](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L122-L146) changes the columns **after** the block. On an entire projection one block wide, enabling that update cannot change the codes. At two blocks wide, the first block should still agree with the [disabled path](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L100-L113), but the second can change its partitions as well as its signs. Test that boundary before attributing a perplexity delta to GPTQ-style feedback.

## Count the saved representation separately

At a salient fraction of 10% the paper's Eq. 14 assigns 1.1 parameter bits and another 1 + 1/128 flag bits per weight. Together that is 2.1078125 before the remaining format details. [The release](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/bigptq.py#L157-L172) copies dense values back in the original dtype. [Saving](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/run.py#L261-L301) calls save_pretrained on a path ending in .pt. This path does not serialize the masks, signs and fitted offsets into a two-bit kernel format.

The [README](https://github.com/Aaronhuang-778/BiLLM/blob/dc137ebbf62d4b31e8a82ba6bf9e18a51a298dcb/README.md#L20-L38) reports a single 80 GB A100. The paper describes a 7B conversion within half an hour. The [numerical checks](../checks/allocation.py) cover score construction, residual fitting and accounting only. Reproducing the full calibration, three perplexities and packed inference requires separate evidence.

[Compare implementations](../allocation.md) · [Check the arithmetic](../checks/allocation.py)
