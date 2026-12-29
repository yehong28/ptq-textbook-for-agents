# LQ-LoRA | Split each weight between a frozen quantized matrix and a trainable adapter

**Han Guo, Philip Greengard, Eric P. Xing and Yoon Kim.** *LQ-LoRA: Low-rank plus Quantized Matrix Decomposition for Efficient Language Model Finetuning*, ICLR 2024. [Paper](https://openreview.net/pdf?id=xw29VvOMmU) · [Local manuscript text](https://openreview.net/pdf?id=xw29VvOMmU)

[§3.1, Eqs. (1)–(2), p. 3](https://openreview.net/pdf?id=xw29VvOMmU#page=3) ask which part of a pretrained matrix $W$ should be kept in a rank-$r$ adapter when the remainder must fit a low-bit format. LQ-LoRA alternates between fitting $L_1L_2$ to $W-Q$ and quantizing $W-L_1L_2$ to obtain a new $Q$. The low-rank branch thus carries part of the pretrained function before the first training step. [Algorithms 1–4, p. 5](https://openreview.net/pdf?id=xw29VvOMmU#page=5) separate the search for each matrix's format from the final decomposition and subsequent adaptation.

**Execution path.** The [7B sweep](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/scripts/c4_lora.sh#L139-L180) in [HanGuo97/lq-lora at `c2424b3adc27197815da1ac9e1304565168d824d`](https://github.com/HanGuo97/lq-lora/tree/c2424b3adc27197815da1ac9e1304565168d824d) includes the Fisher-weighted setting `llama-2-7b/lpq-64/c4,budget=2.75`. That setting is the running example. The local checkout is `ptq/codebases/git-clones/HanGuo97/lq-lora/c2424b3adc27197815da1ac9e1304565168d824d`.

[scripts/c4_lora.sh, L173–L176](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/scripts/c4_lora.sh#L173-L176) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```bash
    --lora_num_ranks 64 \
    --lora_model_name "llama-2-${size}/lpq-64/${data},budget=${budget}" \
    --lora_dropout 0.0 \
    --lora_config "lora-lpq" &
```

[The training entry point](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L525-L540) loads a causal model, with [no built-in quantizer](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L32-L35) for this run. [The branch guard](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L680-L692) requires an allocation identifier and rejects an additional Hugging Face quantization method.

[run_clm.py, L693–L697](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L693-L697) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
        lora_utils.transform_lora_layers(
            lpq=(model_args.lora_config == "lora-lpq"),
            model=model,
            model_name=model_args.lora_model_name,
            device="cuda")
```

[Adapter setup](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L228-L250) targets the four attention projections and the gate, down and up projections, with default $\alpha=16$. It [configures PEFT](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L260-L293) for causal language modeling with no trainable bias. [The conversion routine](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L350-L380) requests the allocation before modifying any layer. The first four steps below trace how its two offline inputs are produced.

## 1. Accumulate one sensitivity matrix per projection

**Main body.** [§3.3, p. 6](https://openreview.net/pdf?id=xw29VvOMmU#page=6) uses diagonal empirical Fisher information to weight reconstruction errors. Generic C4 data allows reuse of the decomposition across tasks. [Training details, p. 7](https://openreview.net/pdf?id=xw29VvOMmU#page=7) specify 10,000 sequences of length 1,024 for the Fisher estimate.

**Released code.** The [preparation helper](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/experiments/prepare_ilp_and_fisher_data.py#L38-L89) requests C4 with batch size one. It calls `run_clm.main(return_trainer=True)`, which [returns before optimizer training](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L731-L756). [One English training shard](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L310-L325) supplies [concatenated chunks with copied token labels](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L609-L640). [The loader](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L19-L30) gathers the requested batches. [The estimator](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L42-L67) allocates buffers for names containing `_proj.weight`, zeros model gradients for each example and backpropagates its language-model loss.

[models/allocation_utils.py, L70–L79](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L70-L79) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
        for name, param in model.model.layers.named_parameters():
            if LLaMA_LINEAR_PARAMETER_NAME_PATTERN in name:
                if param.grad is None:
                    raise ValueError
                fisher_dict[name].add_(
                    param
                    .grad
                    .detach()
                    .pow(2)
                    .to(dtype=dtype, device=device))
```

**Comparison.** Each entry accumulates the squared gradient of a **sequence loss**. The helper saves a float32 sum. [Appendix A, p. 15](https://openreview.net/pdf?id=xw29VvOMmU#page=15) defines an average. For a common number of samples, this constant changes absolute errors but cancels from the relative weights in exact arithmetic. The table generator and final conversion both reuse the same type of sensitivity matrix.

## 2. Fit the low-rank part of one candidate

**Main body.** [Algorithm 3, p. 5](https://openreview.net/pdf?id=xw29VvOMmU#page=5) needs a reconstruction error and storage cost for every matrix and candidate format. Within one such trial, [§3.1, Eq. (2), p. 3](https://openreview.net/pdf?id=xw29VvOMmU#page=3) starts from $Q=0$. [§3.3, Eq. (4), p. 6](https://openreview.net/pdf?id=xw29VvOMmU#page=6) approximates elementwise weighting with diagonal row and column transformations surrounding a randomized SVD.

**Released code.** [The offline driver](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/experiments/prepare_ilp_and_fisher_data.py#L93-L112) supports both rank-64 and quantization-only tables, each with and without Fisher data. [Ray workers](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L94-L132) collect pretrained weights and match sensitivities by name. [The inner loop](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L158-L177) calls the same decomposition used at final conversion. In that routine `A` is the weight and `W` is the Fisher matrix. [The wrapper](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L117-L141) promotes float16 inputs to float32 and matches the sensitivity's device and dtype.

[models/lq_utils.py, L69–L77](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L69-L77) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    last_error = A.new_tensor(float("inf"))
    Q = torch.zeros_like(A)
    for _ in range(num_iterations):
        if W is None:
            L1, L2 = svd_decomposition(
                A - Q,
                randomized=randomized,
                num_ranks=num_ranks,
                num_oversampling=num_oversampling)
```

The Fisher branch instead calls [weighted factorization on the same residual](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L78-L85). The [default reduction](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/factorizations_utils.py#L32-L50) takes the mean before the square root.

[models/factorizations_utils.py, L55–L59](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/factorizations_utils.py#L55-L59) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    if reduce_before_sqrt is True:
        # (A.shape[0], 1)
        W1 = torch.sqrt(torch.mean(W, dim=1, keepdim=True))
        # (1, A.shape[1])
        W2 = torch.sqrt(torch.mean(W, dim=0, keepdim=True))
```

[Two-sided weighting](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/factorizations_utils.py#L66-L81) multiplies the residual by both broadcast vectors. [Randomized SVD](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/factorizations_utils.py#L15-L22) requests $64+10$ directions. Both factors receive the square root of the singular values before truncation.

[models/factorizations_utils.py, L24–L29](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/factorizations_utils.py#L24-L29) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    S_sqrt = torch.sqrt(S)
    L1 = U * S_sqrt.unsqueeze(dim=0)
    L2 = VT * S_sqrt.unsqueeze(dim=1)
    L1k = L1[:, :num_ranks]
    L2k = L2[:num_ranks, :]
    return L1k, L2k
```

[The inverse rescaling](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/factorizations_utils.py#L92-L98) divides the left factor by the row weights and the right factor by the column weights.

**Comparison.** The implementation makes the order of averaging explicit. Its two-sided transform uses $\sqrt{\mathrm{mean}(F)}$ along each axis. [The alternate branch](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/factorizations_utils.py#L60-L64) averages $\sqrt F$ as described in [Appendix A, p. 15](https://openreview.net/pdf?id=xw29VvOMmU#page=15). These differ whenever sensitivities vary along the reduced dimension. The stopping test still uses the full entrywise Fisher weights.


## 3. Quantize the complementary residual and decide whether to continue

**Main body.** [§3.2, p. 4](https://openreview.net/pdf?id=xw29VvOMmU#page=4) assigns a NormalFloat (NF) code to each residual entry, an integer code to each block's maximum absolute value, and a floating value to each group of maxima. [Algorithm 2, p. 5](https://openreview.net/pdf?id=xw29VvOMmU#page=5) repeats the factorization and quantization until reconstruction error increases or the iteration limit is reached.

**Released code.** [The second half of the loop](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L87-L95) sends $A-L_1L_2$ to [the real blockwise NF implementation](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L21-L39). The five fields in [`QuantConfig`](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils.py#L18-L23) correspond in order to $(b_0,b_1,b_2,B_0,B_1)$ in the paper. [Reshaping](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L445-L459) groups consecutive blocks of $B_0$ elements in sets of $B_1$. The smallest block maximum over the matrix serves as a common offset.

[models/quantization_utils_2.py, L464–L466](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L464-L466) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    offset_0 = scales_0.min()
    scales_0_with_offset = scales_0 - offset_0
    scales_1 = dimwise_absmax(scales_0_with_offset, dim=1)
```

[The group maxima](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L469-L486) are [cast to the requested float format](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L70-L99). The code [quantizes shifted block scales as unsigned integers](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L137-L173), [reconstructs them and adds back the offset](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L201-L225) **before** selecting NF codes. [Normal quantiles](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils.py#L66-L94) provide the levels and [adjacent midpoints](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils.py#L26-L42) the boundaries.

[models/quantization_utils_2.py, L232–L240](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L232-L240) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
        tensor_scaled = tensor / scales
        # `-1` because this function assigns to the right bucket
        qtensor = torch.bucketize(
            tensor_scaled,
            qscheme.boundaries,
            right=False) - 1
        ctensor = PackedQuantizedTensorContainer.from_tensor(
            tensor=qtensor,
            num_bits=num_bits)
```

[The active quantizer](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L560-L589) converts the initial container to version two. It [packs both the NF indices and integer scale codes](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L514-L527) in [32-bit words](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/packbits_utils.py#L226-L227), with [a separate bit-plane layout for three-bit values](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/packbits_utils.py#L294-L322).

[models/lq_utils.py, L91–L103](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L91-L103) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
        A_ = L1 @ L2 + Q
        if W is None:
            error = torch.linalg.norm(A - A_, ord="fro")
        else:
            error = torch.linalg.norm(torch.sqrt(W) * (A - A_), ord="fro")
        # (TODO) return the last outputs, instead of the
        # current outputs since this is slightly worse.
        # print(t, last_error, error, error > last_error)
        if error > last_error:
            break
        last_error = error

    return L1, L2, Q, None
```

**Comparison.** The common offset and use of reconstructed scales affect the chosen bins. [The loop defaults](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L42-L51) allow up to 100 passes. When an error rises, the return retains the newly computed factors and quantized matrix. The implementation explicitly comments on the absence of rollback. The fourth return value is `None`, so the allocation code recomputes its own cost.

## 4. Solve one joint bit allocation

**Main body.** [§3.2, Eq. (3), p. 4](https://openreview.net/pdf?id=xw29VvOMmU#page=4) estimates storage by counting weight codes, integer scales and floating group scales. [The integer program, p. 5](https://openreview.net/pdf?id=xw29VvOMmU#page=5) selects one format per matrix to minimize the sum of squared reconstruction errors subject to a total budget.

**Released code.** [The grid builder](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L134-L165) partitions the configuration list, computes the tables and saves the results.

[models/allocation_utils.py, L134–L139](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L134-L139) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    qconfigs = []
    for b in [2, 3, 4, 8]:
        for b0 in [2, 3, 4, 8]:
            for b1 in ["bf16", "fp16", "fp32"]:
                for B0 in [16, 32, 64]:
                    for B1 in [16, 64, 256]:
```

The source enumerates $4\times4\times3\times3\times3=432$ choices. [Appendix B, Table 5, p. 16](https://openreview.net/pdf?id=xw29VvOMmU#page=16) lists three choices per axis, in line with the main body's $3^5=243$ candidates. The source adds eight bits for each of the first two axes. A precomputed table can carry its own grid.

[models/lq_utils.py, L179–L184](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L179-L184) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
            errors = A - A_
            if W is not None:
                errors = torch.sqrt(W) * errors

            costs[i0, i1] = torch.linalg.norm(errors, ord="fro") ** 2
            weights[i0, i1] = estimate_storage_from_config(A, qconfig=qconfig)
```

[The estimator](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils.py#L255-L273) charges $mn(b_0+b_1/B_0+b_2/(B_0B_1))$ bits for an $m\times n$ weight. In this formula $b_2$ denotes 16 or 32 storage bits. The offset, codebook, metadata, low-rank factors and untargeted layers are outside this estimate.

[The identifier parser](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L208-L240) separates the requested budget from the table key, loads the saved weights and costs and concatenates matching partitions. [The solver setup](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L243-L250) normalizes all errors by a single constant, divides the storage and budget by the same power of two and requests one joint problem. [The backend selector](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L212-L224) passes the literal `grurobi`, which [the implementation recognizes](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L227-L245).

[models/lq_utils.py, L277–L286](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L277-L286) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
        grurobi_model.setObjective(
            coefficients @ x,
            gp.GRB.MINIMIZE)
        grurobi_model.addConstr(
            (A_upperbound @ x) <= budget,
            name="upperbounds")
        grurobi_model.addConstr(
            (A_equality @ x) == 1.,
            name="equalities")
        grurobi_model.optimize()
```

**Comparison.** The [binary variable declarations and 60-second limit](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lq_utils.py#L268-L276) implement the assignment constraints but do not guarantee a certified optimum in that time. [The decoder](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L258-L292) maps selected nonzero entries and the corresponding sensitivities back to PEFT module names. The 2.75 figure is the allowed average over quantized projection weights. It cannot by itself predict the complete checkpoint size.

**Artifact dependency.** [The README](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/README.md#L7-L13) points to external tables and Fisher data and [requests local path updates](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/README.md#L48-L50). [The checked-in mapping](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L169-L180) uses machine-specific paths. The [Fisher path](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/allocation_utils.py#L216-L225) is read from inside the saved table. A copied table alone may therefore still refer to the original filesystem. The exact choices in the distributed tables were not verified.


## 5. Run the selected decomposition again and install the adapter

**Main body.** [Algorithm 1 and §3.2, p. 5](https://openreview.net/pdf?id=xw29VvOMmU#page=5) run the decomposition once more with each assigned configuration. [§3, p. 3](https://openreview.net/pdf?id=xw29VvOMmU#page=3) reserves subsequent adaptation for the low-rank part.

**Released code.** [The module walk](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L382-L417) selects the active adapter's rank, looks up the chosen format and sensitivity and requests two-sided weighting. [Validation](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L514-L532) requires an ordinary, bias-free LoRA linear layer with zero initial B weights. [The no-gradient conversion](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L420-L446) repeats the randomized decomposition. The [replacement helper](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L535-L548) requires the original base weight to be frozen and carries that flag onto the quantized parameter.

[models/lora_utils.py, L468–L470](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L468-L470) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    scale_sqrt = math.sqrt(module.scaling[module.active_adapter])
    module.lora_A[module.active_adapter].weight.copy_(L2 / scale_sqrt)
    module.lora_B[module.active_adapter].weight.copy_(L1 / scale_sqrt)
```

**Comparison.** For PEFT scaling $s$ and zero dropout, the linear map uses $Q+sBA$. Assigning $A=L_2/\sqrt s$ and $B=L_1/\sqrt s$ gives exactly $Q+L_1L_2$ before further training, up to numerical rounding. [The derivation in the source](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L448-L467) explains why the two factors appear in opposite order. Only configuration choices and sensitivities travel from the offline table to this pass. A new randomized SVD need not reproduce the exact trial factors.

## 6. Train through a packed base and save the complete state

**Main body.** [Training details, p. 7](https://openreview.net/pdf?id=xw29VvOMmU#page=7) use half an epoch of one C4 partition at length 1,024 with no LoRA dropout. [§3.2, Implementation, p. 5](https://openreview.net/pdf?id=xw29VvOMmU#page=5) describes just-in-time dequantization through PyTorch dispatch.

**Released code.** [The 7B command](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/scripts/c4_lora.sh#L150-L176) requests bfloat16 training, four sequences per device, 32 gradient accumulation steps and a cosine schedule with learning rate $2\times10^{-5}$. [The trainer](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L731-L771) receives the converted model. The repository delegates the adapter layers to [PEFT](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L12-L18), pinned to [version 0.5.0](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/requirements.txt#L18-L22).

[Dispatch](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/tensor_container_utils.py#L127-L158) handles [selected operations including matrix multiplication and addition](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/tensor_container_utils.py#L17-L30). [Transpose and cast](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/tensor_container_utils.py#L185-L212) update wrapper metadata. The [compiled operation](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/tensor_container_utils.py#L291-L327) reconstructs the packed operand when needed.

[models/tensor_container_utils.py, L354–L360](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/tensor_container_utils.py#L354-L360) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
        container = maybe_class.from_dict(maybe_tensor)
        tensor = container.to_tensor()
        if maybe_transpose is True:
            tensor = tensor.t()
        if maybe_compute_dtype is not None:
            tensor = tensor.to(dtype=maybe_compute_dtype)
        return tensor
```

[Scale decoding](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L367-L399) reconstructs each block scale from its integer code, group maximum and offset.

[models/quantization_utils_2.py, L403–L412](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L403-L412) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
        qtensor = packbits_utils.unpack_integer_tensors_2(
            packed_tensor=self.qtensor_packed,
            num_bits=self.qtensor_num_bits.value,
            shape=self.block_sizes)
        # float32, [*block_sizes]
        tensor = self.qtensor_map[qtensor]
        tensor = tensor * scales
        # float32, [*qtensor_shape]
        tensor = tensor.view(self.qtensor_shape)
        return tensor
```

[The compiled function](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/tensor_container_utils.py#L362-L380) then invokes the requested operation on materialized tensors. This supports packed parameter storage and floating-point algebra. The static path alone gives no measurement of peak temporary allocation or compiler fusion.

[The checkpoint callback](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/experiments/callback_utils.py#L28-L48) writes intermediate step-numbered states. [The final save](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L70-L84) complements the trainer's PEFT output.

[models/lora_utils.py, L79–L83](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L79-L83) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    state_dict = trainer.model.state_dict()
    file_name = os.path.join(
        trainer.args.output_dir,
        "full_model.pth")
    torch.save(state_dict, file_name)
```

**Comparison.** Both branches are needed at inference. Restoring adapters alone on the original floating base would add the learned low-rank approximation to the wrong matrix.

## 7. Separate the compression evaluation from the training sweep

**Main body.** [§4.1, Tables 2–3 and accompanying text, p. 8](https://openreview.net/pdf?id=xw29VvOMmU#page=8) describe a separate compression setting using two C4 partitions and WikiText-2, length 2,048, followed by NF-8 quantization of the low-rank factors.

**Released code.** The [70B example](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/scripts/c4_lora.sh#L226-L263) selects [the larger combined dataset](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_clm.py#L347-L385). [The evaluation commands](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/scripts/c4_lora.sh#L283-L295) point to separately named 7B and 70B checkpoints. [The evaluation entry point](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/run_lm_eval.py#L14-L20) routes them through [model creation](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/experiments/lm_eval_utils.py#L167-L179). [Checkpoint loading](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L87-L136) creates a PEFT wrapper, reads `full_model.pth` onto CUDA and installs quantized weights before loading the state dictionary.

[models/lora_utils.py, L172–L176](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L172-L176) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
            transform_lora_layer_for_loading(
                name=name,
                patch=True,
                module=submodule,
                qweight=state_dict[f"{name}.weight"])
```

**Reload caveat.** [The patch branch](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L498-L509) unconditionally requests a fast-format conversion on this path. Its [type check](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L594-L607) accepts the legacy container only.

[models/quantization_utils_2.py, L597–L600](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L597-L600) · commit `c2424b3adc27197815da1ac9e1304565168d824d`

```python
    if not isinstance(qtensor, tensor_container_utils.QuantizedTensor):
        raise TypeError
    if not isinstance(qtensor._container, NFDoubleQuantizedTensorContainer):
        raise TypeError
```

The [current quantizer](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/quantization_utils_2.py#L560-L589) already returns a version-two container by default. [Detaching the wrapper](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/tensor_container_utils.py#L162-L179) reconstructs the same container type. Consequently the loader as written can reject a fresh version-two checkpoint at this check. This is a source-level compatibility risk. The external artifacts' actual container versions were not inspected.

On a successful load, [the evaluation default](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/experiments/lm_eval_utils.py#L13-L16) enables [a final adapter conversion](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/experiments/lm_eval_utils.py#L85-L112). [The NF-8 routine](https://github.com/HanGuo97/lq-lora/blob/c2424b3adc27197815da1ac9e1304565168d824d/models/lora_utils.py#L551-L585) freezes both adapter weights and replaces them using eight-bit NF codes, eight-bit integer scales, float32 group maxima and block sizes 64 and 256. This additional step accounts for the low-rank storage discussed in Table 2 and is separate from the 7B training command.

**Scope.** This walkthrough traces the released Llama causal-language-model path and the related compression evaluation. The local manuscript is an extracted text copy. No external models, Fisher files or allocation tables were loaded, and no solver, training, reload or benchmark was run.
