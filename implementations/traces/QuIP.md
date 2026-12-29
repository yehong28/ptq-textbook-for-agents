# QuIP and the coordinate system of the loss

Local revision `ac92cfc7a22f6100009e2caf53bb72257d3f3184` · [Paper, Algorithms 1–3 and assumptions](https://arxiv.org/abs/2307.13304v2)

The mathematical comparison uses the earlier notes from an unversioned HTML reading. The versioned paper link is for reference. No local manuscript was available to recheck the version or appendix here.

**Can the returned proxy be compared directly with output replay?** Only when the weight residual and the input second moment refer to the same coordinates and regularization. The OPT implementation of LDLQ changes both bases and restores them around rounding. Its final error calculation mixes the two. Keep the original weight, undamped second moment and held-out inputs before tracing the routine.

## Resolve the actual experiment

Instantiate the [README recipe](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/README.md#L17-L42) as `python opt.py facebook/opt-125m c4 --wbits 2 --quant ldlq --incoh_processing`. This selects original QuIP with scalar rounding. The separate QuIP# lattice and kernels do not enter this path. [The OPT parser](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L498-L554) defaults to 128 samples, 1% relative damping, zero extra passes and `--pre_proj_extra 0`. [The convenience switch](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L590-L619) enables rescaling, projection, GPTQ Hessian preparation and quantizer b. It assigns `args.proj_extra = 1`, but [the caller](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L150-L165) reads `args.pre_proj_extra`. Consequently this command uses mode zero. Set `--pre_proj_extra 1` explicitly to select the shared-factor version. Also note that `--groupsize` is forwarded only to GPTQ here.

[The C4 loader](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/datautils.py#L59-L90) samples one window per chosen document from the first training shard using Python's random generator. That seed alone cannot reproduce both the SciPy random orthogonal draws and Torch permutations used for projection. Save the factors or seed those generators independently when comparing rounding methods.

[Capture](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L30-L88) stores one hidden tensor per example and allocates a second buffer for replay. For 128 × 2,048 × 768 FP16 states the pair occupies 768 MiB. [The block loop](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L117-L181) constructs a Balance object per selected linear, hooks them together, collects statistics and rounds one projection at a time. A second replay uses the resulting weights to feed the next block. Thus within-block statistics reflect the unmodified current block on a previously quantized prefix. [QuantMethod](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L84-L123) flattens sequence positions, multiplies in FP64 and divides the sum of outer products by sequence count before casting to FP32. Divide by the window length again for a per-token metric on equal-length windows.

## Carry both halves of the transformation

For `W[m,d]`, let H be the collected input moment. Ignoring casts and numerical floors, the [rescaling stage](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L139-L156) does the following.

```text
A = H / max(abs(H))
D[j,j] = (A[j,j] / sum_i W[i,j]²)^(1/4)
W₁ = W D
H₁ = D⁻¹ A D⁻¹
```

The fourth root balances the weight column and its corresponding input energy. Both diagonals entering the ratio have lower bounds, but the initial division has no all-zero-H guard. Before any ridge, weight errors transformed by D retain the quadratic cost in A. [Random mixing](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L157-L180) then sets `W₂ = U W₁ Vᵀ` and `H₂ = V (d H₁/(tr H₁ + ε) + 0.01 I) Vᵀ`. [GPTQ preparation](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L181-L193) adds a second ridge, by default 1% of the resulting mean diagonal. On a nondegenerate input this is about 0.0101 more. Changing `--percdamp` to zero leaves the first ridge intact. Record the order when matching Algorithm 1 or ablating damping.

[Butterfly generation](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L16-L43) splits alternating prime factors into two products. Mode zero samples separate orthogonal blocks, mode one reuses a block per stage. Both include random permutations. [Applying each transform to an identity](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L45-L78) materializes dense U and V here. A 4,096 × 4,096 FP32 factor alone costs 64 MiB. The mathematical factorization does not imply that this calibration program keeps only small factors.

## Reverse the feedback order before comparing to GPTQ

[Quantizer b](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L510-L530) takes the transformed matrix as a whole. Set `s = 2.4 RMS(W₂) + 10⁻¹⁶`. It maps the interval [−s,s] to [0,3], clamps before feedback and decodes to FP16 using levels `(−s,−s/3,s/3,s)`. Zero is absent. This clipping matters when interpreting the paper's integer-grid guarantee.

[The non-lazy LDLQ loop](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L155-L199) divides each lower Cholesky column by its diagonal and subtracts the identity to obtain strictly lower L. It visits inputs from last to first and adds already committed errors weighted by that column of L. Deterministic rounding uses floor after adding 0.5, followed by clamping. [LDLQ-RG](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L139-L152) sorts the diagonal ascending before that reverse loop, so the largest diagonal goes first. Extra greedy sweeps require a positive `--npasses`. The repository's [equivalence experiment](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/optq_ldlq_equiv.py#L22-L48) instead uses a [special flipped factorization](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/vector_balance.py#L381-L407) to align the forward order with GPTQ.

In code coordinates use `w=(1.4,1.4)`, `H=[[2,1],[1,2]]`. The lower feedback coefficient is 0.5. Commit the last entry to 1, then round `1.4 + 0.5 × 0.4 = 1.6` to 2. The quadratic error of (2,1) is 0.56 compared with 0.96 for (1,1). Reversing the visitation order changes which coordinate gets 2 even though the cost ties here.

## Test the reported error against a change of basis

[Balance.fasterquant](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/bal.py#L21-L48) retains transformed `w` and `quant_w`, assigns the rounded weight, calls [postproc](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L195-L214), then passes the retained tensors to [error_compute](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/method.py#L228-L233). Postprocessing has already undone the rotation and scaling of H. Isolate rotation with `H=diag(4,1)`, identity scales, a quarter-turn V and original error (1,0). The transformed error (0,1) costs 4 under rotated H and only 1 under restored H. Snapshot H immediately before postprocessing to test the solver cost. Independently score the restored weights on raw inputs for deployment quality.

[Saving](https://github.com/Cornell-RelaxML/QuIP/blob/ac92cfc7a22f6100009e2caf53bb72257d3f3184/opt.py#L644-L656) writes the restored dense state with packing commented out. The returned proxy issue affects interpretation of the diagnostic, without by itself changing the saved weights. No quantized kernel speed, benchmark perplexity or GPU memory peak was measured here.

[Compare implementations](../rounding.md) · [Check the arithmetic](../checks/solvers.py)
