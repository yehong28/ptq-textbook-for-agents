# Pruning vs Quantization | From matched bit budgets to per-layer error bounds

**Andrey Kuzmin, Markus Nagel, Mart van Baalen, Arash Behboodi and Tijmen Blankevoort.** *Pruning vs Quantization: Which is Better?*, NeurIPS 2023. [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf) · [Local paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf)

**Release.** [Qualcomm-AI-research/pruning-vs-quantization at `15c3c5eb75e0183f6149333fcdab3378b353fce2`](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/tree/15c3c5eb75e0183f6149333fcdab3378b353fce2) is checked out at `ptq/codebases/git-clones/Qualcomm-AI-research/pruning-vs-quantization/HEAD`. This static walkthrough separates weight statistics, post-training output bounds and fine-tuning. The principal trace follows the MobileNet-V2 example through the Python quantization solver and compares the supplied MATLAB pruning instance. No downloaded code, optimization solver or training job was run.

## 1. Fix the comparison budget and identify the measured signal

**Main body.** [§2 and the start of §3, p. 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=2) charge 16 bits per surviving pruned weight, ignoring mask overhead. INT4 therefore corresponds to a quarter of the weights retained. The signal-to-noise ratio is ten times the base-ten logarithm of signal energy divided by error energy. [§3.4 and Fig. 3, p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=4) first use weights as the signal.

[quant_pruning_weights_sqnr.py, L40–L42](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quant_pruning_weights_sqnr.py#L40-L42) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
        for n_bits in range_bitwidth:
            print("bitwidth ", n_bits)
            compression_ratio = 1.0 - n_bits / 16.0
```

[quant_pruning_weights_sqnr.py, L47–L51](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quant_pruning_weights_sqnr.py#L47-L51) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
            evaluator = TensorDataEvaluator()
            sqnr_estimators = [
                EstimatorSampleKurtosis(),
                EstimatorSampleQuantSQNR(n_bits=n_bits, range_estimator=range_estimator),
                EstimatorSamplePruningSQNR(compression_ratio=compression_ratio),
```

The [driver loops from eight to two bits](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quant_pruning_weights_sqnr.py#L19-L38). [Convolution and linear weights are converted to half precision](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/utils.py#L456-L468), [flattened and quantized using a 100-candidate MSE range search](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/moment_estimators.py#L75-L99). The evaluator [runs the estimators in list order](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/moment_estimators.py#L102-L117), so pruning can also use the measured fraction of codes equal to zero.

[utils/moment_estimators.py, L56–L59](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/moment_estimators.py#L56-L59) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
        sparsity = self.compression_ratio
        (mse, pruning_sqnr) = self.estimate_sqnr(t, sparsity)
        keep_ratio = (1.0 - quant_sparsity) * self.n_bits / 16.0
        (mse_corrected, pruning_sqnr_corrected) = self.estimate_sqnr(t, 1.0 - keep_ratio)
```

[The magnitude routine](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/moment_estimators.py#L41-L50) sends absolute values to [a mask that zeros the smallest entries](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/pruning/pruning_utils.py#L24-L32). The [plot selects ordinary `pruning_sqnr`](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/plot_weights_sqnr.py#L33-L63), leaving the zero-adjusted version aside.

**Coverage and convention.** Fig. 3 describes 46 model-zoo models plus three language models. The [listed constructors](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/utils.py#L384-L453) comprise 33 classification, eight detection, one segmentation and three video entries, totaling 45. This list does not supply the three LLMs. [The sample kurtosis call](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/moment_estimators.py#L28-L32) uses Fisher excess kurtosis, three below the raw standardized fourth moment printed on p. 4. The [plot draws the weight scatter](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/plot_weights_sqnr.py#L44-L87) without the paper's conditional density panel.

The driver [invokes cleanup after saving](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quant_pruning_weights_sqnr.py#L54-L56). [Its helper removes each file in the default PyTorch checkpoint directory under `/tmp`](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/utils.py#L471-L473), a consequential side effect for a shared cache.

## 2. Choose one layer, chunk and activation batch

**Main body.** [§4.1, Eq. (4), p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=5) now measures the error in **output activations**. Each output channel is an independent integer least-squares problem at fixed scale. [§4.3 and Fig. 4, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=7) use four input channels for a 3-by-3 convolution or 36 input features for pointwise or linear layers, over all outputs.

The [README example](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/README.md#L53-L57) chooses MobileNet-V2 `features.8.conv.0.0`, eight output channels, four bits, uppercase `MSE` and `opt-dim 32`. The [Click entry point](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_quant_acts_sqnr.py#L13-L35) defaults to 64 samples and batch size 64. It [counts chunks and invokes the bound routine for each](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_quant_acts_sqnr.py#L36-L65).

[post_training_quant_acts_sqnr.py, L42–L48](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_quant_acts_sqnr.py#L42-L48) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
        if isinstance(layer, torch.nn.Conv2d) and layer.groups == 1:
            dim = layer.in_channels * layer.weight.shape[2] * layer.weight.shape[3]
            n_chunks = int(np.ceil(dim / opt_dim))
        elif isinstance(layer, torch.nn.Conv2d) and layer.groups > 1:
            n_chunks = 1
        elif isinstance(layer, torch.nn.Linear):
            n_chunks = int(np.ceil(layer.in_features / opt_dim))
```

The [actual split](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L184-L195) divides input-channel indices as evenly as possible. Ordinary convolution counts kernel elements in the initial dimension, then splits whole channels. Grouped convolution stays in one chunk. The example illustrates the calculation on a subset, with different chunk and output settings from Fig. 4.

The [validation loader](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L104-L125) resizes, center-crops, normalizes and disables shuffling. A [hook saves inputs of the named layer](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L138-L159).

[quantization/ptq_sqnr_bounds.py, L161–L166](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L161-L166) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
        for i in range(0, num_batches):
            x, y = next(iter(val_loader))

            if cuda:
                x, y = x.cuda(), y.cuda()
            out = model(x)
```

[quantization/ptq_sqnr_bounds.py, L205–L208](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L205-L208) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
    i_batch = 0
    acts_inp_tensor = acts_dict[layer_name + ":" + str(i_batch)][0]
    if n_chunks == 1:
        acts_inp_tensor_list.append(acts_inp_tensor)
```

The [batch count](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L148-L148) applies ceiling after integer division. Each loop constructs a new iterator, and the downstream [selection and slicing](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L205-L218) use batch zero. For the example's single batch this is consistent. Raising only the requested sample count cannot make the solver use multiple distinct batches.

## 3. Fix the quantization range before solving the output objective

**Main body.** [§2, p. 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=2) uses symmetric uniform grids chosen by weight MSE. [Eq. (4), p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=5) subsequently optimizes integer assignments with that scale.

[quantization/ptq_sqnr_bounds.py, L242–L245](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L242-L245) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
    if range_search_method == "minmax":
        (W_int, delta, quant, range_min, range_max) = quant_weights_minmax(W, n_bits=n_bits)
    elif range_search_method == "MSE":
        (W_int, delta, quant, range_min, range_max) = quant_weights_mse(W, n_bits=n_bits)
```

The literal strings matter. [The CLI defaults to lowercase `mse`](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_quant_acts_sqnr.py#L19-L23), but only lowercase `minmax` and uppercase `MSE` initialize the variables here. The example supplies the recognized spelling. With the untouched default a live channel can reach [the solver call](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L273-L294) without a defined scale.

[quantization/ptq_sqnr_bounds.py, L32–L39](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L32-L39) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
def quant_weights_mse(W, n_bits):
    quant = SymmetricUniformQuantizer(n_bits=n_bits)
    (mse_range_min, mse_range_max) = estimate_range_line_search(W, quant)
    quant.set_quant_range(mse_range_min, mse_range_max)
    W_int = quant.to_integer_forward(W)

    delta = quant.delta.item()
    return (W_int, delta, quant, mse_range_min, mse_range_max)
```

The [MSE estimator](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/range_estimators.py#L391-L398) sees the selected weight slice before the output loop. [The quantizer](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/quantizers/uniform_quantizers.py#L291-L315) fixes zero point zero and determines signedness from the minimum. For a signed four-bit slice the codes span −8 through 7 and the step is the chosen absolute maximum divided by seven.

[The weight loader](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/utils.py#L558-L590) makes a half-rounded FP32 dictionary and returns the model separately. [Range search and dead-channel screening](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L219-L271) use dictionary weights. The subsequent [optimization vector](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L45-L58) comes from `layer.weight` on the model. The initial rounded `W_int` is not passed as a fixed solution. The solver gets the scale, integer limits, and original layer data.

## 4. Expand the channel loss into a quadratic

**Main body.** [§4.1, Eqs. (4)–(5), p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=5) expand the squared error of `X δw − Xw_orig`. The data-dependent quantities are the input Gram `G = XᵀX` and original output energy `r`.

[For convolution](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/quad_prog.py#L116-L131) the helper [unfolds input patches and accumulates their double-precision Gram](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/quad_prog.py#L41-L56). [The constant term](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/quad_prog.py#L58-L64) sums squared convolution outputs. The helper uses the kernel size with the functional operation's default stride and padding. It does not replay arbitrary layer stride, padding or bias. [For a linear layer](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/quad_prog.py#L134-L144) it flattens batch and token positions before the same calculation.

[quantization/optimizers_sdp.py, L151–L155](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L151-L155) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
    P = G * scale**2
    q = -scale * np.dot(w, G).transpose()
    K = 3 * P.shape[0]

    (lb, ub, xhat) = icqm(P, q, r, K, int_min, int_max, verbose_solver)
```

[quantization/optimizers_sdp.py, L8–L12](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L8-L12) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
def qp_obj(P, q, r, x):
    first_term = np.dot(x, np.dot(P, x))
    second_term = 2.0 * np.dot(q, x)
    obj = first_term + second_term + r
    return obj
```

The code writes `wᵀPw + 2qᵀw + r`. Its `P` is half of Eq. (5)'s matrix, and its `q` is negative one half of the paper's linear coefficient. Expanding either expression gives the same squared loss once the paper's omitted constant is restored. The last line of the first excerpt also fixes three random candidates per original problem dimension.

## 5. Relax the integer constraint, then search for a feasible point

**Main body.** [§4.1, Eq. (6), pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=6) presents the semidefinite dual. [§4.3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=6) uses clipped heuristic integer solutions for the opposite endpoint.

The [solver removes all-zero rows and columns, solves the continuous problem, and shifts to its floor](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L74-L85). [Changing origin](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L15-L18) adjusts the linear and constant terms. An integer translation preserves the integer lattice.

[quantization/optimizers_sdp.py, L99–L105](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L99-L105) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
    prod = 2.0 * q_cp.T @ x
    obj = cp.trace(P_cp @ X) + prod

    c1 = cp.diag(X) >= cp.vec(x)
    c2 = S >> 0.0
    constraints = [c1, c2]
    prob = cp.Problem(cp.Minimize(obj), constraints)
```

[The lifted block matrix](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L87-L97) contains a symmetric matrix variable `X`, a vector `x` and a scalar one. Here `X` denotes a relaxed second moment, distinct from the activation matrix in Eq. (4). If `X = xxᵀ`, the diagonal inequality would be `x_i² ≥ x_i`, valid for integers and excluding the open interval between zero and one. The code relaxes equality through positive semidefiniteness and solves this primal form in [CVXPY](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L107-L113). The integer box limits enter later, so the relaxation can give a looser lower error bound.

[quantization/optimizers_sdp.py, L115–L119](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L115-L119) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
    mu = x_val
    Sigma = X_val - x_val @ x_val.T
    D, V = np.linalg.eig(Sigma)

    A = V @ np.diag(np.sqrt(np.maximum(D, 0.0)))
```

[quantization/optimizers_sdp.py, L122–L128](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L122-L128) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
    for k in range(0, K):
        rand_vec = mulrandn(mu, A)
        x = np.round(rand_vec)
        x, val = oneopt_clipped(x, P, q, xflr, xmin, xmax)
        if ub > val:
            ub = val
            xhat = x
```

The solver [draws Gaussian vectors](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L21-L25), rounds them, [takes improving single-coordinate moves, then clips in translated coordinates](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L47-L71). It [restores the constant, origin and removed dimensions](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L129-L136). One qualification matters. [The initial incumbent is the zero vector in shifted coordinates](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/optimizers_sdp.py#L120-L128), corresponding to the unshifted continuous floor. If that floor violates the integer limits and no clipped candidate beats its objective, the selected vector may remain infeasible. The caller [prints its range and limits](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L77-L90) without enforcing a final check. A claimed feasible endpoint needs that check.

## 6. Reverse the inequality when converting error to SQNR

**Main body.** [§4.3, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=6) uses intervals because optimized error remains uncertain. Lower error implies higher SQNR.

[quantization/ptq_sqnr_bounds.py, L312–L316](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L312-L316) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```python
    SQNR_ub = -10.0 * np.log10(res_dict_acc["sdp_lb"] / res_dict_acc["norm_sqr"])
    SQNR_lb = -10.0 * np.log10(res_dict_acc["sdp_ub"] / res_dict_acc["norm_sqr"])
    print("-" * 80)
    print(f"layer {layer_name} final results:")
    print(f"SQNR lower bound: {SQNR_lb}, upper bound {SQNR_ub}")
```

The [channel return record](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L92-L101) includes both errors and the original squared norm. [The collector sums energies before taking logarithms](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/ptq_sqnr_bounds.py#L296-L309). This yields one energy-weighted comparison per chunk. Averaging individual channel dB values would answer a different question. A meaningful finite interval needs positive error endpoints, a valid relaxation and a feasible incumbent. The script prints bounds without replacing model weights.

## 7. Inspect the pruning endpoint on the bundled instance

**Main body.** [§4.2, Eqs. (7)–(8), p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=6) introduce binary support variables and bound each continuous coefficient by its mask. The reported global solve uses Gurobi. The [MATLAB example](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_pruning_acts_sqnr.m#L4-L21) reads four precomputed CSV files, sets four bits and uses twice the observed extrema to bound retained entries.

[post_training_pruning_acts_sqnr.m, L24–L31](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_pruning_acts_sqnr.m#L24-L31) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```matlab
cvx_solver mosek
cvx_begin
    variable mask(n,1) binary
    variable x(n,1)
    minimize 0.5*quad_form(x,P) + q*x + r 
    - c * mask.* l <= x <= c * mask.* u;
    sum(mask) <= n*density;
cvx_end
```

This release selects MOSEK. The budget is an upper bound on support size, which permits zero-valued active entries. The finite coefficient limits still matter. The [supplied original vector](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/matlab_data/x0.csv#L1-L1) has 32 entries, so eight may remain active.

[post_training_pruning_acts_sqnr.m, L37–L39](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_pruning_acts_sqnr.m#L37-L39) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```matlab
x0_sorted = sort(abs(x0));
nnz = round(density * n);
mask_mp = abs(x0) <= x0_sorted(nnz);
```

[post_training_pruning_acts_sqnr.m, L42–L46](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_pruning_acts_sqnr.m#L42-L46) · commit `15c3c5eb75e0183f6149333fcdab3378b353fce2`

```matlab
cvx_begin
    variable x_mp(n,1)
    minimize 0.5*quad_form(x_mp,P) + q*x_mp + r 
    -c * mask_mp.* l <= x_mp <= c * mask_mp.* u;
cvx_end
```

**The fixed mask is reversed relative to usual magnitude pruning.** A one permits a nonzero coefficient in the displayed bounds. The test selects the eight *smallest* absolute values. In the bundled row the eighth smallest magnitude is 0.012169 and the ninth is 0.01255, so a tie cannot explain this choice. The Python weight baseline [zeros the smallest entries](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/pruning/pruning_utils.py#L27-L32). The two heuristics therefore select opposite ends of the ordering. The [MATLAB report](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/post_training_pruning_acts_sqnr.m#L48-L51) covers this precomputed instance. The traced Python path does not export a corresponding CSV set for every plotted layer.

## 8. Keep fine-tuning separate from the bounds

[§5, p. 7 and Table 1, p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/c48bc80aa5d3cbbdd712d1cc107b8319-Paper-Conference.pdf#page=7) compare learned scales and gradual sparsification under matched training duration. The [ImageNet examples](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/README.md#L66-L88) choose 20 epochs, disable activation quantization and request batch-normalization recalibration.

- **Quantization.** [The trainer initializes ranges](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/main.py#L71-L93), [makes them learnable](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/quantization/quant_utils.py#L56-L65), then [can give the quantizer its own optimizer](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/main.py#L98-L116). The documented recipe uses SGD for the model and Adam for quantizer parameters.
- **Pruning.** [The alternative recipe](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/README.md#L77-L86) disables weight quantization and ramps sparsity to 75 percent over 15 epochs. [The pruner updates masks at scheduled training steps](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/pruning/pruning_manager.py#L42-L64), using [a cubic schedule](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/pruning/pruning_utils.py#L39-L42) and [zeroing low-ranked tiles](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/pruning/pruning_manager.py#L66-L83).
- **Evaluation.** [The initial evaluation precedes registration of BN re-estimation](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/main.py#L184-L192). Later evaluator epochs can refresh statistics using [training batches](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/utils/qat_utils.py#L155-L191). [The trainer then runs the requested epochs](https://github.com/Qualcomm-AI-research/pruning-vs-quantization/blob/15c3c5eb75e0183f6149333fcdab3378b353fce2/main.py#L218-L226).

The ImageNet recipes do not establish the language-model, detection and segmentation fine-tuning results. Weight SQNR, activation reconstruction bounds and end-task accuracy belong to separate experiments. The supplied scripts do not together reproduce every point of the paper's comparisons.
