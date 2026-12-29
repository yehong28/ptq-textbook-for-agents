# 081 · SERQ

[ICLR manuscript](https://openreview.net/pdf?id=nFjj8NEBqv) · [Local manuscript text](https://openreview.net/pdf?id=nFjj8NEBqv) · [acalabys/SERQ at `23da465258ddb71e835490c69b3781eea4cfc15d`](https://github.com/acalabys/SERQ/tree/23da465258ddb71e835490c69b3781eea4cfc15d)

SERQ adds a second product using a short prefix of the input features. Its auxiliary matrix has one column per selected input in PyTorch storage. An ordinary truncated factorization would have to project into the narrow space first. Here the input to the auxiliary matrix is already a slice of the quantized activation. The important choices are how to obtain that order, which contribution is called the residual, and whether the same quantizers and fitted weights reach the packed kernel.

## 1. Identify the three programs behind the method

**Main body.** [Sections 3.1–3.2 and Fig. 2, pp. 4–5](https://openreview.net/pdf?id=nFjj8NEBqv#page=5) replace the usual two-factor reconstruction by selecting $r$ input rows of the paper's weight matrix $W$. [§4.1, p. 6](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) selects $r=128$, four-bit integer groups of 128 and a separate MXFP4 setting.

**Release.** [readme.md L69–83](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/readme.md#L69-L83) calibrates Llama-2-7B with phase 1. [readme.md L88–110](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/readme.md#L88-L110) next runs an integer fitting process at phase 777 and evaluates the resulting checkpoint at phase 3. The MXFP4 example at [readme.md L122–130](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/readme.md#L122-L130) instead loads the calibration checkpoint at phase 3 with `--quantize --mxfp4`. [serq_quant/int_cfg.py L6–19](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_cfg.py#L6-L19) parses phase and activation options separately from the script arguments in [run_calib.py L13–17](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_calib.py#L13-L17), [run_gptq.py L74–77](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L74-L77) and [eval_ppl.py L14–21](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/eval_ppl.py#L14-L21).

[serq_quant/int_quant.py L102–111](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L102-L111)

```python
class SVDLinear(nn.Linear):
    def __init__(
            self, 
            ic, 
            oc, 
            rank:int = 64,
            num_outlier:int = 128,
            bias=False, 
            is_qa=True
        ):
```

[modeling/modeling_llama.py L173–179](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/modeling/modeling_llama.py#L173-L179) and [modeling/modeling_llama.py L234–245](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/modeling/modeling_llama.py#L234-L245) use this linear class on the MLP and attention projections. [serq_quant/int_quant.py L113–127](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L113-L127) allocates the narrow matrix `lora_R` and registers the order and initialization flags.

**Comparison.** It is `num_outlier=128` that sets the width of the compensation. The separate argument named `rank` defaults to 64 and does not set that shape. With $d_{\rm out}$ output channels the auxiliary matrix holds $128d_{\rm out}$ elements. Equal storage to two rank-64 factors assumes a square main matrix and ignores metadata.

## 2. Find which tokens determine saliency

**Main body.** [§4.1, p. 6](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) describes 128 random WikiText-2 samples for identifying salient rows. [Eq. (4), p. 5](https://openreview.net/pdf?id=nFjj8NEBqv#page=5) makes the choice of calibration scale part of both operands.

**Release.** [run_calib.py L53–61](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_calib.py#L53-L61) requests 128 samples from the training split, overriding the constructor default of 40. [run_calib.py L20–30](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_calib.py#L20-L30) joins all text with two newlines and tokenizes the result as one stream.

[run_calib.py L36–40](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_calib.py#L36-L40)

```python
        n_samples = self.n_samples if self.n_samples else self.dataset.size(1) // 2048
        for i in tqdm.tqdm(range(n_samples), desc="Evaluating..."):
            batch = self.dataset[:, (i * 2048) : ((i + 1) * 2048)].to(model.device)
            with torch.no_grad():
                lm_logits = model(batch).logits
```

**Comparison.** These are consecutive, disjoint windows from the start, each nominally 2,048 tokens. There is no randomized choice of offsets here. The later GPTQ routine samples windows separately. Reproducing the second sample set alone would leave the saliency order underdetermined.

## 3. Preserve observer state before fitting the matrices

**Release.** [serq_quant/int_quant.py L192–198](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L192-L198) passes the activations through the observer and applies the ordinary linear product at phase 1. In [serq_quant/int_quant.py L67–73](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L67-L73) the observer returns control without rounding the tensor. [serq_quant/observers.py L100–105](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/observers.py#L100-L105) initializes one pair of extrema per feature.

[serq_quant/observers.py L129–133](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/observers.py#L129-L133)

```python
    def forward(self, x):
        min_val = torch.min(x, dim=1, keepdim=True)[0]
        max_val = torch.max(x, dim=1, keepdim=True)[0]

        self.update_range(min_val, max_val)
```

[serq_quant/observers.py L114–127](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/observers.py#L114-L127) uses the first observation as its initial range and takes cumulative minima and maxima thereafter. The phase-one script saves the model and tokenizer at [run_calib.py L64–67](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_calib.py#L64-L67). The smooth factor is recomputed from those saved observer buffers when converting a layer.

[serq_quant/int_quant.py L57–62](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L57-L62)

```python
        self.smooth_factor = torch.max(torch.abs(self.smooth_observer.max_val), torch.abs(self.smooth_observer.min_val))

        if (self.smooth_factor == 0).any():
            self.smooth_factor[self.smooth_factor == 0] = 1
            print("There is a zero-value in smooth_factor so it is initialized to 1.")
            raise RuntimeError("There is a zero-value in smooth_factor so it is initialized to 1.")
```

**Comparison.** The statistic is the peak absolute activation over positions and then windows. The channel observer's reshape expects the single-sequence batches the script supplies. A zero factor is assigned one immediately before an exception. A caller that treats this as a silent replacement would predict a successful fit where the shown code stops.

## 4. Align both sides of the projection

**Main body.** [Eqs. (4)–(6) and Fig. 2, pp. 5–6](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) write the dense product as $(X S^{-1}P^{-1})(P S W)$, where $S$ contains the channel scales and $P$ moves the largest scales to the front. §3.2 explains how reordering the gate and up outputs together can supply the correct order to the down projection offline.

**Release.** [run_gptq.py L106–127](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L106-L127) loads the calibrated model and calls the integer initializer. The MX route at [eval_ppl.py L57–64](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/eval_ppl.py#L57-L64) and [eval_ppl.py L88–95](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/eval_ppl.py#L88-L95) derives its own order by the same descending sort. The integer fitting path registers the following transformation.

[run_gptq.py L129–136](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L129-L136)

```python
    def scale_input_pre_hook(module, inputs):
        x = inputs[0]
        x = x / module.quantA.smooth_factor
        x = x[:,:,module.order]
        return (x,) + inputs[1:]
    for module in model.modules():
        if (type(module).__name__ == "SVDLinear"):
            module.register_forward_pre_hook(scale_input_pre_hook)
```

[serq_quant/int_quant.py L134–137](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L134-L137) scales weight columns, indexes them by the same order and takes a prefix. [serq_quant/int_quant.py L218–225](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L218-L225) performs the corresponding divide and gather again in the phase-three forward path, which runs in a new evaluation process.

**Comparison.** PyTorch stores $W^\top$. Multiplying and permuting its columns implements the paper's row operation. The residual input slice comes from the same order as the transformed weight. This preserves the dense unrounded product. The evaluation code explicitly indexes the input at run time. Its arithmetic is consistent with the permutation identity, while the paper's offline removal of that gather is a separate implementation claim.

## 5. Identify which branch contains the salient residual

**Main body.** [Eq. (5), p. 6](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) names the error on the selected folded rows $R=W_s-Q(W_s)$. Eq. (7) quantizes this correction for a second product.

**Release.** The integer initializer performs a different assignment of names and roles.

[serq_quant/int_quant.py L140–151](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L140-L151)

```python
        R = PerRowQuant.apply(outlier_w, 4)
        Q = outlier_w - R
        R = R.to(self.weight.dtype)

        ### 3. Upate residual weight ###
        w[:, :self.num_outlier] = Q
        w = w.to(self.weight.dtype)

        ### 4. Update params ###
        with torch.no_grad():
            self.lora_R.data.copy_(R)
            self.weight.data.copy_(w)
```

[serq_quant/int_quant.py L308–333](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L308-L333) extracts the sign and scales each output row of the 128-column prefix by its absolute peak divided by seven. [serq_quant/int_quant.py L429–439](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L429-L439) rounds magnitudes on that grid. The resulting approximation is copied to the **narrow** branch. The remaining error replaces the selected portion of the main matrix. [serq_quant/int_quant.py L153–153](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L153-L153) enables addition of the two contributions.

**Comparison.** Put $B=Q_{\rm row}(W_s)$ in output-row notation. Before GPTQ the selected main columns are $W_s-B$, and the narrow matrix is $B$. Adding these returns $W_s$ in exact arithmetic. After fitting, the selected contribution is a grid approximation of the error plus $B$. When the first approximation and residual quantizer match the paper and all groups are independent and aligned, exchanging the locations of these two addends leaves the result unchanged. With coupled GPTQ feedback, changing the matrix being rounded can also change later columns. Simply treating the variable `lora_R` as the paper's error would reverse this reading.

## 6. Fit the remaining matrix with a separate GPTQ sample stream

**Main body.** [§4.1, p. 6](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) allows GPTQ or nearest rounding of the weights. The selected launcher requests GPTQ with four-bit groups of 128.

**Release.** [run_gptq.py L32–54](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L32-L54) and [run_gptq.py L66–77](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L66-L77) supply 128 samples, damping of 0.01, symmetric weights, disabled activation order and seed zero. [run_gptq.py L80–90](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L80-L90) sets sequence length 2,048. [run_gptq.py L138–154](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L138-L154) requests WikiText-2 and calls GPTQ. [utils/data_utils.py L35–39](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/data_utils.py#L35-L39) dispatches to the following sampler.

[utils/data_utils.py L22–31](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/data_utils.py#L22-L31)

```python
    import random
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
```

[utils/gptq_utils.py L178–218](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L178-L218) records the first-layer inputs. Each layer is visited in four consecutive groups.

[utils/gptq_utils.py L221–226](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L221-L226)

```python
    sequential = [
                ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],
                ['self_attn.o_proj'],
                ['mlp.up_proj', 'mlp.gate_proj'],
                ['mlp.down_proj']
            ]
```

[utils/gptq_utils.py L230–261](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L230-L261) gives each selected layer a weight quantizer and hooks the input to that module. [serq_quant/int_quant.py L211–215](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L211-L215) uses both products in phase 777. [utils/gptq_utils.py L29–41](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L29-L41) flattens token positions before the Gram product but counts batches by the leading sample dimension.

**Comparison.** Random contiguous spans enter at this point, after the static ranking is fixed. The input hook in step 4 has already scaled and reordered features when the GPTQ hook observes them. Phase 777 uses the narrow branch but skips phase-three activation rounding. Calibration statistics for the later projection groups therefore include earlier weight updates and the compensation path.

## 7. Follow errors beyond the first 128 columns

**Release.** [utils/gptq_utils.py L49–59](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L49-L59) handles dead input directions. [utils/gptq_utils.py L77–83](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L77-L83) adds damping proportional to the mean diagonal and obtains an upper factor of the inverse. [utils/gptq_utils.py L99–109](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L99-L109) refits the group grid at each boundary. [utils/quant_utils.py L298–305](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/quant_utils.py#L298-L305) and [utils/quant_utils.py L30–38](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/quant_utils.py#L30-L38) show the peak-based scale and signed integer rounding.

[utils/gptq_utils.py L109–120](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L109-L120)

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

[utils/gptq_utils.py L126–132](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L126-L132) writes the decoded result into the original weight dtype. [utils/gptq_utils.py L264–282](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/utils/gptq_utils.py#L264-L282) reruns the layer with the completed groups and forwards these outputs to the next layer. [run_gptq.py L156–162](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/run_gptq.py#L156-L162) saves the updated model and tokenizer.

**Comparison.** With a 128-column block and 128 salient columns, the first block contains the residual introduced in step 5. A nonzero off-diagonal factor propagates its errors into the remaining columns. The auxiliary tensor is separate from the main `weight` being rewritten. The saved main matrix contains decoded values in a floating tensor, so its apparent bit width during fitting does not establish compressed file size.

## 8. Reuse one grid of rounded activations for two products

**Main body.** [Eq. (7), p. 6](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) requires only the selected activation channels for the narrow product. Quantizing a hidden result between two low-rank factors would create another error source.

**Release.** [readme.md L103–111](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/readme.md#L103-L111) uses the saved GPTQ model with phase 3 and `--asym`. Because `--quantize` is absent, [eval_ppl.py L88–95](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/eval_ppl.py#L88-L95) does not refit the saved weights. [serq_quant/int_quant.py L87–99](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L87-L99) squeezes the leading size-one dimension and selects asymmetric groups of 128. The range computation is per row per group.

[serq_quant/int_quant.py L410–422](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L410-L422)

```python
            data_max = data.amax(dim=2, keepdim=True) # (num_gr, rows, 1)
            data_min = data.amin(dim=2, keepdim=True) # (num_gr, rows, 1)
            tmp = (data_max==0) & (data_min==0)
            data_max[tmp] = 1
            data_min[tmp] = -1
            scale = (data_max - data_min) / quant_range
            zero = torch.round(-data_min / scale)

            # 4. fake quant
            data = IntQuant.apply(data, scale, zero, num_bits, False, False)

            # 5. dequant
            data = (data-zero) * scale
```

[serq_quant/int_quant.py L440–448](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L440-L448) clamps the rounded codes to the unsigned interval after adding the rounded zero point. Both branches use the same tensor after that rounding.

[serq_quant/int_quant.py L218–231](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L218-L231)

```python
        elif self.qinfoa.phase == 3:
            if self.is_qa:
                aquant = x / self.quantA.smooth_factor
                aquant = aquant[:,:,self.order]
                aquant = self.quantA(aquant)
            else:
                aquant = x
            aquant = aquant.to(self.weight.dtype)

            if self.initialized:
                out = F.linear(aquant, self.weight, self.bias)
                out = out + aquant[:, :, :self.num_outlier] @ self.lora_R.T
            else:
                out = F.linear(aquant, self.weight, self.bias)
```

**Comparison.** The first 128 features occupy a complete activation group, so cropping after rounding retains exactly the grid used by the main product. The prefix activation incurs no second quantization in this path. The guard in the first excerpt covers an all-zero group. A constant nonzero group has an equally vanishing range but misses that guard. [serq_quant/int_quant.py L395–408](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L395-L408) also expects an exactly divisible width and a two-dimensional tensor after squeezing.

## 9. Reconstruct the alternate MXFP4 decomposition

**Main body.** [§4.1, p. 6](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) also discusses the microscaling format. Its shared exponent makes group membership part of the quantization rule.

**Release.** [eval_ppl.py L88–95](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/eval_ppl.py#L88-L95) performs this fit on the loaded calibration model. The switch that initiates this weight conversion is `--quantize`. The separate `--mxfp4` switch controls the activation choice at [serq_quant/int_quant.py L87–96](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L87-L96).

[serq_quant/int_quant.py L162–177](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L162-L177)

```python
        w = self.weight.to(torch.float32)
        w = w * self.quantA.smooth_factor.squeeze(dim=(0)).to(self.weight.dtype)
        w = w[:, self.order]
        outlier_w = w[:, :self.num_outlier]

        ### 2. Quantize outlier weight ###
        # R = PerRowQuant.apply(outlier_w, 4)
        R = MXFP4.apply(outlier_w, 32)
        Q = outlier_w - R
        R = R.to(self.weight.dtype)

        ### 3. Quantize weight ###
        w[:, :self.num_outlier] = Q
        # w = PerGroupQuant.apply(w, 4, 128)
        w = MXFP4.apply(w, 32)
        w = w.to(self.weight.dtype)
```

[serq_quant/int_quant.py L180–184](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L180-L184) writes the narrow approximation and full-width remainder into the model. [serq_quant/int_quant.py L247–263](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L247-L263) takes flat groups of 32, obtains their absolute maximum plus FP32 epsilon and uses $2^{\lfloor\log_2(m+\epsilon)\rfloor-2}$ for the shared scale. [serq_quant/int_quant.py L266–305](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq_quant/int_quant.py#L266-L305) performs mantissa rounding, carry handling, saturation, subnormal rounding and reconstruction in floating arithmetic.

**Comparison.** The prefix spans exactly four aligned groups. For those groups, the two successive operations contribute $Q(W_s)+Q(W_s-Q(W_s))$. The other groups get one quantization. This decomposes the selected channels without a second matrix factor. The local variable `R` again refers to the first approximation. The evaluation process does not hand a packed integer array to the CUDA path in the next step.

## 10. Compare the CUDA encoder on the same group

**Release.** [serq/nn/quantization.py L4–12](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/nn/quantization.py#L4-L12) calls the packing helper. [serq/__init__.py L27–31](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/__init__.py#L27-L31) and [serq/kernel/bindings.cpp L67–85](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/bindings.cpp#L67-L85) flatten leading axes, allocate a byte per pair of elements and allocate one byte per 32-element scale. The 128- and 4,096-wide specializations occur at [serq/kernel/bindings.cpp L88–92](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/bindings.cpp#L88-L92) and [serq/kernel/bindings.cpp L130–134](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/bindings.cpp#L130-L134). [serq/kernel/mx_quant.cu L41–51](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/mx_quant.cu#L41-L51) sets `FP4_MAX` to six and identifies the E2M1 payload and unsigned exponent format.

[serq/kernel/mx_quant.cu L192–205](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/mx_quant.cu#L192-L205)

```text
  float maxv = 0.0f;
  #pragma unroll
  for (int i = 0; i < elements_per_thread; ++i) {
    maxv = fmaxf(maxv, fabsf(static_cast<float>(input_frag[i])));
  }

  cutlass::NumericConverter<sf_t, float, cutlass::FloatRoundStyle::round_to_nearest> converterScale;
  float scale = 1.0f;
  if (maxv == 0.0f) {
    scale = 0.5f;
  } else {
    scale = ldexpf(1.0f, static_cast<int>(ceilf(log2f(maxv / FP4_MAX))));
  }
  float r_scale = 1.0f / scale;
```

[serq/kernel/mx_quant.cu L207–228](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/mx_quant.cu#L207-L228) computes the tile-dependent scale location, converts clamped values to FP4, and puts the first and second codes in the low and high slots.

**Comparison.** For a nonzero peak $m$, CUDA uses $2^{\lceil\log_2(m/6)\rceil}$. For a group containing a peak of 7 and a second entry of 0.375, the simulated scale in step 9 is 1 and the CUDA scale is 2. Under nearest E2M1 rounding, 0.375 therefore reconstructs to 0.5 in the first case and zero in the second. This example avoids midpoint ties. It tests the scale choice independently of permutations, fitting or GEMM. The [arithmetic check](checks.py) does not launch a kernel.

## 11. Determine which matrix product runs first

**Main body.** [Fig. 2 and Eq. (7)](https://openreview.net/pdf?id=nFjj8NEBqv#page=6) require a full-width product plus one narrow product. The algebra permits either addition order in real arithmetic.

**Release.** [e2e/modeling_llama/modeling_llama.py L171–179](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/e2e/modeling_llama/modeling_llama.py#L171-L179) uses one quantized MLP input for the gate and up projections and quantizes the gated product for the down projection. [e2e/modeling_llama/modeling_llama.py L233–258](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/e2e/modeling_llama/modeling_llama.py#L233-L258) shows the attention projections. The following two calls consume a packed tensor.

[serq/nn/linear.py L40–48](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/nn/linear.py#L40-L48)

```python
        assert type(x) == serq.PackedQuantizedTensor # Quantized input is given
        x, scales_x = x.quantized_x, x.scales_x

        #shape_handler = ShapeHandler(quantized_x)
        #quantized_x = shape_handler.flatten(quantized_x)
        # out = serq.matmul(x, self.weight, scales_x, self.SF_B)
        
        out = serq.matmul(x[...,:64].contiguous(),self.low_rank_weight, scales_x, self.SF_low_rank_weight)
        out = serq.matmul_lowrank(x, self.weight, out, scales_x, self.SF_w)
```

[serq/__init__.py L16–25](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/__init__.py#L16-L25) dispatches to the native bindings. [serq/kernel/bindings.cpp L48–63](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/bindings.cpp#L48-L63) selects $(\alpha,\beta)=(1,0)$ for the narrow product. The next call uses the full reduction dimension and the earlier result as the epilogue input.

[serq/kernel/bindings.cpp L19–30](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/bindings.cpp#L19-L30)

```text
    int m = A.size(0);
    int n = B.size(0);
    int k = A.size(1) * kElementsPerVector;  // 4bit packing is on the columns
    auto D = torch::empty({m, n}, torch::dtype(torch::kBFloat16).device(A.device()));

    matmul_host(
        m, n, k, 
        1.0f, 1.0f, 
        (cutlass::float_e2m1_t*)A.data_ptr<Fp4Storage>(), 
        (cutlass::float_e2m1_t*)B.data_ptr<Fp4Storage>(), 
        (cutlass::bfloat16_t*)C.data_ptr<at::BFloat16>(), 
        (cutlass::bfloat16_t*)D.data_ptr<at::BFloat16>(), 
```

[serq/kernel/gemm.cu L101–122](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/kernel/gemm.cu#L101-L122) constructs scale layouts for the current shape and passes both coefficients to the epilogue.

**Comparison.** The 64 **bytes** in the first call encode 128 input features. Despite the name `matmul_lowrank`, the second call performs the **full-width** product and adds the prior BF16 output. The two calls reuse the activation-scale argument. The packing order and scale layout must agree with the smaller reduction dimension for this reuse to be correct. The source trace identifies that requirement and leaves numerical parity unverified.

## 12. Check whether fitted weights reach the packed path

**Release.** [e2e/benchmark.py L63–74](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/e2e/benchmark.py#L63-L74) loads a model configuration and constructs an instance of the quantized architecture. [serq/nn/linear.py L13–21](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/nn/linear.py#L13-L21) generates a random dense matrix for the main packed weights. [e2e/benchmark.py L145–156](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/e2e/benchmark.py#L145-L156) calls the following setter on each packed projection before measuring the model.

[serq/nn/linear.py L29–34](https://github.com/acalabys/SERQ/blob/23da465258ddb71e835490c69b3781eea4cfc15d/serq/nn/linear.py#L29-L34)

```python
    def set_low_rank_weight(self):
        pre_low_rank_weight = torch.rand(self.out_features, 128, dtype=torch.bfloat16, device=self.weight.device)
        self.low_rank_weight.data, self.SF_low_rank_weight.data = serq.simple_quantize_mxfp4(torch.abs(pre_low_rank_weight))
        # self.low_rank_weight.data = low_rank_weight
        # self.SF_low_rank_weight.data = SF_low_rank_weight
        del pre_low_rank_weight
```

**Comparison.** This constructor and setter can exercise sizes, types, memory access and dispatch independently of the accuracy path. They do not transfer the observed saliency order, saved GPTQ parameters or fitted MX residuals from the previous programs. The packed benchmark cannot on its own establish numerical equivalence to the calibrated student. Demonstrating that link would require the same matrices, order, scales and tokens at the first corresponding projection.

**Verification boundary.** This comparison covers the main method and configuration in sections 3–4.1, the Llama evaluation scripts, the selected GPTQ utility and the separate packed benchmark through its native call sites. It does not establish the result of running PyTorch, the external CUTLASS implementation, task measurements or reviewer judgments.
