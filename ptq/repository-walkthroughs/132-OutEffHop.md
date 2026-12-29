# OutEffHop | Where does the unused attention mass go?

**Jerry Yao-Chieh Hu, Pei-Hsuan Chang, Haozheng Luo, Hong-Yu Chen, Weijian Li, Wei-Po Wang and Han Liu.** *Outlier-Efficient Hopfield Layers for Large Transformer-Based Models*, ICML 2024. [Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf) · [Pinned source](https://github.com/MAGICS-LAB/OutEffHop/tree/ca8aa2931fdaf1c60845557b6d9b7152b4d46163)

A head can reduce its entire contribution by shifting its scores down together. Ordinary softmax discards that shift. OutEffHop keeps an implicit alternative at score zero, so lower scores give the actual tokens a smaller share. The OPT implementation makes this change during training. Its later quantization pass must represent both the scores and the attenuated probabilities.

**Source boundary.** The checkout is `ptq/codebases/git-clones/MAGICS-LAB/OutEffHop/HEAD` at commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`. This trace follows the plain `softmax1` OPT experiment in the authors' [training and validation instructions](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/README.md#L48-L62), with a separate check of the Hopfield layer in the theory directory.

## 1. Turn the no-op alternative into one scalar per row

**Main body.** Section 2.2, Eq. (2.3) ([p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=3)) introduces the extra coordinate for no-op patterns. Section 2.3, Eqs. (2.4)–(2.6) ([p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=4)) gives the energy and retrieval update. For scores `z`, the weights on actual patterns are `exp(z_i)/(1 + Σ_j exp(z_j))`. The denominator includes the exponential of a zero score. The corresponding value contributes nothing.

[OutEffHop/transformers_language/models/softmax.py, L22–L24](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/softmax.py#L22-L24) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
SOFTMAX_MAPPING = {
    "vanilla": torch.nn.functional.softmax,
    "softmax1": softmax_1,
```

The mapping imports the function from [OutEffHop/transformers_language/models/softmax.py, L2–L5](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/softmax.py#L2-L5). Its wrapper fixes `n=1` in [OutEffHop/vutils/softmax_1.py, L24–L28](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/vutils/softmax_1.py#L24-L28). Subtracting the maximum score `m` from every actual logit requires shifting the implicit zero by the same amount.

[OutEffHop/vutils/softmax_1.py, L11–L21](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/vutils/softmax_1.py#L11-L21) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
    input_maxes = input.max(dim=dim, keepdim=True).values
    # shift the input to prevent overflow (and underflow in the denominator)
    shifted_inputs = torch.subtract(input, input_maxes)
    # compute the numerator and softmax_0 denominator using the shifted input
    numerator = torch.exp(shifted_inputs)
    original_denominator = numerator.sum(dim=dim, keepdim=True)
    # we need to shift the zeros in the same way we shifted the inputs
    shifted_zeros = torch.multiply(input_maxes, -1)
    # and then add this contribution to the denominator
    denominator = torch.add(original_denominator, torch.multiply(torch.exp(shifted_zeros), n))
    return torch.divide(numerator, denominator)
```

Two scores of zero give each actual token weight 1/3. Raising both scores to `ln 2` gives each 2/5. In both cases the ratio between actual tokens stays one. Their combined weight changes from 2/3 to 4/5. No extra value vector, outlier labels or explicit token rejection are needed in this implementation.

## 2. Distinguish the two projection graphs

**Main body.** Equation (2.7) ([p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=4)) writes the values as `Y W_K W_V` in a single retrieval step. Section 3 ([p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=5)) studies retrieval properties. The release contains two useful but different pieces of this construction.

[theory_verification/layers.py, L161–L169](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/theory_verification/layers.py#L161-L169) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        queries = self.query_projection(R).view(B, L, H, -1)
        keys = self.key_projection(Y)
        values = self.value_projection(keys).view(B, S, H, -1)
        keys = keys.view(B, S, H, -1)

        for i in range(self.update_steps):

            queries = self.inner_attention(
                queries,
```

The standalone `Hopfield` class projects values from keys and can repeat the update, defaulting to one step ([theory_verification/layers.py, L125–L155](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/theory_verification/layers.py#L125-L155)). Its `Association.forward` calls ordinary `torch.softmax` at [theory_verification/layers.py, L107–L123](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/theory_verification/layers.py#L107-L123). Reading this file alone misses the normalization used by OPT.

In decoder self-attention, OPT scales projected queries and projects both keys and values directly from the hidden states, with provision for a past key/value cache ([OutEffHop/transformers_language/models/opt_attention.py, L162–L196](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/opt_attention.py#L162-L196)). It takes a batched product, adds the causal mask and bounds the scores below by the dtype's finite minimum ([OutEffHop/transformers_language/models/opt_attention.py, L203–L224](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/opt_attention.py#L203-L224)).

[OutEffHop/transformers_language/models/opt_attention.py, L227–L232](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/opt_attention.py#L227-L232) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        if attn_weights.dtype == torch.float16:
            attn_weights = self.softmax_fn(attn_weights, dim=-1, dtype=torch.float32).to(
                torch.float16
            )
        else:
            attn_weights = self.softmax_fn(attn_weights, dim=-1)
```

Dropout and the value product follow at [OutEffHop/transformers_language/models/opt_attention.py, L256–L263](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/opt_attention.py#L256-L263), then heads merge and the output projection runs at [OutEffHop/transformers_language/models/opt_attention.py, L318–L326](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/opt_attention.py#L318-L326). This is one feed-forward application of the modified normalization. The code does not iterate a trained decoder to a retrieval fixed point. An independent value projection can absorb a product of linear maps but does not tie its parameters to the learned key map.

**Precision caveat.** The FP16 branch supplies `dtype`, whereas the selected function accepts only `input` and `dim`.

[OutEffHop/vutils/softmax_1.py, L24–L28](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/vutils/softmax_1.py#L24-L28) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
def softmax_1(input: torch.Tensor, dim=-1) -> torch.Tensor:
    """
    $\text(softmax)_n(x_i) = exp(x_i) / (1 + \sum_j exp(x_j))$
    """
    return softmax_n_shifted_zeros(input, 1, dim=dim)
```

If the scores reach that branch in FP16, Python raises an unexpected-keyword error. The mask addition can change their dtype. The FP16 launcher setting ([OutEffHop/accelerate_configs/1gpu_fp16.yaml, L12–L16](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/accelerate_configs/1gpu_fp16.yaml#L12-L16)) alone cannot establish which branch ran. The quantized attention wrapper repeats the same conditional below.

## 3. Resolve the OPT training command

**Main body.** Section 4.1 ([p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=8)) describes training from scratch and validation. The OPT run name mentions 1.3B and the tokenizer comes from OPT-350m ([OutEffHop_script/submit_outlier_opt.sh, L67–L90](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop_script/submit_outlier_opt.sh#L67-L90)). Model dimensions come from the selected configuration.

[OutEffHop_script/submit_outlier_opt.sh, L95–L98](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop_script/submit_outlier_opt.sh#L95-L98) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```bash
--config_path model_configs/opt-12L12H.yaml \
--attn_softmax softmax1 \
--output_dir output/softmax1_opt \
--resume_from_checkpoint checkpoints_path
```

The YAML sets 12 layers, 12 heads, hidden width 768, feed-forward width 3072 and 512 positions ([OutEffHop/model_configs/opt-12L12H.yaml, L1–L7](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/model_configs/opt-12L12H.yaml#L1-L7)). The training branch reads the config and, with no pretrained model path, constructs fresh weights ([OutEffHop/run_clm.py, L151–L166](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L151-L166), [OutEffHop/run_clm.py, L200–L210](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L200-L210)).

[OutEffHop/run_clm.py, L214–L225](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L214-L225) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
    for layer_idx in range(len(model.model.decoder.layers)):
        old_attn = model.model.decoder.layers[layer_idx].self_attn
        model.model.decoder.layers[layer_idx].self_attn = OPTAttentionWithExtras(
            embed_dim=old_attn.embed_dim,
            num_heads=old_attn.num_heads,
            dropout=old_attn.dropout,
            is_decoder=old_attn.is_decoder,
            bias=True,
            # new
            softmax_fn=SOFTMAX_MAPPING[args.attn_softmax],
            alpha=args.alpha,
            max_seq_length=args.block_size,
```

The selected attention has neither clipping nor a gate by default ([OutEffHop/transformers_language/args.py, L345–L364](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/args.py#L345-L364), [OutEffHop/transformers_language/models/opt_attention.py, L70–L79](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/opt_attention.py#L70-L79)). The training script installs new modules directly. A nonempty `checkpoints_path` still requests restoration of accelerator state ([OutEffHop/run_clm.py, L529–L536](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L529-L536)). A scratch run requires dropping that placeholder. A resumed run needs a real compatible checkpoint.

The shuffled training loader combines BookCorpus and English Wiki40B ([OutEffHop/run_clm.py, L411–L428](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L411-L428)). The launch requests 48 examples per device, four accumulation steps, a peak learning rate of 0.0004, 2,000 warmup steps and 125,000 updates. AdamW groups parameters by decay, and the loop accumulates the language-model loss, backpropagates and clips synchronized gradients ([OutEffHop/run_clm.py, L450–L469](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L450-L469), [OutEffHop/run_clm.py, L579–L605](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L579-L605)). The final save writes model, tokenizer and metrics ([OutEffHop/run_clm.py, L814–L826](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/run_clm.py#L814-L826)).

## 4. Rebuild the same normalization before calibration

The two OPT validation commands use a placeholder model path. The unquantized command specifies seed 5678 ([OutEffHop_script/submit_outlier_valid_opt.sh, L67–L78](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop_script/submit_outlier_valid_opt.sh#L67-L78)). The quantized command below specifies seed 6789, even though its output directory mentions clipped softmax and 5678 ([OutEffHop_script/submit_outlier_valid_opt.sh, L95–L98](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop_script/submit_outlier_valid_opt.sh#L95-L98)).

[OutEffHop_script/submit_outlier_valid_opt.sh, L81–L94](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop_script/submit_outlier_valid_opt.sh#L81-L94) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```bash
accelerate launch --config_file accelerate_configs/1gpu_no_mp.yaml validate_clm.py \
--quantize \
--quant_setup fp32_head \
--ranges_acts running_minmax \
--qmethod_acts asymmetric_uniform \
--percentile 99.999 \
--est_num_batches 4 \
--seed 6789 \
--dataset_setup bookcorpus_and_wiki \
--preprocessing_num_workers 48 \
--model_type opt \
--block_size 512 \
--per_device_eval_batch_size 4 \
--attn_softmax softmax1 \
```

The validator loads the checkpoint, constructs new attention modules with the requested function and copies the loaded attention state with `strict=False` ([OutEffHop/validate_clm.py, L133–L168](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L133-L168)). A checkpoint path alone does not select `softmax1`. The launcher disables mixed precision ([OutEffHop/accelerate_configs/1gpu_no_mp.yaml, L12–L14](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/accelerate_configs/1gpu_no_mp.yaml#L12-L14)) and the load call does not request an explicit FP16 dtype. The unquantized result therefore needs a dtype check before comparison with the FP16 column in Table 1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=6)).

The validation data path builds 512-token language-model blocks with copied labels, reserves Wiki40B validation and shuffles the combined training split ([OutEffHop/validate_clm.py, L272–L294](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L272-L294), [OutEffHop/validate_clm.py, L348–L357](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L348-L357), [OutEffHop/validate_clm.py, L378–L410](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L378-L410)). The evaluation batch size of four and the range-estimation count of four are independent. Calibration takes training batches, whose default size is eight ([OutEffHop/transformers_language/args.py, L112–L122](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/args.py#L112-L122)).

[OutEffHop/validate_clm.py, L488–L499](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L488-L499) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        logger.info("** Estimate quantization ranges on training data **")
        pass_data_for_range_estimation(
            loader=train_dataloader,
            model=model,
            act_quant=click_config.quant.act_quant,
            max_num_batches=click_config.act_quant.num_batches,
        )
        model.fix_ranges()

        model.set_quant_state(
            weight_quant=click_config.quant.weight_quant, act_quant=click_config.quant.act_quant
        )
```

The wrapper is enabled before this pass ([OutEffHop/validate_clm.py, L476–L482](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L476-L482)). The helper puts it in evaluation mode and runs up to four batches without gradients ([OutEffHop/transformers_language/utils.py, L50–L68](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/utils.py#L50-L68)). The running activation estimator uses two percentiles across a tensor when per-channel estimation is off.

[OutEffHop/quantization/range_estimators.py, L89–L94](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/range_estimators.py#L89-L94) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        elif self.percentile:
            data_np = to_numpy(x)
            x_min, x_max = np.percentile(data_np, (100 - self.percentile, self.percentile))

            x_min = torch.tensor(x_min).to(x.device)
            x_max = torch.tensor(x_max).to(x.device)
```

With 99.999 the endpoints are the 0.001st and 99.999th percentiles of each observed batch. Initialization uses the first pair directly. Subsequent pairs receive weight 0.1 ([OutEffHop/quantization/range_estimators.py, L77–L82](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/range_estimators.py#L77-L82), [OutEffHop/quantization/range_estimators.py, L99–L106](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/range_estimators.py#L99-L106)). A module called once in each of four batches ends with endpoint weights of 0.729, 0.081, 0.09 and 0.1 in order. A single percentile over pooled batches would give a different estimator. Fixed managers stop updating bounds during evaluation ([OutEffHop/quantization/quantization_manager.py, L72–L78](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/quantization_manager.py#L72-L78), [OutEffHop/quantization/quantization_manager.py, L94–L105](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/quantization_manager.py#L94-L105)).

## 5. Identify the arithmetic and its placement

**Main body.** Section 4.1 ([p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=8)) describes W8A8 as eight-bit floating point. The selected backend performs uniform quantization on integer grids, followed by floating-point reconstruction.

[OutEffHop/transformers_language/quant_configs.py, L20–L30](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/quant_configs.py#L20-L30) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
            "act_quant": True,
            "n_bits": 8,
            "n_bits_act": 8,
            "num_candidates": None,
            "per_channel": False,
            "percentile": None,
            "quant_setup": "all",
            "qmethod": QMethods.symmetric_uniform,
            "qmethod_act": QMethods.asymmetric_uniform,
            "weight_quant": True,
            "weight_quant_method": RangeEstimators.current_minmax,
```

The parser, overrides and conversion to wrapper arguments select eight bits for each, per-tensor symmetric current-min/max weight ranges and asymmetric running activation ranges ([OutEffHop/transformers_language/args.py, L389–L401](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/args.py#L389-L401), [OutEffHop/validate_clm.py, L418–L455](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L418-L455), [OutEffHop/transformers_language/utils.py, L34–L46](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/utils.py#L34-L46)). The asymmetric step uses the interval width. The symmetric weight step uses the larger endpoint magnitude ([OutEffHop/quantization/quantizers/uniform_quantizers.py, L204–L219](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/quantizers/uniform_quantizers.py#L204-L219), [OutEffHop/quantization/quantizers/uniform_quantizers.py, L284–L298](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/quantizers/uniform_quantizers.py#L284-L298)). Rounding, zero-point addition and clamping at [OutEffHop/quantization/quantizers/uniform_quantizers.py, L104–L117](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/quantizers/uniform_quantizers.py#L104-L117) precede decoding.

[OutEffHop/quantization/quantizers/uniform_quantizers.py, L145–L148](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/quantizers/uniform_quantizers.py#L145-L148) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        x_int = self.to_integer_forward(x_float)
        x_quant = scale * (x_int - zero_point)

        return x_quant
```

The linear wrapper can cache reconstructed weights at evaluation and quantizes its output after the operation ([OutEffHop/quantization/hijacker.py, L78–L104](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/quantization/hijacker.py#L78-L104)). These calls simulate numerical error. They provide no evidence of an FP8 matrix-multiply kernel.

[OutEffHop/transformers_language/models/quantized_opt.py, L67–L78](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L67-L78) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        self.k_proj = quantize_model(org_model.k_proj, **quant_params)
        self.v_proj = quantize_model(org_model.v_proj, **quant_params)
        self.q_proj = quantize_model(org_model.q_proj, **quant_params)
        self.out_proj = quantize_model(org_model.out_proj, **quant_params)

        # activation quantizers
        self.attn_scores_act_quantizer = QuantizedActivation(**quant_params)
        self.attn_probs_act_quantizer = QuantizedActivation(**quant_params)
        self.context_act_quantizer = QuantizedActivation(**quant_params)

        # softmax fn
        self.softmax_fn = org_model.softmax_fn
```

The attention wrapper preserves the selected normalization. It quantizes the query-key product **before** adding the mask ([OutEffHop/transformers_language/models/quantized_opt.py, L150–L171](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L150-L171)), leaving the large negative mask values out of score-range estimation.

[OutEffHop/transformers_language/models/quantized_opt.py, L174–L182](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L174-L182) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        if attn_weights.dtype == torch.float16:
            attn_weights = self.softmax_fn(attn_weights, dim=-1, dtype=torch.float32).to(
                torch.float16
            )
        else:
            attn_weights = self.softmax_fn(attn_weights, dim=-1)

        # >> quantize output of the softmax
        attn_weights = self.attn_probs_act_quantizer(attn_weights)
```

The second grid rounds individual probabilities without renormalizing the row. The analytic weight sum from Section 1 need no longer hold exactly. The value product is quantized separately ([OutEffHop/transformers_language/models/quantized_opt.py, L195–L210](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L195-L210)), as are the two residual sums ([OutEffHop/transformers_language/models/quantized_opt.py, L340–L369](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L340-L369)) and the embedding sum ([OutEffHop/transformers_language/models/quantized_opt.py, L403–L429](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L403-L429), [OutEffHop/transformers_language/models/quantized_opt.py, L568–L569](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L568-L569)). The selected setup retains the original language-model head.

[OutEffHop/transformers_language/models/quantized_opt.py, L730–L734](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/models/quantized_opt.py#L730-L734) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
        self.model = QuantizedOPTModel(org_model.model, **quant_params)

        # quantize head depending on the quant setup (+ other settings)
        if quant_setup == "fp32_head":
            self.lm_head = org_model.lm_head
```

## 6. Read the reported outlier statistics

Section 4.1 ([p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/hu24a/hu24a.pdf#page=8)) describes an average over OPT output components. The implementation registers hooks for unquantized validation and reduces a particular list of outputs ([OutEffHop/validate_clm.py, L517–L537](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L517-L537)).

[OutEffHop/validate_clm.py, L540–L547](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L540-L547) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
    ACT_KEYS = [
        "model.decoder.final_layer_norm",
        *[f"model.decoder.layers.{j}" for j in range(num_layers)],
        *[f"model.decoder.layers.{j}.fc2" for j in range(num_layers)],
        *[f"model.decoder.layers.{j}.final_layer_norm" for j in range(num_layers)],
        *[f"model.decoder.layers.{j}.self_attn.out_proj" for j in range(num_layers)],
        *[f"model.decoder.layers.{j}.self_attn_layer_norm" for j in range(num_layers)],
    ]
```

Each captured output is flattened after its first dimension. The loop averages row infinity norms at each selected name ([OutEffHop/validate_clm.py, L555–L579](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L555-L579)). A flattened feed-forward tensor can have token rows where a block output has sequence rows. The reported maximum compares the resulting per-name means, so an extreme single element need not become the reported number.

[OutEffHop/validate_clm.py, L581–L586](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L581-L586) · commit `ca8aa2931fdaf1c60845557b6d9b7152b4d46163`

```python
                    if batch_idx <= 100:
                        kurt = kurtosis(x)
                        if not name in act_kurtoses:
                            act_kurtoses[name] = AverageMeter()
                        for v in kurt:
                            act_kurtoses[name].update(v.item())
```

Kurtosis uses at most batches 0 through 100 inclusive. The helper divides the fourth central moment by the fourth power of the sample standard deviation plus `1e-6`, without subtracting three ([OutEffHop/transformers_language/utils.py, L9–L20](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/transformers_language/utils.py#L9-L20)). The final average gives each recorded name one vote ([OutEffHop/validate_clm.py, L599–L621](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L599-L621)). Both runs gather loss and compute perplexity from the mean. The output is a metrics JSON file ([OutEffHop/validate_clm.py, L588–L597](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L588-L597), [OutEffHop/validate_clm.py, L631–L636](https://github.com/MAGICS-LAB/OutEffHop/blob/ca8aa2931fdaf1c60845557b6d9b7152b4d46163/OutEffHop/validate_clm.py#L631-L636)).

**Verification limits.** This is a static trace of the OPT branch and its helper functions. The two example commands do not provide the three-seed averages and deviations described in Section 4.1. No model, downloaded code or benchmark was run. The runtime score dtype, checkpoint identity, numerical results and other architectures remain unverified.
