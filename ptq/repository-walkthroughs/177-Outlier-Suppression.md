# Outlier Suppression | Which errors does token-wise clipping see?

**Xiuying Wei, Yunchen Zhang, Xiangguo Zhang, Ruihao Gong, Shanghang Zhang, Qi Zhang, Fengwei Yu and Xianglong Liu.** *Outlier Suppression: Pushing the Limit of Low-bit Transformer Language Models*, NeurIPS 2022. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf) · [Pinned source](https://github.com/wimh966/outlier_suppression/tree/ae5b5b48e781cd55631128d8ecd746198e6839e4)

The BERT example moves a large LayerNorm multiplier out of the tensor that will be rounded, then uses token extrema to choose activation ranges. One detail changes how to interpret its calibration loss. The solver measures weight ranges first, switches weight rounding off during both stages of activation calibration and enables both kinds of rounding for validation.

**Source boundary.** The checkout is `ptq/codebases/git-clones/wimh966/outlier_suppression/HEAD` at commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`. The release identifies its fine-tuned FP32 models and software versions ([readme.md, L14–L20](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/readme.md#L14-L20)). The path below follows the CoLA post-training quantization (PTQ) example. The README describes the quantization-aware training (QAT) code as still being organized ([readme.md, L83–L84](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/readme.md#L83-L84)).

## 1. Fix the model and the calibration target

**Main body.** Section 5.1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=7)) specifies 256 calibration examples. Table 4 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=8)) separates weight, embedding and activation precision and reports Matthews correlation for CoLA. The example in [readme.md, L48–L52](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/readme.md#L48-L52) enters the `twc_fine_gamma/cola` directory and dispatches the GLUE solver with the adjacent configuration ([exp/bert_ptq/twc_fine_gamma/cola/run.sh, L1–L3](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/exp/bert_ptq/twc_fine_gamma/cola/run.sh#L1-L3)).

[exp/bert_ptq/twc_fine_gamma/cola/config.yaml, L1–L10](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/exp/bert_ptq/twc_fine_gamma/cola/config.yaml#L1-L10) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```yaml
quant:
    is_remove_padding: True
    ln:
        delay: True
    a_qconfig:
        quantizer: LSQPlusFakeQuantize
        observer: AvgPruneMinMaxObserver
        bit: 6
        symmetric: False
        ch_axis: -1
```

[exp/bert_ptq/twc_fine_gamma/cola/config.yaml, L11–L17](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/exp/bert_ptq/twc_fine_gamma/cola/config.yaml#L11-L17) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```yaml
    w_qconfig:
        quantizer: FixedFakeQuantize
        observer: MinMaxObserver
        bit: 6
        symmetric: True
        ch_axis: 0
    calibrate: 256
```

The defaults give a single asymmetric activation grid per quantizer and symmetric grids along weight axis zero. BERT wraps all three embedding tables, so the weight rule gives each embedding row its own scale ([quant_transformer/model/quant_bert.py, L45–L61](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L45-L61), [quant_transformer/quantization/quantized_module.py, L75–L100](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/quantized_module.py#L75-L100)). The configuration requests fixed padding to length 128, seed 42, evaluation batches of 32 and no task training ([exp/bert_ptq/twc_fine_gamma/cola/config.yaml, L18–L28](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/exp/bert_ptq/twc_fine_gamma/cola/config.yaml#L18-L28), [exp/bert_ptq/twc_fine_gamma/cola/config.yaml, L44–L55](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/exp/bert_ptq/twc_fine_gamma/cola/config.yaml#L44-L55)). The checkpoint and cache point at local paths. The spelling `Fasle` for authentication is a nonempty YAML string, which the loader's truth test interprets as enabled ([exp/bert_ptq/twc_fine_gamma/cola/config.yaml, L34–L42](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/exp/bert_ptq/twc_fine_gamma/cola/config.yaml#L34-L42), [quant_transformer/solver/utils/glue_utils.py, L24–L40](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/utils/glue_utils.py#L24-L40), [quant_transformer/solver/utils/glue_utils.py, L56–L84](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/utils/glue_utils.py#L56-L84)).

The solver loads the task and classifier, prepares training and validation splits, moves the model to CUDA and passes a wrapped copy to the Trainer ([quant_transformer/solver/ptq_glue_quant.py, L141–L153](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L141-L153), [quant_transformer/solver/ptq_glue_quant.py, L180–L195](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L180-L195), [quant_transformer/solver/ptq_glue_quant.py, L212–L226](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L212-L226)). The wrapper defaults to the academic backend. Its fake quantizers start with both observation and rounding switched off ([quant_transformer/solver/quant_model.py, L31–L50](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/quant_model.py#L31-L50), [quant_transformer/quantization/fake_quant.py, L17–L26](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/fake_quant.py#L17-L26)).

[quant_transformer/solver/ptq_glue_quant.py, L227–L232](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L227-L232) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    if getattr(config, 'quant', None):
        cali_data = train_datasets.shuffle().select(range(config.quant.calibrate))
        fp_input, fp_output = prepare_input_output(trainer, cali_data)
        if config.quant.ln.delay:
            from gamma_migration import delay_ln
            trainer.model = delay_ln(trainer.model, config.quant, config.model)
```

[quant_transformer/solver/ptq_glue_quant.py, L100–L106](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L100-L106) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
            tmp = {}
            for k, v in p.items():
                tmp[k] = v.cuda()
            del tmp['labels']
            output = trainer.model(**tmp)[0].detach()
            fp_input.append(tmp)
            fp_output.append(output)
```

The reference comes from the wrapped model before gamma migration. Removing labels makes the first output the class logits, avoiding the supervised loss branch ([quant_transformer/model/quant_bert.py, L649–L674](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L649-L674)). All subsequent comparisons reuse these cached CUDA batches and logits. They include any numerical change made by replacing the normalization itself.

## 2. Follow both consumers of a LayerNorm output

**Main body.** Section 3.1 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=3), [p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=4)) identifies LayerNorm's learned multiplier as an amplifier of large coordinates. Section 4.1, Eqs. (4)–(5) and Figure 3 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=5)) split the normalized representation into `x′ = normalized(x) + β / γ` and `γ ⊙ x′`. Quantization moves to `x′`. A downstream matrix absorbs the diagonal scaling across its input columns, while the shortcut still needs that scaling before addition.

[quant_transformer/model/util_layernorm.py, L26–L30](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/util_layernorm.py#L26-L30) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
        self.layernorm = nn.LayerNorm(org_module.normalized_shape, elementwise_affine=False)
        tmp = (org_module.bias.data / org_module.weight.data).detach().clone()
        self.bias = torch.nn.Parameter(tmp)
        if self.qoutput:
            self.layernorm_post_act_fake_quantize = Quantizer(None, a_qconfig)
```

[quant_transformer/model/util_layernorm.py, L32–L37](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/util_layernorm.py#L32-L37) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    def forward(self, hidden_states, observation_mask=None):
        hidden_states = self.layernorm(hidden_states)
        hidden_states += self.bias
        if self.qoutput:
            hidden_states = self.layernorm_post_act_fake_quantize(hidden_states, observation_mask, 1)
        return hidden_states
```

The new layer has no affine parameters of its own. The separate bias is added before fake quantization. Equivalence requires nonzero gamma coordinates and identical normalization conventions. The replacement divides directly and omits the old layer's `eps` argument. If the old epsilon differs from the constructor default, the two floating outputs can differ before rounding, especially at low variance.

For each BERT block, the solver queues a group of three projection matrices for the input to attention, then the first feed-forward matrix for the attention output ([quant_transformer/solver/gamma_migration.py, L8–L20](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/gamma_migration.py#L8-L20)). It records the last encountered quantized LayerNorm and waits until the next `GammaResidual` to replace it ([quant_transformer/solver/gamma_migration.py, L55–L76](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/gamma_migration.py#L55-L76)).

[quant_transformer/solver/gamma_migration.py, L68–L73](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/gamma_migration.py#L68-L73) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
                replace_module(last_layernorm[0], new_module)
                module.set_gamma(old_module.layernorm.weight.data)
                for w in weight_modules[cnt]:
                    w.weight.data *= old_module.layernorm.weight.data.detach().clone()
                cnt += 1
                last_layernorm = None
```

[quant_transformer/model/util_layernorm.py, L49–L52](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/util_layernorm.py#L49-L52) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    def forward(self, input, hidden_states):
        if self.mul_gamma:
            input = input * self.gamma
        return input + hidden_states
```

The first pair connects the embedding LayerNorm to query, key and value and to the attention shortcut. The next pair connects the attention LayerNorm to the feed-forward input and its shortcut. This pairing relies on module registration order, visible in [quant_transformer/model/quant_bert.py, L202–L216](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L202-L216), [quant_transformer/model/quant_bert.py, L287–L315](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L287-L315) and [quant_transformer/model/quant_bert.py, L468–L475](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L468-L475). The last encoder output has no following residual to trigger migration. The classifier's BERT wrapper also disables quantization at that last encoder output ([quant_transformer/model/quant_bert.py, L352–L363](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L352-L363), [quant_transformer/model/quant_bert.py, L597–L610](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L597-L610)). The pooler separately quantizes the first token it selects ([quant_transformer/model/quant_bert.py, L431–L450](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L431-L450)).

## 3. Calibrate migrated weights once

**Main body.** Section 4.1 and Table 2 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=6)) examine the effect of moving gamma into weights. A faithful comparison has to measure their ranges after the column rescaling.

[quant_transformer/solver/ptq_glue_quant.py, L234–L239](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L234-L239) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
        enable_calibration_woquantization(trainer.model, quantizer_type='weight_fake_quant')
        calibrate(trainer, [fp_input[0]])
        if 'PruneMinMaxObserver' in config.quant.a_qconfig.observer:
            disable_all(trainer.model)
            set_observer_name(trainer.model)
            token_wise_clipping.token_wise_clipping(trainer, fp_input, fp_output, config)
```

The weight pass activates observers for modules named `weight_fake_quant` and disables rounding across the model ([quant_transformer/quantization/state.py, L7–L19](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/state.py#L7-L19)). The first batch exercises the operators. Their observers see entire static weight matrices, including the embedding tables, so repeated examples are unnecessary for those ranges. The channel observer reduces each row independently and the fixed quantizer stores scale and zero point as buffers ([quant_transformer/quantization/observer.py, L130–L145](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L130-L145), [quant_transformer/quantization/fake_quant.py, L100–L116](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/fake_quant.py#L100-L116)).

[quant_transformer/quantization/observer.py, L110–L113](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L110-L113) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
        if self.symmetric:
            max_val_pos = torch.max(-min_val_neg, max_val_pos)
            scale = max_val_pos / (float(quant_max - quant_min) / 2)
            scale = torch.max(scale, self.eps)
```

With signed six-bit endpoints −32 and 31, the divisor is 31.5 and the zero point stays zero ([quant_transformer/quantization/observer.py, L31–L38](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L31-L38), [quant_transformer/quantization/observer.py, L101–L109](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L101-L109)). The call to `disable_all` leaves the calibrated values in place while disabling both flags ([quant_transformer/quantization/state.py, L56–L69](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/state.py#L56-L69)). Thus this pass determines the grid used later, without adding weight error to the next search.

## 4. Turn token extrema into a tensor grid

**Main body.** Section 4.2, Eqs. (7)–(8) and Figure 4 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=6)) take the maximum and minimum across each token's embedding and use their quantiles to set the clipping limits. The implementation adds three choices that affect the result.

First, the wrapper sums the attention mask to get a length per sequence ([quant_transformer/model/quant_bert.py, L631–L646](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L631-L646)). The observer moves the sequence axis into position one, flattens any remaining head dimensions and keeps a prefix of that length ([quant_transformer/quantization/observer.py, L72–L84](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L72-L84)). This handles right padding. An interior mask or left padding would make a length insufficient to identify the valid positions.

[quant_transformer/quantization/observer.py, L50–L56](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L50-L56) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    def quantile_range(self, x, percentile):
        upper = torch.quantile(x.abs(), percentile)
        return -upper, upper

    def cac_thres(self, token_min, token_max):
        _, upper = self.quantile_range(token_max, self.percentile)
        lower, _ = self.quantile_range(token_min, self.percentile)
```

[quant_transformer/quantization/observer.py, L61–L70](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L61-L70) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    def prune_token(self, value):   # try batch first
        if 'attention_probs' in self.name:
            return value
        token_max, _ = value.max(1)
        token_min, _ = value.min(1)
        indice_lower, indice_upper = self.cac_thres(token_min, token_max)
        upper = token_max[indice_upper].max()
        lower = token_min[indice_lower].min()
        value = torch.clip(value, max=upper, min=lower)
        return value
```

Second, the threshold uses the absolute values of the upper and lower representatives separately. Each side then chooses an observed extremum among the survivors ([quant_transformer/quantization/observer.py, L57–L59](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L57-L59)). With token maxima 1, 2 and 10 at percentile 0.75, linear interpolation yields 6. The largest surviving maximum is 2. That second operation changes the upper bound even if all maxima are positive. Attention probabilities bypass this pruning step, though the attention module still calls their activation quantizer before multiplying by values ([quant_transformer/model/quant_bert.py, L175–L187](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/model/quant_bert.py#L175-L187)).

[quant_transformer/quantization/observer.py, L232–L236](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L232-L236) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
            self.min_val = self.min_val * self.cnt + min_val_cur
            self.max_val = self.max_val * self.cnt + max_val_cur
        self.cnt += 1
        self.min_val /= self.cnt
        self.max_val /= self.cnt
```

Third, the observer averages the resulting bounds across batches, giving each batch equal weight ([quant_transformer/quantization/observer.py, L214–L237](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L214-L237)). A pooled quantile over the calibration set could differ. The asymmetric conversion expands the interval to include zero, divides its width by 63, floors the scale at epsilon and rounds and clamps the zero point ([quant_transformer/quantization/observer.py, L101–L119](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/observer.py#L101-L119)). The token statistics inform a tensor-wide grid. Inference needs no table indexed by token identity.

## 5. Pick a single percentile by logit error

**Main body.** Equation (6) ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=6)) measures squared error at the model output. The coarse stage on [p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=7) returns the starting scale for optimization. Every candidate in the GLUE path receives two complete passes over the same data.

[quant_transformer/solver/token_wise_clipping.py, L54–L62](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L54-L62) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    for i in range(iters):
        set_ratio(trainer.model, 1.0 - step * i)
        calibrate(trainer.model, fp_input)
        enable_quantization(trainer.model)
        cur_loss = calibrate(trainer.model, fp_input, fp_output)
        logger.info('the ratio is {}, the loss is {}'.format(1.0 - step * i, cur_loss))
        if loss > cur_loss:
            loss = cur_loss
            p = i
```

Setting a candidate resets the activation observers' counts and disables activation rounding. The local `enable_quantization` then selects activation modules only ([quant_transformer/solver/token_wise_clipping.py, L12–L26](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L12-L26)). The code sums batch means of squared logit differences ([quant_transformer/solver/token_wise_clipping.py, L29–L36](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L29-L36), [quant_transformer/solver/token_wise_clipping.py, L65–L69](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L65-L69)). Equal-sized batches give the same ranking as a sum of squared errors. The strict inequality retains the first tied minimum. The winner is observed once again to populate all the scales. A common percentile can yield very different ranges at different sites.

The six-bit search spans 0.3 in the parameter table. With 32 examples and 128 positions, the step is 0.01 and the loop tries 30 values from 1.00 through 0.71 ([quant_transformer/solver/token_wise_clipping.py, L111–L128](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L111-L128), [quant_transformer/solver/token_wise_clipping.py, L139–L146](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L139-L146)). Under a single-device, eight-batch assumption, the two passes per candidate plus one final observation pass require 488 model forwards. This count excludes the reference, weight observation, fine stage and validation.

## 6. Tune the grid, then change what gets rounded

**Main body.** Equation (9) ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/6f6db140de9c9f111b12ef8a216320a9-Paper-Conference.pdf#page=7)) describes a gradient update on step size. The solver's LSQ+ branch supplies defaults of three epochs and an initial learning rate of `10⁻⁵` when the quantization configuration omits `learn` ([quant_transformer/solver/ptq_glue_quant.py, L239–L246](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L239-L246)). The Trainer's task learning rate is separate.

[quant_transformer/solver/token_wise_clipping.py, L78–L86](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L78-L86) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
        if isinstance(module, QuantizeBase) and 'act' in name:
            module.enable_fake_quant()
            module.disable_observer()
            if isinstance(module, LSQPlusFakeQuantize):
                para.append(module.scale)
                para.append(module.zero_point)
            elif isinstance(module, LSQFakeQuantize):
                para.append(module.scale)
    opt = torch.optim.Adam(para, lr=config_quant_learn['lr'])
```

The routine first disables everything ([quant_transformer/solver/token_wise_clipping.py, L72–L77](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L72-L77)). Adam then updates activation scales and zero points with cosine annealing, using the same cached targets ([quant_transformer/solver/token_wise_clipping.py, L87–L107](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/token_wise_clipping.py#L87-L107)). This gives 24 updates in the eight-batch example. No task labels or model weights enter the optimizer's parameter list. On the per-tensor path, the forward pass enforces positive scale and bounded zero point, with gradient factor `1 / √(63 · X.numel())` ([quant_transformer/quantization/fake_quant.py, L178–L209](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/fake_quant.py#L178-L209)).

[quant_transformer/quantization/util_quant.py, L49–L55](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/util_quant.py#L49-L55) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    zero_point = (zero_point.round() - zero_point).detach() + zero_point
    scale = grad_scale(scale, grad_factor)
    zero_point = grad_scale(zero_point, grad_factor)
    x_int = round_ste(x / scale) + zero_point
    x_quant = torch.clamp(x_int, quant_min, quant_max)
    x_dequant = (x_quant - zero_point) * scale
    return x_dequant
```

This function returns a reconstructed floating tensor. The detached differences in rounding and gradient scaling let gradients flow through discrete choices ([quant_transformer/quantization/util_quant.py, L4–L8](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/util_quant.py#L4-L8), [quant_transformer/quantization/util_quant.py, L70–L71](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/util_quant.py#L70-L71)).

[quant_transformer/solver/ptq_glue_quant.py, L249–L253](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L249-L253) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    if training_args.do_eval:
        if getattr(config, 'quant', None):
            enable_quantization(trainer.model)
        torch.cuda.empty_cache()
        evaluate(trainer, eval_datasets)
```

This call resolves to the imported state helper ([quant_transformer/solver/ptq_glue_quant.py, L21–L26](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L21-L26), [quant_transformer/quantization/state.py, L41–L53](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/state.py#L41-L53)). Its broader name filter also enables weight fake quantization. The linear operator receives reconstructed weights from a channel-wise quantizer ([quant_transformer/quantization/fake_quant.py, L117–L126](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/fake_quant.py#L117-L126), [quant_transformer/quantization/util_quant.py, L18–L26](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/util_quant.py#L18-L26)).

[quant_transformer/quantization/quantized_module.py, L71–L72](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/quantization/quantized_module.py#L71-L72) · commit `ae5b5b48e781cd55631128d8ecd746198e6839e4`

```python
    def forward(self, input):
        return F.linear(input, self.weight_fake_quant(self.weight), self.bias)
```

The validation path takes class argmax, computes the GLUE metric and saves metrics ([quant_transformer/solver/ptq_glue_quant.py, L195–L204](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L195-L204), [quant_transformer/solver/ptq_glue_quant.py, L117–L127](https://github.com/wimh966/outlier_suppression/blob/ae5b5b48e781cd55631128d8ecd746198e6839e4/quant_transformer/solver/ptq_glue_quant.py#L117-L127)). It ends with simulated precision in ordinary floating operators. The example supplies neither a packed six-bit deployment artifact nor a reload test for one.

**Verification limits.** This comparison follows the BERT CoLA PTQ path in the pinned source. The percentile and forward counts are arithmetic consequences of the stated settings. The checkpoint, data selection, effect of LayerNorm epsilon, final Matthews correlation, timing and other model families remain unverified. No downloaded code was executed.
