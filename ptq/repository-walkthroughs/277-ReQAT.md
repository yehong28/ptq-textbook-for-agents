# ReQAT | Which reasoning decisions receive the entropy loss?

**Janghwan Lee et al.** *ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training*, ICML 2026. [Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf) · [Pinned source](https://github.com/aiha-lab/ReQAT/tree/55038ae6ac807a33f9192a25a03f54a03789d21e)

A model can preserve its most likely next token while becoming more likely to sample something else. Section 3.3 ([p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=4)) measures this increase in tail probability at confident decisions. ReQAT revisits the same reasoning traces during quantization-aware training (QAT), penalizes entropy selectively and changes how keys are represented before cache quantization. The three mechanisms enter at different times.

**Source boundary.** The checkout is `ptq/codebases/git-clones/aiha-lab/ReQAT/55038ae6ac807a33f9192a25a03f54a03789d21e` at commit `55038ae6ac807a33f9192a25a03f54a03789d21e`. This trace follows the R1-Qwen-14B scripts with NVFP4 weights and activations and an E1M2 cache. The release identifies its coverage as the core research implementation ([README.md, L7–L12](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/README.md#L7-L12)). Its accuracy and throughput examples use different model paths.

## 1. Trace alignment starts before either training job

**Main body.** Section 4.1 and Figures 3–4 ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=5)) require the second stage to reuse a subset of traces *encountered* in the first. The generator constructs a prompt and response, appends EOS and zeros the prompt positions of the completion mask ([training/reqat/dataset/gen_openthought_dataset.py, L15–L27](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/dataset/gen_openthought_dataset.py#L15-L27)). The README describes an 89,000-example dataset ([README.md, L83–L91](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/README.md#L83-L91)). The generator contains a consequential integer division.

[training/reqat/dataset/gen_openthought_dataset.py, L30–L33](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/dataset/gen_openthought_dataset.py#L30-L33) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
raw_train = load_dataset("open-thoughts/OpenThoughts3-1.2M", split="train")
raw_train = raw_train.filter(has_boxed) # 325K
raw_train = raw_train.filter(lambda x: x["domain"] == "math") # 850K = 53K * 16
raw_train = raw_train.shuffle(seed=42).select(range(int(89000//16)))
```

The selection contains **5,562 rows** despite the output name ([training/reqat/dataset/gen_openthought_dataset.py, L39–L43](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/dataset/gen_openthought_dataset.py#L39-L43)). The file contains only a training split. The supplied configuration enables step evaluation, so the loader creates a 10% test split with seed 42 ([training/reqat/configs/sft_full_linears.yaml, L40–L46](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/configs/sft_full_linears.yaml#L40-L46), [training/reqat/utils.py, L40–L50](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/utils.py#L40-L50)). Both launchers use this same directory, use the full-linears configuration and request a learning rate of 0.00001 ([training/reqat/scripts/sft.sh, L5–L16](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/scripts/sft.sh#L5-L16), [training/reqat/scripts/qat.sh, L5–L23](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/scripts/qat.sh#L5-L23)). Completion-only loss and a maximum length of 25,000 are configured in [training/reqat/configs/sft_full_linears.yaml, L21–L32](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/configs/sft_full_linears.yaml#L21-L32).

[training/reqat/scripts/sft.sh, L5–L7](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/scripts/sft.sh#L5-L7) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```bash
for lr in 1e-5; do
for epoch in 0.25; do
output_dir=r1-qwen-14b-sft-$lr-ot3-math-89k-epoch$epoch
```

[training/reqat/scripts/qat.sh, L5–L7](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/scripts/qat.sh#L5-L7) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```bash
for lr in 1e-5; do
for epoch in 0.0625; do
model_path=r1-qwen-14b-sft-1e-5-ot3-math-89k-epoch0.25-daroc
```

The requested 0.25 and 0.0625 epochs preserve the paper's 4:1 budget ratio. Actual token counts depend on sequence lengths, truncation and batching. Reusing a directory establishes a common pool. Establishing the stronger subset claim for fractional epochs would require the sampler order or the consumed row IDs from each job. The scripts do not materialize those IDs as a separate second-stage dataset.

## 2. Q-FIT calibrates on a separate corpus

**Main body.** Section 4.3, Equation (2) ([p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=6)), scales queries and keys reciprocally before rotary position embedding (RoPE), then subtracts a fixed key vector after rotation. A common scale for the two members of a rotary pair commutes with that rotation. Subtracting the same vector from every key adds the same constant to every logit in a query row. Both preserve the exact softmax attention output before rounding.

[scripts/quantization/daroc.sh, L1–L6](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/scripts/quantization/daroc.sh#L1-L6) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```bash
model=$2
CUDA_VISIBLE_DEVICES=$1 python -m methods.daroc.run_daroc \
    --model $model \
    --n_samples 256 \
    --seqlen 512 \
    --save_qmodel_path $model-daroc
```

The wrapper sets 256 and 512 but leaves the corpus to the parser. Its default is `pileval`, which takes a local Pile validation path ([methods/daroc/run_daroc.py, L72–L74](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/run_daroc.py#L72-L74), [methods/daroc/pre_quant.py, L98–L104](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/pre_quant.py#L98-L104), [methods/daroc/calib_data.py, L5–L10](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/calib_data.py#L5-L10)). Appendix D ([p. 20](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=20)) specifies WikiText-2 for Q-FIT. There is also a counting difference. The default loader selects up to 256 nonempty records of at most 512 tokens, concatenates them, and returns complete 512-token chunks, dropping the remainder ([methods/daroc/calib_data.py, L13–L30](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/calib_data.py#L13-L30)). The number of complete chunks can be smaller than 256.

The layer loop hooks the Q, K and V projection outputs. It propagates the layer output before fitting this layer's transform, collects rotary coefficients separately and then applies the winning parameters ([methods/daroc/pre_quant.py, L214–L219](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/pre_quant.py#L214-L219), [methods/daroc/pre_quant.py, L256–L265](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/pre_quant.py#L256-L265), [methods/daroc/pre_quant.py, L269–L290](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/pre_quant.py#L269-L290), [methods/daroc/pre_quant.py, L296–L311](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/pre_quant.py#L296-L311)). The initial scale pools absolute maxima over tokens and pairs, repeats the result for each query sharing the KV head, and floors both scales at 0.00001 ([methods/daroc/auto_scale.py, L82–L97](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L82-L97)).

[methods/daroc/auto_scale.py, L99–L101](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L99-L101) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
    k_shift = key_states.mean(0).view(1, -1, 1, head_dim) # [1, head, 1, head_dim]

    attn_score_ref = attention(query_states, key_states, value_states, n_rep, head_dim, cos, sin)
```

The **shift template is a pre-RoPE mean** in this code. The variable still holds the flattened projection output. Section 4.3 and Appendix Algorithm 1, lines 14–15 ([p. 18](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=18)), specify a mean of rotated keys. Taking a mean before position-dependent rotations generally gives a different vector. The subtraction itself occurs after rotation in both versions.

## 3. The search compares attention outputs

The calibration quantizer uses E1M2 blocks of 16 with E4M3 scales ([methods/daroc/auto_scale.py, L187–L201](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L187-L201)). The nested loops test 400 combinations. Each exponent and shift fraction is chosen from 0, 0.05, …, 0.95. A strict improvement replaces the current best, so exact ties favor the first candidate ([methods/daroc/auto_scale.py, L103–L127](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L103-L127)).

[methods/daroc/auto_scale.py, L109–L115](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L109-L115) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
            new_k_scale = k_scale.pow(scale_ratio/20)
            new_q_scale = q_scale.pow(scale_ratio/20)
            new_k_shift = k_shift*shift_ratio/20
            new_key_states = key_states.clone()/new_k_scale
            new_query_states = query_states.clone()*new_q_scale.unsqueeze(0)
            attn_score_new = attention(new_query_states, new_key_states, value_states, n_rep, head_dim, cos, sin, quantizer, new_k_shift)
            err = (attn_score_ref-attn_score_new).pow(2).mean().item()
```

The helper rotates the scaled projections, subtracts the shift, and quantizes K and V ([methods/daroc/auto_scale.py, L57–L71](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L57-L71)). Its return value resolves a distinction between Figure 3's description of logit error and Algorithm 1's output error.

[methods/daroc/auto_scale.py, L72–L75](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L72-L75) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
    attn_weights = torch.matmul(q, k.transpose(2, 3))
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_score = torch.matmul(attn_weights, v)
    return attn_score
```

The MSE compares value-weighted attention outputs. This proxy uses the full score matrix without an explicit causal mask or division by √d. The ranking of candidate transformations can therefore differ from that of the model's causal attention. For the selected candidate, FP32 temporary tensors divide K weights and biases and multiply Q weights and biases before restoring their dtypes ([methods/daroc/auto_scale.py, L147–L178](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L147-L178)). The shift remains a separate buffer. The save path reapplies the scales to a fresh model and writes `k_shift_dict.pt` alongside the checkpoint ([methods/daroc/auto_scale.py, L222–L234](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/auto_scale.py#L222-L234), [methods/daroc/run_daroc.py, L35–L61](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/methods/daroc/run_daroc.py#L35-L61)).

## 4. Training uses different FP4 formats at two boundaries

The QAT command loads the calibrated model and requests the shift file along with its ModelOpt preset ([training/reqat/scripts/qat.sh, L18–L24](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/scripts/qat.sh#L18-L24)). The entry point chooses `SEMTrainer`, registers the shift callback and saves after training ([training/reqat/sft.py, L127–L158](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/sft.py#L127-L158)). ModelOpt resolves the named configuration and can install quantizers lazily at the first training or prediction step ([training/modelopt/torch/quantization/plugins/transformers_trainer.py, L135–L142](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/modelopt/torch/quantization/plugins/transformers_trainer.py#L135-L142), [training/modelopt/torch/quantization/plugins/transformers_trainer.py, L192–L214](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/modelopt/torch/quantization/plugins/transformers_trainer.py#L192-L214), [training/modelopt/torch/quantization/plugins/transformers_trainer.py, L225–L235](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/modelopt/torch/quantization/plugins/transformers_trainer.py#L225-L235)).

[training/modelopt/torch/quantization/config.py, L684–L689](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/modelopt/torch/quantization/config.py#L684-L689) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
        "*[kv]_bmm_quantizer": {
            "num_bits": (1, 2),
            "block_sizes": {-1: 16, "type": "dynamic", "scale_bits": (4, 3)},
            "axis": None,
            "enable": True,
        },
```

Weights and inputs use E2M1. The K and V attention operands instead use E1M2 with the same block length and scale format ([training/modelopt/torch/quantization/config.py, L670–L693](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/modelopt/torch/quantization/config.py#L670-L693)). This distinction implements the NVFP4 setting described at the end of Section 4.3. The callback runs at training start, unwraps the model, patches the attention class and installs the saved shifts ([training/reqat/k_shift_attention.py, L295–L321](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/k_shift_attention.py#L295-L321)). Its log message alone does not establish that lazy quantization has already happened.

[training/reqat/k_shift_attention.py, L121–L124](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/k_shift_attention.py#L121-L124) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
        wrapped_rope = create_rope_wrapper_with_k_shift(original_rope, self.k_shift)
        
        # Temporarily replace apply_rotary_pos_emb
        module.apply_rotary_pos_emb = wrapped_rope
```

The wrapper calls the original rotary function before subtraction ([training/reqat/k_shift_attention.py, L55–L67](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/k_shift_attention.py#L55-L67)). ModelOpt then intercepts the attention interface and applies the configured operand quantizers before dispatch ([training/modelopt/torch/quantization/plugins/huggingface.py, L60–L69](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/modelopt/torch/quantization/plugins/huggingface.py#L60-L69), [training/modelopt/torch/quantization/plugins/huggingface.py, L87–L118](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/modelopt/torch/quantization/plugins/huggingface.py#L87-L118)). The order matters because subtracting a shared vector changes rounding even when it would leave unquantized attention unchanged.

## 5. The threshold is a rank, and its weights are detached

**Main body.** Section 4.2 and Equation (1) ([p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=5), [p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=6)) add a weighted sum of token entropies to supervised loss. The launcher overrides the parser's threshold and coefficient defaults ([training/reqat/sft.py, L79–L94](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/sft.py#L79-L94)).

[training/reqat/scripts/qat.sh, L12–L14](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/scripts/qat.sh#L12-L14) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```bash
    --sem \
    --entropy_threshold 0.75 \
    --lambda_sem 0.1 \
```

The training hook installs a custom loss and temporarily removes it during evaluation ([training/reqat/custom_trainer.py, L65–L79](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/custom_trainer.py#L65-L79)). The loss converts logits to FP32, shifts labels by one token, computes predictive entropy over the full vocabulary and excludes labels equal to −100. Cross-entropy is summed over valid targets and divided by the provided item count ([training/reqat/custom_trainer.py, L23–L48](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/custom_trainer.py#L23-L48)).

[training/reqat/custom_trainer.py, L50–L57](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/custom_trainer.py#L50-L57) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
            with torch.no_grad():
                k = max(int(valid_entropy.numel() * self.entropy_threshold), 1)
                threshold_entropy = -torch.topk(-valid_entropy, k).values.min()
                min_entropy = valid_entropy.min()
                sem_weights = torch.clamp(
                    1.0 - (valid_entropy - min_entropy) / (threshold_entropy - min_entropy + 1e-12),
                    min=0.0,
                )
```

For eight valid targets, k is six. The sixth smallest entropy defines the cutoff. A token at the minimum has weight one, a token halfway to the cutoff has weight about one half, and the upper tail receives zero. These ranks are computed over valid positions passed to this loss invocation. There is no cross-rank percentile reduction here.

[training/reqat/custom_trainer.py, L59–L63](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/custom_trainer.py#L59-L63) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
            sem_loss = (valid_entropy * sem_weights).sum() * self.lambda_sem / num_items_in_batch
        else:
            sem_loss = 0.0

        return ce_loss + sem_loss
```

The entropy itself remains differentiable. The detached weights act as fixed coefficients for this backward pass. Differentiating through the linear weighting formula would produce an additional derivative term. The regularizer shares the cross-entropy denominator, so its strength also depends on how many tokens receive appreciable weight.

## 6. Accuracy and throughput use distinct exports

The conversion command in [training/reqat/scripts/qat.sh, L24–L24](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/scripts/qat.sh#L24-L24) loads the QAT checkpoint and shift tensors, applies a fake quantizer to projection weights, and records the custom Qwen architecture and KV format in the saved configuration ([training/reqat/convert_fake_mxfp4_weight_only.py, L64–L98](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/convert_fake_mxfp4_weight_only.py#L64-L98), [training/reqat/convert_fake_mxfp4_weight_only.py, L164–L190](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/convert_fake_mxfp4_weight_only.py#L164-L190), [training/reqat/convert_fake_mxfp4_weight_only.py, L202–L229](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/training/reqat/convert_fake_mxfp4_weight_only.py#L202-L229)). The inference driver registers those custom models and passes the sampling settings into vLLM ([inference.py, L15–L16](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/inference.py#L15-L16), [inference.py, L77–L95](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/inference.py#L77-L95)). The Qwen path constructs its E1M2 cache quantizer from the configuration ([vllm_custom/model_executor/fake_quantized_models/qwen2_fake_quantized_modelopt.py, L234–L260](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/vllm_custom/model_executor/fake_quantized_models/qwen2_fake_quantized_modelopt.py#L234-L260)).

[vllm_custom/model_executor/fake_quantized_models/qwen2_fake_quantized_modelopt.py, L270–L276](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/vllm_custom/model_executor/fake_quantized_models/qwen2_fake_quantized_modelopt.py#L270-L276) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
        q, k = self.rotary_emb(positions, q, k)
        if self.shift_k:
            k = k-self.k_shift.view(1,-1)
        if self.kv_quant:
            k = self.kv_quantizer(k)
            v = self.kv_quantizer(v)
        attn_output = self.attn(q, k, v)
```

This path reproduces the order of numerical operations for accuracy evaluation. Fake-quantized values alone give no evidence of a packed four-bit cache. For comparison with the throughput claims in Figure 6 ([p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26an/lee26an.pdf#page=8)), the separate TensorRT-LLM exporter clears the fake model metadata and reloads the base architecture. It saves shifts separately and recalibrates with WikiText-2 inputs ([deploy/trtllm/export_nvfp4.py, L29–L54](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/deploy/trtllm/export_nvfp4.py#L29-L54), [deploy/trtllm/export_nvfp4.py, L67–L84](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/deploy/trtllm/export_nvfp4.py#L67-L84)).

[deploy/trtllm/export_nvfp4.py, L20–L26](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/deploy/trtllm/export_nvfp4.py#L20-L26) · commit `55038ae6ac807a33f9192a25a03f54a03789d21e`

```python
def quant_cfg(kv):
    cfg = copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    if kv != "none":
        for k, v in KV_CFG[kv]["quant_cfg"].items():
            if "bmm_quantizer" in k:
                cfg["quant_cfg"][k] = v
    return cfg
```

The deployment guide identifies stock E2M1 KV on B200 and an FP8 KV fallback on DGX Spark ([deploy/trtllm/README.md, L11–L26](https://github.com/aiha-lab/ReQAT/blob/55038ae6ac807a33f9192a25a03f54a03789d21e/deploy/trtllm/README.md#L11-L26)). The exported shift file needs a compatible consumer. Treating this throughput path as identical to the E1M2 accuracy path would conflate cache format, calibration and shift handling.

**Verification limits.** The source comparisons and selection count were checked statically. Dataset availability, actual trace overlap, callback behavior in a distributed run, checkpoint contents, task accuracy and hardware throughput remain unverified. No downloaded code was run.
