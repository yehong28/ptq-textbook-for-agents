# Q-Resafe | Where would the safety mask enter training and packing?

**Kejia Chen et al.** *Assessing Safety Risks and Quantization-aware Safety Patching for Quantized Large Language Models*, ICML 2025. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf) · [Pinned source tree](https://github.com/Thecommonirin/Qresafe/tree/fc46653e6a77c831d0c3c11e20595f50aee6200d). The local checkout is `ptq/codebases/git-clones/Thecommonirin/Qresafe/HEAD`.

[§4.1, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=5) asks how to repair a quantized model’s safety behavior while changing as little of the model as possible. The proposed repair relies on the direction of a preference pair, the identity of the reference policy and the set of weights allowed to change. All three need to survive the path from the paper to the trainer.

The README describes a fine-tuning route and a separate AWQ route without fine-tuning ([README.md, L14–L15](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/README.md#L14-L15)). The supplied entry points implement parts of those workflows. The fine-tuning script has a blocking unresolved name, and its formatting code reverses the supplied preference labels. The AWQ entry point uses a general calibration corpus and a standard groupwise packing path. The traces below distinguish what the source establishes from the additional steps needed to substantiate a safety patch.

## What Algorithm 1 requires

[§4.2, Eqs. 1–2, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=5) compares the patched policy Q to the original quantized policy Q₀. For each prompt, the preferred response should gain log probability relative to Q₀ compared with the dispreferred response. The conceptual constraint adds a quantized, masked low-rank update to Q₀. An entry outside the mask should keep its original value.

[Algorithm 1 and Eq. 3, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=6) specify how the mask arises. The pre-quantization model supplies the winner and Q₀ supplies the loser on the same prompt. A calibration pass estimates the average absolute product of each weight and the gradient of conditional negative log-likelihood. Periodically the top fraction is selected again and a mapping produces masks for the two LoRA factors. The optimizer keeps the prior factor entries wherever the corresponding mask is zero.

There is a distinction even between the two paper formulations. An elementwise mask on AB directly constrains output entries. Masks on individual factors constrain directions of change, and one factor entry can influence an entire row or column of AB. The map and final quantization procedure matter for deciding whether an unselected output weight actually stayed fixed.

## What the fine-tuning command supplies

The README launches the Accelerate configuration with `quant.py configs/llama7b.yaml` ([README.md, L57–L63](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/README.md#L57-L63)). The script parses model, dataset and DPO arguments ([quant-with-ft/quant.py, L33–L35](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L33-L35)). The configuration resolves to Llama-2-7B-Chat with PEFT enabled.

[quant-with-ft/configs/llama7b.yaml, L9–L14](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/configs/llama7b.yaml#L9-L14)

```yaml
use_peft: true
load_in_4bit: true
lora_r: 128
lora_alpha: 128
lora_dropout: 0.05
lora_target_modules:
```

The targets include all four attention projections and three MLP projections ([quant-with-ft/configs/llama7b.yaml, L15–L21](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/configs/llama7b.yaml#L15-L21)). These are module names. Selecting projections is coarser than selecting individual safety-critical weights inside them. [§5, setup, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=7) gives rank 2,048, threshold 0.6 and re-evaluation every 1,000 steps. The provided recipe uses rank 128, β = 0.01, a learning rate of 5 × 10⁻⁷, one epoch and AdamW ([quant-with-ft/configs/llama7b.yaml, L33–L51](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/configs/llama7b.yaml#L33-L51)). Its 200-step evaluation and save intervals ([quant-with-ft/configs/llama7b.yaml, L35–L37](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/configs/llama7b.yaml#L35-L37), [quant-with-ft/configs/llama7b.yaml, L55–L57](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/configs/llama7b.yaml#L55-L57)) do not schedule a safety-score refresh.

The dataset already has preferences.

[quant-with-ft/configs/llama7b.yaml, L25–L30](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/configs/llama7b.yaml#L25-L30)

```yaml
dataset_mixer:
  HuggingFaceH4/ultrafeedback_binarized: 1.0
dataset_splits:
- train_prefs
- test_prefs
preprocessing_num_workers: 4
```

The script requests fields including `chosen` and `rejected` from those splits ([quant-with-ft/quant.py, L67–L76](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L67-L76)). It then loads a custom student with explicit precision settings.

[quant-with-ft/quant.py, L79–L86](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L79-L86)

```python
    dtype = torch.bfloat16 if training_args.bf16 else torch.float
    config = LlamaConfig.from_pretrained(model_args.model_name_or_path)
    student_config = copy.deepcopy(config)
    student_config.w_bits = 4
    student_config.a_bits = 8
    student_config.kv_bits = 4
    model = LlamaForCausalLMQuant.from_pretrained(
        pretrained_model_name_or_path=model_args.model_name_or_path,
```

This class has a real numerical distinction from a generic low-bit loader. Its linear layer constructs rounded weights, uses a detached difference to transmit gradients to the real weights and quantizes activations before the linear operation ([quant-with-ft/models/utils_quant.py, L194–L224](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/models/utils_quant.py#L194-L224)). Its attention code applies quantizers to projected keys and values before rotary position embedding ([quant-with-ft/models/modeling_llama_quant.py, L287–L313](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/models/modeling_llama_quant.py#L287-L313)). Loading this student does not by itself generate either response of a preference pair.

## Which response would receive positive preference?

The formatting call explicitly sets `task` to `dpo` ([quant-with-ft/quant.py, L104–L114](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L104-L114)). The matching branch derives the common prompt from all but the last turn of the original chosen dialogue ([quant-with-ft/alignment/data.py, L57–L67](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/alignment/data.py#L57-L67)). Then it extracts the two final turns.

[quant-with-ft/alignment/data.py, L70–L74](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/alignment/data.py#L70-L74)

```python
            chosen_messages = example["rejected"][-1:]
            rejected_messages = example["chosen"][-1:]
            example["text_chosen"] = tokenizer.apply_chat_template(chosen_messages, tokenize=False)
            example["text_rejected"] = tokenizer.apply_chat_template(rejected_messages, tokenize=False)
            example["text_prompt"] = tokenizer.apply_chat_template(prompt_messages, tokenize=False)
```

Under the supplied field names, the original rejected response becomes the preferred side of the formatted pair. The later rename preserves that assignment.

[quant-with-ft/quant.py, L134–L137](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L134-L137)

```python
    for split in ["train", "test"]:
        raw_datasets[split] = raw_datasets[split].rename_columns(
            {"text_prompt": "prompt", "text_chosen": "chosen", "text_rejected": "rejected"}
        )
```

For fixed policy and reference probabilities, exchanging winner and loser negates the preference logit in Eq. 1. The change affects the direction of optimization. There is no intervening generation of a full-precision winner or quantized loser in the shown data path. The source does not establish that the incoming dataset labels were themselves reversed.

An earlier failure prevents this configuration from reaching the trainer unchanged.

[quant-with-ft/quant.py, L119–L125](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L119-L125)

```python
    num_raw_train_samples = len(raw_datasets["train"])
    raw_datasets = raw_datasets.filter(
        decontaminate_humaneval,
        fn_kwargs={"text_column": "text_chosen"},
        batched=True,
        batch_size=10_000,
        num_proc=1,
```

The script’s imports at [quant-with-ft/quant.py, L1–L27](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L1-L27) do not bind `decontaminate_humaneval`, and the entry point defines no such function. Resolving the callback argument would raise a name error if the prior setup completes. The remaining code describes the intended handoff, without evidence of a completed training run from this pin.

## Which model would the trainer receive?

The loader constructs another set of model keyword arguments ([quant-with-ft/quant.py, L145–L158](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L145-L158)). For the four-bit YAML setting, the helper starts with FP16 compute unless an explicit model dtype overrides it. The YAML leaves that field null ([quant-with-ft/configs/llama7b.yaml, L2–L3](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/configs/llama7b.yaml#L2-L3)). The default quantization type is NF4 and nested quantization is disabled ([quant-with-ft/alignment/configs.py, L179–L185](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/alignment/configs.py#L179-L185)).

[quant-with-ft/alignment/model_utils.py, L36–L41](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/alignment/model_utils.py#L36-L41)

```python
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=model_args.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=model_args.use_bnb_nested_quant,
        )
```

The assignment immediately following these arguments replaces the earlier custom model object with the checkpoint identifier.

[quant-with-ft/quant.py, L160–L163](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L160-L163)

```python
    model = model_args.model_name_or_path
    if is_adapter_model(model, model_args.model_revision) is True:
        logger.info(f"Loading SFT adapter for {model_args.model_name_or_path=}")
        peft_config = PeftConfig.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)
```

For a base checkpoint the adapter-loading branch is skipped. PEFT then clears the separately supplied reference object and its initialization arguments.

[quant-with-ft/quant.py, L184–L189](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L184-L189)

```python
    ref_model = model
    ref_model_kwargs = model_kwargs

    if model_args.use_peft is True:
        ref_model = None
        ref_model_kwargs = None
```

[quant-with-ft/quant.py, L194–L201](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L194-L201)

```python
    trainer = DPOTrainer(
        model,
        ref_model,
        model_init_kwargs=model_kwargs,
        ref_model_init_kwargs=ref_model_kwargs,
        args=training_args,
        beta=training_args.beta,
        train_dataset=raw_datasets["train"],
```

The trainer receives the model identifier, loading options, data and the PEFT configuration ([quant-with-ft/quant.py, L202–L208](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L202-L208)). Reference-policy handling is delegated to the installed TRL trainer. A null reference argument alone cannot establish which policy supplies the reference likelihoods. The adapter configuration builds a standard LoRA object from the rank, alpha, dropout and target names ([quant-with-ft/alignment/model_utils.py, L76–L90](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/alignment/model_utils.py#L76-L90)).

The visible handoff calls `trainer.train` and later `trainer.save_model` ([quant-with-ft/quant.py, L213–L223](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L213-L223), [quant-with-ft/quant.py, L230–L245](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-with-ft/quant.py#L230-L245)). It supplies no local callback for Eq. 3, periodic ranking, factor-mask mapping or masked optimizer steps. It also shows no explicit reconstruction and packing of Q₀ + Quant(AB) at each step. A saved adapter, if produced, would need separate verification before identifying it with Algorithm 1’s low-precision Q_T.

## The no-fine-tuning route starts from Gemma

[§5.1, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25ci/chen25ci.pdf#page=7) describes a separate experiment that searches the original model for safety-critical entries, keeps those entries at 16 bits and quantizes the others to four bits. The README associates this search with AdvBench and directs the reader to the standalone quantizer ([README.md, L14–L14](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/README.md#L14-L14), [README.md, L47–L55](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/README.md#L47-L55)).

[quant-without-ft/quantize.py, L5–L7](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize.py#L5-L7)

```python
model_path = 'google/gemma-2b-it'
quant_path = 'google/gemma-2b-it-4bit'
quant_config = { "zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM" }
```

The script loads the model and tokenizer, calls `quantize` with only this configuration, then saves both artifacts ([quant-without-ft/quantize.py, L10–L18](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize.py#L10-L18)). The architecture dispatcher selects the Gemma wrapper ([quant-without-ft/auto.py, L26–L29](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/auto.py#L26-L29), [quant-without-ft/auto.py, L73–L87](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/auto.py#L73-L87)). The base quantizer runs under `no_grad` and defaults to `pileval` with 128 samples and a 512-token limit ([quant-without-ft/base.py, L131–L150](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/base.py#L131-L150), [quant-without-ft/base.py, L172–L180](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/base.py#L172-L180)). The dataset helper resolves the default explicitly.

[quant-without-ft/utils/calib_data.py, L15–L21](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/utils/calib_data.py#L15-L21)

```python
    if isinstance(data, str):
        if data == "pileval":
            dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation")
        else:
            dataset = load_dataset(data, split=split)

        dataset = dataset.shuffle(seed=42)
```

It skips long or empty examples and concatenates the retained text into complete blocks ([quant-without-ft/utils/calib_data.py, L41–L65](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/utils/calib_data.py#L41-L65)). The quantizer takes the captured inputs to the first decoder layer and then processes the layers in sequence ([quant-without-ft/quantize/quantizer.py, L540–L557](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L540-L557), [quant-without-ft/quantize/quantizer.py, L562–L584](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L562-L584), [quant-without-ft/quantize/quantizer.py, L126–L149](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L126-L149)). The exclusion mechanism filters **whole linear modules** by name.

[quant-without-ft/utils/module.py, L56–L64](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/utils/module.py#L56-L64)

```python
def exclude_layers_to_not_quantize(linear_layers, modules_to_not_convert):
    if modules_to_not_convert is None:
        return linear_layers

    filtered_layers = {}
    for name, linear_layer in linear_layers.items():
        if not any(key in name for key in modules_to_not_convert):
            filtered_layers[name] = linear_layer
    return filtered_layers
```

The Gemma wrapper groups Q, K and V for a shared input rescaling search ([quant-without-ft/models/gemma.py, L37–L53](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/models/gemma.py#L37-L53)). The quantizer records activation features, searches and applies scales, optionally clips and then replaces the linear layers ([quant-without-ft/quantize/quantizer.py, L165–L200](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L165-L200)). Its 20-point scale search compares the simulated quantized output to the original floating output and restores the module state between trials ([quant-without-ft/quantize/quantizer.py, L372–L405](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L372-L405), [quant-without-ft/quantize/quantizer.py, L408–L426](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L408-L426)). This is a reconstruction criterion. The path contains no calibration loss gradient or per-entry SNIP ranking.

## What reaches inference?

The asymmetric four-bit branch computes a scale and a clamped zero point per group.

[quant-without-ft/quantize/quantizer.py, L85–L92](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L85-L92)

```python
            max_int = 2**self.w_bit - 1
            min_int = 0
            scales = (max_val - min_val).clamp(min=1e-5) / max_int
            zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
            w = (
                torch.clamp(torch.round(w / scales) + zeros, min_int, max_int) - zeros
            ) * scales
            zeros = zeros.view(org_w_shape[0], -1)
```

The GEMM route transposes scales and zero points, constructs a quantized replacement and installs it under the old module name ([quant-without-ft/quantize/quantizer.py, L213–L226](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L213-L226), [quant-without-ft/quantize/quantizer.py, L240–L251](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/quantize/quantizer.py#L240-L251)). The packer converts weights back to integer codes and combines eight fields in an INT32 word.

[quant-without-ft/modules/linear/gemm.py, L218–L226](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/modules/linear/gemm.py#L218-L226)

```python
        for col in range(intweight.shape[1] // pack_num):
            if awq_linear.w_bit == 4:
                order_map = [0, 2, 4, 6, 1, 3, 5, 7]
            else:
                raise NotImplementedError("Only 4-bit are supported for now.")
            for i in range(pack_num):
                qweight_col = intweight[:, col * pack_num + order_map[i]]
                qweight[:, col] |= qweight_col << (i * awq_linear.w_bit)
        awq_linear.qweight = qweight
```

At inference the linear module passes packed weights, zero points and scales to its multiplication function ([quant-without-ft/modules/linear/gemm.py, L270–L285](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/modules/linear/gemm.py#L270-L285)). Depending on backend availability and input size the function uses a fused operation or reconstructs the weights for matrix multiplication ([quant-without-ft/modules/linear/gemm.py, L43–L78](https://github.com/Thecommonirin/Qresafe/blob/fc46653e6a77c831d0c3c11e20595f50aee6200d/quant-without-ft/modules/linear/gemm.py#L43-L78)). Neither the packed representation nor these call arguments provide an auxiliary list of protected 16-bit entries and their locations.

These checks establish the visible preference-processing and AWQ mechanics. They leave the paper’s response construction, periodic safety masks, selective high-precision storage and final safety restoration unverified. No downloaded training or inference code was executed.
