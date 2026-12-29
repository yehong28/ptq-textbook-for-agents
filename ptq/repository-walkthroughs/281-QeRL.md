# QeRL | Which policy receives the noise?

**Wei Huang et al.** *QeRL: Quantization-Enhanced Low-Rank Reinforcement Learning for LLMs*, ICLR 2026. [Paper](https://openreview.net/pdf?id=zw8zxMJJlm) · [Archived text](https://openreview.net/pdf?id=zw8zxMJJlm) · [Pinned source](https://github.com/NVlabs/QeRL/tree/534fdec83808240a4094dd4037816068d2ae8600)

The paper separates two sources of variation. Quantizing a frozen matrix introduces a fixed residual. Adaptive quantization noise changes the distribution used to sample completions during training. The released trainer keeps a separate rollout model, making it possible to identify which parameters change, when they change, and which version is saved.

**Source boundary.** The checkout is `ptq/codebases/git-clones/NVlabs/QeRL/534fdec83808240a4094dd4037816068d2ae8600` at commit `534fdec83808240a4094dd4037816068d2ae8600`. The archived conference text uses the low-rank title above. The README uses the “Beyond Efficiency” title ([README.md, L14–L16](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/README.md#L14-L16)). The trace follows its Qwen2.5-7B single-GPU NVFP4 example ([README.md, L95–L117](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/README.md#L95-L117)), including the settings that would apply once a valid compressed checkpoint path is provided.

## 1. The compression example and the training example need a handoff

**Main body.** Section 4's backbone description ([p. 7](https://openreview.net/pdf?id=zw8zxMJJlm#page=7)) reports weight-only AWQ for NVFP4 and MXFP4 calibrated with 256 OpenThoughts sequences of length 2,048. The README invokes the bundled compressor on the instruction-tuned Qwen model. It loads BF16 tensors and requests the following modifier ([llm-compressor/quantize_nvfp4.py, L12–L25](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/llm-compressor/quantize_nvfp4.py#L12-L25)).

[llm-compressor/quantize_nvfp4.py, L29–L32](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/llm-compressor/quantize_nvfp4.py#L29-L32) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
    recipe = QuantizationModifier(targets="Linear", scheme="NVFP4A16", ignore=["lm_head"])

    # Apply quantization.
    oneshot(model=model, recipe=recipe)
```

The recipe excludes the language-model head and supplies neither an AWQ modifier nor OpenThoughts calibration data. The saved directory includes the text `GPTQ`, but the operation requested above is the NVFP4A16 quantization modifier. The script saves a compressed checkpoint and tokenizer after optional generation ([llm-compressor/quantize_nvfp4.py, L34–L47](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/llm-compressor/quantize_nvfp4.py#L34-L47)).

[training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L17–L18](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L17-L18) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```bash
MODEL_NAME="qwen2.5-7B-single-gpus-quantized"
MODEL_PATH="" # your NVFP4 model
```

The single-GPU launcher unconditionally assigns an empty path and expands it unquoted after `--model-name` ([training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L66–L72](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L66-L72)). As checked in, the next token is another option. A path must be set in this launcher to connect the two stages. The README's multi-GPU command supplies a path to a different script ([README.md, L119–L123](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/README.md#L119-L123)). The subsequent trace describes the intended single-GPU path once connected.

## 2. Freeze the backbone, train adapters and two normalization layers per block

**Main body.** Equation (5) ([p. 5](https://openreview.net/pdf?id=zw8zxMJJlm#page=5)) cancels the common low-rank update when isolating the static difference between a quantized matrix and its dense original. Equation (6) ([p. 6](https://openreview.net/pdf?id=zw8zxMJJlm#page=6)) reconstructs NVFP4 with block and global scaling. The trainer entry loads the model, removes weight-only wrapper forwards, and enables the noise scheduler when any module exposes `weight_packed` ([qerl.py, L68–L78](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/qerl.py#L68-L78), [trl_trainer/runtime_patches.py, L101–L112](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/runtime_patches.py#L101-L112)).

[qerl.py, L82–L90](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/qerl.py#L82-L90) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
    for param in model.parameters():
        param.requires_grad_(False)
    peft_config = LoraConfig(
        r=model_args.lora_rank,  # Rank dimension - typically between 4-32
        lora_alpha=model_args.lora_alpha,  # LoRA scaling factor - typically 2x rank
        target_modules=model_args.target_modules,  # Which modules to apply LoRA to
        modules_to_save=["input_layernorm","post_attention_layernorm"] if model_args.ln else None
    )
    model = get_peft_model(model, peft_config)
```

The default targets are Q/K/V/output and gate/up/down projections ([utils/configs.py, L228–L241](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/utils/configs.py#L228-L241)). The launcher sets `ln=True`, so the input and post-attention norms receive trainable copies. The entry converts trainable parameters to FP32 ([training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L58–L59](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L58-L59), [training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L102–L106](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L102-L106), [qerl.py, L92–L105](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/qerl.py#L92-L105)). These learned norm weights are distinct from the temporary noise injected in the sampler.

For vLLM-enabled runs, importing the trainer applies runtime patches including a replacement for `CompressedLinear.forward` ([trl_trainer/grpo_trainer.py, L83–L88](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L83-L88), [trl_trainer/runtime_patches.py, L189–L196](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/runtime_patches.py#L189-L196), [trl_trainer/runtime_patches.py, L115–L118](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/runtime_patches.py#L115-L118)). A 256-row table decodes each byte into its two signed E2M1 values ([trl_trainer/runtime_patches.py, L36–L45](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/runtime_patches.py#L36-L45)).

[trl_trainer/runtime_patches.py, L60–L68](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/runtime_patches.py#L60-L68) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
    out_features, half_in = weight_packed.shape
    lut = _nibble_pair_lut(weight_packed.device, dtype)
    values = embedding(weight_packed.to(torch.int32), lut).view(out_features, half_in * 2)
    # One local scale per group of `group_size` input features, itself stored relative to a per-tensor
    # global scale.
    scale = (weight_scale.to(torch.float32) / weight_global_scale.to(torch.float32)).to(dtype)
    num_groups = scale.shape[1]
    values = values.view(out_features, num_groups, -1) * scale.unsqueeze(-1)
    return values.view(out_features, half_in * 2)
```

The effective global multiplier in the paper's convention corresponds to the reciprocal of the stored `weight_global_scale` in this routine. The patched training forward reconstructs a dense weight under `no_grad` and passes it to a linear operation outside that scope ([trl_trainer/runtime_patches.py, L75–L89](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/runtime_patches.py#L75-L89)). Gradients can still pass through the input into earlier trainable modules. This path has a transient dense weight cost even when the persistent backbone is packed.

## 3. Synchronize the rollout model without merging LoRA

The default engine is colocated with the trainer ([utils/configs.py, L256–L265](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/utils/configs.py#L256-L265)). The trainer detects the PEFT model and creates vLLM with adapter support and one active adapter slot ([trl_trainer/grpo_trainer.py, L695–L705](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L695-L705), [trl_trainer/grpo_trainer.py, L861–L885](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L861-L885)). Before generation it checks whether the optimizer's global step has changed.

[trl_trainer/grpo_trainer.py, L1572–L1579](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1572-L1579) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
            if self.state.global_step != self._last_loaded_step:
                sync_start = time.perf_counter()
                if self.unmerged_lora:
                    self._move_peft_model_to_vllm()
                else:
                    self._move_model_to_vllm()
                self._metrics[mode]["time/weight_sync_s"].append(time.perf_counter() - sync_start)
                self._last_loaded_step = self.state.global_step
```

The PEFT path gathers parameters where needed and separates adapter matrices from fully trained weights. The latter are copied into the rollout model and their module names recorded ([trl_trainer/grpo_trainer.py, L1338–L1355](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1338-L1355)).

[trl_trainer/grpo_trainer.py, L1356–L1362](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1356-L1362) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
            for name, param in get_peft_model_state_dict(model).items():
                if "lora_" in name:
                    lora_tensors[name] = param.detach().clone()
                else:
                    vllm_name = self._fix_param_name_to_vllm(name.removeprefix("base_model.model."))
                    llm_model.load_weights([(vllm_name, param.data)])
                    synced_modules.add(vllm_name.rpartition(".")[0])
```

It constructs a fresh in-memory LoRA request, removes the previous request and installs the new one ([trl_trainer/grpo_trainer.py, L1366–L1382](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1366-L1382)). The dense adapter merge in [trl_trainer/grpo_trainer.py, L1248–L1264](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1248-L1264) belongs to a different branch. The PEFT branch leaves the compressed base in place, then perturbs the rollout model.

[trl_trainer/grpo_trainer.py, L1384–L1386](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1384-L1386) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
        if self.aqn is not None:
            sigma = self.aqn.apply(llm_model, self.state.global_step, self.state.max_steps, synced=synced_modules)
            self._metrics["train"]["aqn_sigma"].append(sigma)
```

The request is supplied to each input in the generation call ([trl_trainer/grpo_trainer.py, L1671–L1679](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1671-L1679)). This places the adaptive intervention on the model producing sampled responses. The dense training forward described above does not receive a copy of that random perturbation.

## 4. A stage determines the scale, a step determines the draw

**Main body.** Section 3.3, Equations (7)–(10) and Figure 6 ([p. 6](https://openreview.net/pdf?id=zw8zxMJJlm#page=6)), move a conceptual per-linear perturbation into RMSNorm scales. The Q/K/V projections share one affected input, and the gate and up projections share another. The release selects all rollout modules with a class name ending in `RMSNorm` and a tensor weight ([trl_trainer/noise_scheduler.py, L41–L43](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/noise_scheduler.py#L41-L43), [trl_trainer/noise_scheduler.py, L70–L77](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/noise_scheduler.py#L70-L77)). That predicate can also include a final RMSNorm.

[trl_trainer/noise_scheduler.py, L16–L21](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/noise_scheduler.py#L16-L21) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
    if num_stages < 2:
        return []
    if num_stages == 2:
        return [sigma_start]
    ratio = sigma_end / sigma_start
    return [sigma_start * ratio ** (i / (num_stages - 2)) for i in range(num_stages - 1)]
```

The schedule reserves the first interval for quantization noise alone ([trl_trainer/noise_scheduler.py, L24–L38](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/noise_scheduler.py#L24-L38)). The launcher sets ten stages, 0.01 and 0.0001 ([training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L37–L39](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L37-L39)). With 600 optimizer steps, the first 60 use zero added noise. Steps 60–119 use 0.01. The nine positive values form a geometric progression ending at 0.0001. The start agrees with the stability discussion on [p. 6](https://openreview.net/pdf?id=zw8zxMJJlm#page=6), while the experimental range on [p. 7](https://openreview.net/pdf?id=zw8zxMJJlm#page=7) and parser defaults use 0.05 to 0.0005 ([utils/configs.py, L243–L254](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/utils/configs.py#L243-L254)).

The scheduler saves a clean copy, refreshes it for synchronized trainable norms, and restores untouched norms before the next draw ([trl_trainer/noise_scheduler.py, L79–L86](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/noise_scheduler.py#L79-L86)).

[trl_trainer/noise_scheduler.py, L88–L93](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/noise_scheduler.py#L88-L93) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
        if sigma > 0 and math.isfinite(sigma):
            generator = torch.Generator(device="cpu").manual_seed((self.seed * 1_000_003 + step) % (2**63 - 1))
            for name, module in norms:
                weight = module.weight
                noise = torch.randn(weight.shape, generator=generator, dtype=torch.float32) * sigma
                weight.add_(noise.to(device=weight.device, dtype=weight.dtype))
```

For fixed module order the draw is determined by seed and step. Section 3.3 describes resampling each forward pass. Here perturbations change on rollout weight synchronization. Multiple autoregressive forwards can share a draw, and the previous draw is removed before adding the next.

## 5. The DAPO-style launch uses the trainer's BNPO reduction

**Main body.** Section 3.1, Equations (3)–(4) ([p. 4](https://openreview.net/pdf?id=zw8zxMJJlm#page=4)), describes grouped rewards and a clipped policy ratio. The DAPO discussion raises the upper clipping bound, removes the reference penalty and uses token-level aggregation. The script selects `bnpo`, overriding earlier GRPO-like values ([training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L24–L44](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L24-L44)).

[training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L51–L56](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L51-L56) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```bash
if [ "$loss_type" == "bnpo" ]; then
    rl_mode="dapo"
    beta=0.0
    epsilon_high=0.28
    num_iterations=1
fi
```

The passed arguments include the loss type, beta, upper clip increment, iteration count and truncation mask ([training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh, L81–L101](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/training/dapo_qwen2.5-7b_nvfp4_single_gpu.sh#L81-L101)). The single-GPU command requests two completions and rank 16. The main GSM8K experiment reports eight completions and rank 32 ([p. 7](https://openreview.net/pdf?id=zw8zxMJJlm#page=7)). A two-sample group provides a particularly simple illustration of relative reward.

The data loader requests tagged reasoning and answers ([utils/data.py, L17–L46](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/utils/data.py#L17-L46)). Training selects a format reward worth 0.2 and an exact extracted-answer reward worth 2 ([qerl.py, L37–L44](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/qerl.py#L37-L44), [utils/rewards.py, L70–L81](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/utils/rewards.py#L70-L81), [utils/rewards.py, L95–L100](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/utils/rewards.py#L95-L100)). After applying reward weights the trainer groups by prompt and computes the mean and standard deviation ([trl_trainer/grpo_trainer.py, L1850–L1858](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1850-L1858)).

[trl_trainer/grpo_trainer.py, L1861–L1865](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1861-L1865) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)
```

Scaling is enabled by default ([trl_trainer/grpo_config.py, L493–L498](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_config.py#L493-L498)). Two equal scores produce zero advantages. For unequal scores, the higher-reward response gets a positive advantage shared across its tokens. The code masks completions lacking EOS when the truncation option is enabled ([trl_trainer/grpo_trainer.py, L1774–L1777](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1774-L1777)).

For the given accumulation and iteration settings, the default steps per generation is one. The trainer then omits a separate old-log-probability pass ([trl_trainer/grpo_config.py, L588–L592](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_config.py#L588-L592), [trl_trainer/grpo_trainer.py, L1791–L1805](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1791-L1805)).

[trl_trainer/grpo_trainer.py, L2029–L2032](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L2029-L2032) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
        old_per_token_logps = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps

        log_ratio = per_token_logps - old_per_token_logps
```

The resulting importance ratio starts numerically at one but retains a gradient through the current log probability. The detached denominator comes from the training model in this branch. It does not measure the probability under the specifically perturbed vLLM rollout. The loss computes the clipped surrogate, skips KL at beta zero, and selects a token-count denominator ([trl_trainer/grpo_trainer.py, L2046–L2065](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L2046-L2065), [trl_trainer/grpo_trainer.py, L1418–L1433](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L1418-L1433)).

[trl_trainer/grpo_trainer.py, L2061–L2065](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/trl_trainer/grpo_trainer.py#L2061-L2065) · commit `534fdec83808240a4094dd4037816068d2ae8600`

```python
        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            completion_tokens = inputs.get("completion_tokens", completion_mask.sum())
            loss = (per_token_loss * completion_mask).sum() / completion_tokens.clamp(min=1.0)
```

## 6. Evaluation reloads the learned policy

The entry resumes when a checkpoint directory exists, saves the final model and saves trainer state ([qerl.py, L107–L111](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/qerl.py#L107-L111)). The GSM8K evaluator resolves the adapter's recorded base model and reads adapter tensors, splitting LoRA matrices from other trained weights ([eval/gsm8k.py, L94–L113](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/eval/gsm8k.py#L94-L113)). It loads the latter into the engine, installs the former through an in-memory request and calls generation with explicit sampling parameters ([eval/gsm8k.py, L115–L138](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/eval/gsm8k.py#L115-L138), [eval/gsm8k.py, L218–L234](https://github.com/NVlabs/QeRL/blob/534fdec83808240a4094dd4037816068d2ae8600/eval/gsm8k.py#L218-L234)). This restores learned norms and LoRA on the compressed base. The rollout noise scheduler is absent from this evaluation path.

**Verification limits.** The single-GPU path needs a checkpoint assignment. The release was inspected statically, including the compressed training forward and vLLM call sites. The installed engine's kernel selection, actual device memory, training trajectories, entropy changes, reward gains and reported speedups were not tested. No downloaded code was run.
