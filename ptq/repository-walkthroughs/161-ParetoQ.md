# ParetoQ | What does each bit setting train?

**Zechun Liu, Changsheng Zhao, Hanxian Huang, Sijia Chen, Jing Zhang, Jiawei Zhao, Scott Roy, Lisa Jin, Yunyang Xiong, Yangyang Shi, Lin Xiao, Yuandong Tian, Bilge Soran, Raghuraman Krishnamoorthi, Tijmen Blankevoort and Vikas Chandra.** *ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf) · [Pinned source](https://github.com/facebookresearch/ParetoQ/tree/7b36b8de958aada6508e620c8dc544e6ed6c39b4)

A bit setting in ParetoQ selects a forward grid, a scale initializer and a surrogate backward rule. The released Llama example trains floating weights and one scale per output channel. The forward pass reconstructs low-bit weights for a dense linear operation. A nominal bit count therefore describes the simulated grid, while the saved state still supports further optimization.

**Source boundary.** The checkout is `ptq/codebases/git-clones/facebookresearch/ParetoQ/HEAD` at commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`. The authors identify this repository as their Hugging Face reproduction and attribute the paper's experiments to an internal Llama codebase ([README.md, L44–L49](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/README.md#L44-L49)). This distinction matters for both the training schedule and the quantizer details below.

## 1. Determine which experiment the shell runs

**Main body.** Equation (1) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=3)) allocates a fixed token budget between full-precision training and quantization-aware training (QAT). Section 2 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=4)) studies the switch point. Section 5.1 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=8)) starts from pretrained weights, uses AdamW with zero weight decay and cosine decay, and specifies 40,000 updates at an initial learning rate of `10⁻⁵` for three and four bits. The lower widths use 120,000 updates at `2×10⁻⁵`.

The README illustrates passing `2` as a positional argument to the training script. That script launches one process on Llama-3.2-1B, reads a local JSONL file and requests one epoch with microbatch size two and no gradient accumulation beyond one batch ([1_run_train.sh, L6–L22](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/1_run_train.sh#L6-L22)). Its final arguments are literal.

[1_run_train.sh, L27–L35](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/1_run_train.sh#L27-L35) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```bash
--learning_rate 2e-5 \
--weight_decay 0. \
--warmup_ratio 0. \
--lr_scheduler_type "cosine" \
--logging_steps 1 \
--tf32 False \
--gradient_checkpointing False \
--qat True \
--w_bits 4 \
```

No positional argument is read. Both the bare command and the README's example select **four bits** and `2×10⁻⁵`. The actual number of steps depends on the local corpus. This wrapper exercises fine-tuning from an existing checkpoint. It does not execute a full-precision pretraining stage or a sweep over switch points.

[train.py, L29–L39](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L29-L39) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
    dtype = torch.bfloat16 if training_args.bf16 else torch.float

    config = LlamaConfig.from_pretrained(model_args.input_model_filename)
    config.w_bits = model_args.w_bits
    model = LlamaForCausalLMQuant.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model_filename,
        config=config,
        cache_dir=training_args.cache_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map='cpu',
```

The driver initializes NCCL before parsing arguments ([train.py, L24–L26](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L24-L26)). It sets the custom configuration's bit width directly. The `qat` field exists ([utils/process_args.py, L66–L77](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/process_args.py#L66-L77)), but this driver selects the quantized model class unconditionally. Layer dispatch uses `w_bits`. A high-precision run is controlled by the bit-width branch.

## 2. Identify the fitted tensor and its initial scale

The Llama model constructs custom Q, K, V and output projections ([models/modeling_llama_quant.py, L251–L262](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/modeling_llama_quant.py#L251-L262)) and the three MLP projections below. Token embeddings and the final vocabulary head remain ordinary modules ([models/modeling_llama_quant.py, L502–L511](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/modeling_llama_quant.py#L502-L511), [models/modeling_llama_quant.py, L763–L769](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/modeling_llama_quant.py#L763-L769)), consistent with the exclusions on [p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=8).

[models/modeling_llama_quant.py, L190–L192](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/modeling_llama_quant.py#L190-L192) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
        self.gate_proj = QuantizeLinear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias, w_bits=config.w_bits)
        self.up_proj = QuantizeLinear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias, w_bits=config.w_bits)
        self.down_proj = QuantizeLinear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias, w_bits=config.w_bits)
```

[models/utils_quant.py, L251–L259](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L251-L259) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
        w_bits=16,
        weight_layerwise=False,
    ):
        super(QuantizeLinear, self).__init__(*kargs, bias=False)
        self.w_bits = w_bits
        self.weight_layerwise = weight_layerwise
        # params for weight quant
        if self.w_bits < 16:
            self.weight_clip_val = nn.Parameter(torch.Tensor(self.weight.shape[0], 1))
```

The scale shape is `[out_features,1]`. It broadcasts along each row's input coordinates. The normal model constructors leave `weight_layerwise=False`, so the rowwise backward branches apply. `QuantizeLinear` always constructs its parent without a bias, even when passed a bias flag. This distinction matters for configurations with biased projections.

**Main body.** The initialization following Eq. (5) ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=7)) gives the binary mean magnitude, the ternary and two-bit maximum magnitude, and a maximum divided by the positive integer endpoint for three and four bits.

[train.py, L48–L55](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L48-L55) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
                if model_args.w_bits == 1:
                    scale = torch.mean(weight_param.abs(), dim=-1, keepdim=True).detach()
                elif model_args.w_bits == 0 or model_args.w_bits == 2:
                    scale, _ = torch.max(torch.abs(weight_param), dim=-1, keepdim=True)
                elif model_args.w_bits == 3 or model_args.w_bits == 4:
                    xmax, _ = torch.max(torch.abs(weight_param), dim=-1, keepdim=True)
                    maxq = 2 ** (model_args.w_bits - 1) - 1
                    scale = xmax / maxq
```

On a fresh base checkpoint the driver finds each scale's sibling weight and copies the corresponding row statistic into the parameter ([train.py, L42–L59](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L42-L59)). For the shipped four-bit run that is `max|w|/7`. Zero is the **ternary selector** in this API. It encodes three levels, conventionally described as log₂3 bits. The integer argument does not take the decimal string `1.58`.

## 3. Resolve all five forward grids

**Main body.** Section 3.2.1 and Eq. (3) ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=6)) separate elastic binarization, stretched elastic quantization (SEQ) and learned step-size quantization (LSQ). The selection happens every time a projection is called.

[models/utils_quant.py, L266–L283](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L266-L283) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
        if self.w_bits >= 16:
            weight = self.weight
        elif self.w_bits == 2 or self.w_bits == 0:
            weight = StretchedElasticQuant.apply(
                real_weights,
                self.weight_clip_val,
                self.w_bits,
                self.weight_layerwise,
            ).to(input_.dtype)
        elif self.w_bits <= 4:
            weight = LsqBinaryTernaryExtension.apply(
                real_weights,
                self.weight_clip_val,
                self.w_bits,
                self.weight_layerwise,
            ).to(input_.dtype)
        else:
            raise NotImplementedError
```

The executed four-bit branch uses `LsqBinaryTernaryExtension`. Its normalized inputs round to nearest and clamp to the signed range. For integer endpoints this is equivalent to clipping before rounding. The binary branch uses sign directly.

[models/utils_quant.py, L48–L53](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L48-L53) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
        if num_bits == 1:
            q_w = input.sign()
        else:
            q_w = (input / alpha).round().clamp(Qn, Qp)
        w_q = q_w * alpha
        return w_q
```

Both functions impose a forward lower bound of `10⁻⁵` on the working scale ([models/utils_quant.py, L30–L46](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L30-L46), [models/utils_quant.py, L125–L140](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L125-L140)). The SEQ function then defines its own number of half-levels, offset and clipping bound.

[models/utils_quant.py, L141–L150](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L141-L150) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
        clip_val = 1 - 1e-2
        if num_bits == 0:
            n_levels = 1.5
            shift = 0
        else:
            n_levels = 2 ** (num_bits - 1)
            shift = 0.5
        Qp = (n_levels - shift) / n_levels
        Qn = -Qp
        ctx.other = grad_scale, Qn, Qp, layerwise
```

[models/utils_quant.py, L154–L161](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L154-L161) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
            q_w = (
                torch.round(
                    torch.clamp(input / alpha, -clip_val, clip_val) * n_levels - shift
                )
                + shift
            ) / n_levels
        w_q = q_w * alpha
        return w_q
```

For a positive working scale `α`, the resulting grids are as follows.

| `w_bits` | Quantized weight divided by `α` | Initialization per row |
|---|---|---|
| 1 | −1 or +1, with exact zero mapped to 0 by `sign` | Mean magnitude |
| 0 | −2/3, 0, +2/3 | Maximum magnitude |
| 2 | −3/4, −1/4, +1/4, +3/4 | Maximum magnitude |
| 3 | Integers −4 through +3 | Maximum magnitude divided by 3 |
| 4 | Integers −8 through +7 | Maximum magnitude divided by 7 |

The ternary branch requires special care. Equation (3) prints a half-level offset for both SEQ widths and sets `k=3` for ternary on [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=7). The code uses **zero offset for ternary**. For `w/α=0.25`, the printed half-offset expression yields `1/3`, while the implementation rounds `1.5×0.25` to zero. The implemented symmetric grid includes zero as intended. For two bits the half offset remains, and `w=0` maps to `α/4` with ties-to-even rounding.

The argument help at [utils/process_args.py, L28–L33](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/process_args.py#L28-L33) mentions eight bits. The forward dispatch has no eight-bit case and raises for widths 5 through 15. With ordinary scale initialization the driver can raise earlier at [train.py, L52–L57](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L52-L57). Widths of at least 16 bypass weight quantization.

## 4. Follow the gradients to the real weights and scales

**Main body.** Equations (4) and (5) ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=7)) use a straight-through approximation. Real weights receive gradients inside the selected interval. The scale gradient combines the normalized output with a correction from the normalized real weight inside the interval. The binary scale rule uses the weight sign.

[models/utils_quant.py, L60–L67](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L60-L67) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
        input_, alpha = ctx.saved_tensors
        grad_scale, Qn, Qp, layerwise = ctx.other
        q_w = input_ / alpha
        indicate_small = (q_w < Qn).float()
        indicate_big = (q_w > Qp).float()
        indicate_middle = (
            1.0 - indicate_small - indicate_big
        )  # this is more cpu-friendly than torch.ones(input_.shape)
```

For LSQ the code passes the incoming weight gradient wherever `indicate_middle` is one ([models/utils_quant.py, L101–L104](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L101-L104)). This includes both endpoints. Equation (4) prints strict interior tests. For instance, a four-bit normalized value exactly equal to seven still passes a gradient in the implementation. Binary uses the same mask with endpoints −1 and +1, even though its forward is a sign operation.

[models/utils_quant.py, L92–L101](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L92-L101) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
                grad_alpha = (
                    (
                        indicate_small * Qn
                        + indicate_big * Qp
                        + indicate_middle * (-q_w + q_w.round())
                    )
                    * grad_output
                    * grad_scale
                )
                grad_alpha = torch.sum(grad_alpha, dim=-1, keepdim=True)
```

Inside the LSQ interval the scale derivative uses `round(w/α) − w/α`. Outside it uses the saturated endpoint. The binary branch sums sign-weighted upstream derivatives over the last dimension ([models/utils_quant.py, L68–L75](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L68-L75)). Both reduce to one gradient per output row. The extra normalization is `1/√(numel(W)×Qp)` for these branches ([models/utils_quant.py, L41–L47](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L41-L47)). It counts the whole weight tensor even though the scale is rowwise.

The SEQ backward instead tests ratios against ±0.99 ([models/utils_quant.py, L168–L182](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L168-L182)). The gradient to the real weight is zero outside that interval ([models/utils_quant.py, L238–L241](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L238-L241)). For `w/α=0.995` this differs from the paper's unit-bound mask. Its rowwise scale rule uses the shifted code minus the ratio inside the interval and the stored endpoints outside ([models/utils_quant.py, L217–L238](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L217-L238)). For ternary those stored endpoints are ±1 even though the largest magnitude actually decoded by the forward is 2/3. The normalization was calculated before those endpoints were redefined ([models/utils_quant.py, L123–L150](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L123-L150)). These details matter when comparing otherwise identical forward grids.

## 5. Establish the training budget from the data path

The tokenizer disables automatic beginning and end tokens ([train.py, L64–L72](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L64-L72)). The JSONL loader reads the training file even on an evaluation-only invocation. With no separate evaluation path the split is positional.

[utils/datautils.py, L49–L53](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/datautils.py#L49-L53) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
        train_data = data
    else:
        train_data = data[10000:]
        valid_data = data[:10000]
    return train_data, valid_data
```

Thus the first 10,000 records are withheld from the shipped training run even though evaluation is disabled. A file of at most that size leaves no training records. The dataset tokenizes each `text` field, concatenates the token streams and copies input IDs as labels ([utils/datautils.py, L56–L83](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/datautils.py#L56-L83), [utils/datautils.py, L85–L113](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/datautils.py#L85-L113)). If at least one full block fits, the partial tail is dropped. The script specifies 2,048-token training blocks and the driver caps validation blocks at 1,024 ([train.py, L75–L87](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L75-L87)).

The decoder's final hidden states go through the ordinary vocabulary head. The model passes logits and labels to its causal-LM loss function ([models/modeling_llama_quant.py, L848–L869](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/modeling_llama_quant.py#L848-L869)). The driver gives the whole model to Transformers Trainer with the default collator ([train.py, L87–L96](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L87-L96)). Its local training arguments default to `adamw_torch` ([utils/process_args.py, L66–L71](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/process_args.py#L66-L71)). The shell sets zero decay and a cosine schedule. There is no explicit freeze of the underlying real weights or separate teacher objective in this training loop.

## 6. Distinguish a QAT checkpoint from a deployed model

[train.py, L98–L101](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L98-L101) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```python
    if training_args.do_train:
        train_result = trainer.train()
        trainer.save_state()
        utils.safe_save_model_for_hf_trainer(trainer, model_args.output_model_local_path)
```

The output path is derived as `/tmp/llama/models/1B-finetuned` ([utils/process_args.py, L86–L94](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/process_args.py#L86-L94)). The helper saves the model state dict after filtering keys containing `teacher` ([utils/utils.py, L38–L48](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/utils.py#L38-L48)). This includes the floating weights and trainable scales. During a later forward the quantizer constructs a temporary decoded weight, converts it to the input dtype and calls a dense linear operation ([models/utils_quant.py, L263–L289](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/models/utils_quant.py#L263-L289)). Sections 4.1–4.2 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=7), [p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/83b17fb3369b1effa97ca5409526b02e-Paper-Conference.pdf#page=8)) discuss effective low-bit storage and practical packing. File sizes and latency of this training representation do not directly measure those quantities.

The supplied evaluation script has two independent obstacles to a matching round trip.

[2_run_eval.sh, L6–L14](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/2_run_eval.sh#L6-L14) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```bash
torchrun --nnodes=1 --nproc_per_node=1 train.py \
CUDA_VISIBLE_DEVICES=0 torchrun --nnodes=1 --nproc_per_node=1 train.py \
--local_dir "/tmp/llama/" \
--input_model_filename "/tmp/llama_1B/llama_1B_bit1" \
--output_model_filename "1B-finetuned" \
--train_data_local_path "/tmp/train.jsonl" \
--eval_data_local_path "/tmp/wikitext-2/test.jsonl" \
--do_train False \
--do_eval True \
```

The first line continues into a second launcher. The shell therefore passes another `torchrun` and its options as arguments to the first `train.py`. They are outside the three parsed argument groups at [utils/process_args.py, L80–L84](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/utils/process_args.py#L80-L84). Even after separating the launchers, this example points to a different checkpoint.

[2_run_eval.sh, L35–L38](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/2_run_eval.sh#L35-L38) · commit `7b36b8de958aada6508e620c8dc544e6ed6c39b4`

```bash
--gradient_checkpointing False \
--qat True \
--w_bits 1 \
--contain_weight_clip_val True \
```

It requests binary weights and restoration of existing scales. For a four-bit round trip the model directory and bit setting must both match the training run. The restoration flag is essential because otherwise [train.py, L42–L59](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L42-L59) overwrites learned scales with fresh row statistics. The evaluation branch calls Trainer, computes `exp(eval_loss)` and saves metrics ([train.py, L104–L116](https://github.com/facebookresearch/ParetoQ/blob/7b36b8de958aada6508e620c8dc544e6ed6c39b4/train.py#L104-L116)). It expects local JSONL inputs. It does not implement the complete eight-task comparison described in Section 5.1.

**Verification limits.** This is a static comparison of the public reproduction. The grid and derivative examples are direct arithmetic from the printed expressions. No repository code, distributed training, checkpoints or evaluation tasks were run. The internal implementation, paper-scale token budgets, packed deployment kernels and numerical results remain unverified.
