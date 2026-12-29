# ReasoningQAT | Which loss does the two-bit recipe optimize?

**Yasuyuki Okoshi et al.** *Towards Quantization-Aware Training for Ultra-Low-Bit Reasoning LLMs*, ICLR 2026. [Paper](https://openreview.net/pdf?id=Azsd2qyK6C) · [Archived text](https://openreview.net/pdf?id=Azsd2qyK6C) · [Pinned source](https://github.com/yasu0001/ReasoningQAT/tree/c36060fefb05aa8c29dcad47b52feacf95201d37)

The paper changes the data used to fit each block and the loss used to train the whole model. The repository implements both ideas, but the explicit Qwen3-1.7B reproduction command activates only part of the proposed end-to-end objective. The distinction can be traced to two Boolean flags and two separate parameters named beta.

**Source boundary.** The checkout is `ptq/codebases/git-clones/yasu0001/ReasoningQAT/c36060fefb05aa8c29dcad47b52feacf95201d37` at commit `c36060fefb05aa8c29dcad47b52feacf95201d37`. This trace uses the reproduction commands for W2, group size 128, with frozen token embeddings in stage two ([README.md, L163–L180](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L163-L180), [README.md, L321–L343](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L321-L343)). The shorter introductory example uses a different KL coefficient and training duration ([README.md, L61–L80](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L61-L80)).

## 1. Build the 80/20 mixture by counting sequences

**Main body.** Section 3 ([p. 4](https://openreview.net/pdf?id=Azsd2qyK6C#page=4)) argues that reasoning and pretraining data cover different activation distributions. Section 4.1 ([p. 5](https://openreview.net/pdf?id=Azsd2qyK6C#page=5)) specifies 4,096 calibration sequences of length 2,048. Table 1 ([p. 6](https://openreview.net/pdf?id=Azsd2qyK6C#page=6)) compares this mix with single-domain alternatives.

[README.md, L168–L177](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L168-L177) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```bash
    --wbits 2 \
    --group_size 128 \
    --calib_dataset sweep_0.8 \
    --train_size 4096 \
    --val_size 64 \
    --training_seqlen 2048 \
    --epochs 2 \
    --batch_size 2 \
    --weight_lr 2e-5 \
    --quant_lr 1e-4 \
```

The main script loads the base model in FP16, freezes its parameters and reuses cached data if available. The cache names include the dataset, requested counts and sequence length but omit the seed ([main_block_qat.py, L187–L224](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_block_qat.py#L187-L224)). On a fresh build `sweep_0.8` maps to the following allocation ([datautils_block.py, L169–L170](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/datautils_block.py#L169-L170)).

[datautils_block.py, L137–L140](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/datautils_block.py#L137-L140) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
    reasoning_train_size = int(train_size * reasoning_ratio)
    reasoning_val_size = int(val_size * reasoning_ratio)
    non_reasoning_train_size = train_size - reasoning_train_size
    non_reasoning_val_size = val_size - reasoning_val_size
```

The target counts are 3,276 reasoning and 820 general training sequences, plus 51 and 13 for validation. The OpenThoughts3 branch shuffles conversations, applies the chat template, discards short examples and keeps the first 2,048 tokens of each qualifying example ([datautils_block.py, L63–L99](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/datautils_block.py#L63-L99)). The helper called `get_redpajama_concat` actually streams FineWeb-Edu's `sample-10BT` subset.

[datautils_block.py, L116–L124](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/datautils_block.py#L116-L124) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
    general_dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for i, sample in enumerate(general_dataset):
        if len(localtrainloader) >= split_train_size and len(localvalloader) >= split_val_size:
            break

        data_buffer += bos_token + sample['text'] + eos_token
        tokenized = tokenizer(data_buffer, return_tensors='pt')
        if tokenized.input_ids.shape[1] >= target_seqlen:
            inp = tokenized.input_ids[:, :target_seqlen]
```

Once it obtains a full window, it resets the buffer, discarding excess tokens. The loaders concatenate and reshuffle the two sources ([datautils_block.py, L125–L156](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/datautils_block.py#L125-L156)). Thus the domains have different boundary rules even though each accepted sample contributes the same token count.

## 2. Reconstruct the output of each original block

The supplied quantizer is `UniformAffineQuantizer` with an initial range multiplier of 0.7. Joint block count defaults to one ([main_block_qat.py, L108–L110](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_block_qat.py#L108-L110), [main_block_qat.py, L121–L121](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_block_qat.py#L121-L121)). The loop copies the original decoder layer, replaces linear projections in the copy and enables weight quantization ([quantize/block_qat.py, L424–L454](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L424-L454)). Each wrapper retains its weight parameter and uses `F.linear` after optionally transforming that weight ([quantize/int_linear_fake.py, L53–L67](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/int_linear_fake.py#L53-L67), [quantize/int_linear_fake.py, L89–L102](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/int_linear_fake.py#L89-L102)).

[quantize/quantizer.py, L60–L70](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/quantizer.py#L60-L70) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
                x = weight.reshape(-1,self.group_size)
                xmin = x.amin([-1], keepdim=True) * scale
                xmax =  x.amax([-1], keepdim=True) * scale
                range = xmax - xmin
                # Add small epsilon to prevent division by zero
                range = range + 1e-8
                scale = range / (2**self.n_bits-1)
                scale = scale.clamp(min=1e-4, max=1e4)
                zero_point = -(xmin/scale).clamp(min=-1e4, max=1e4) 
                self.scale = nn.Parameter(scale)
                self.zero_point = nn.Parameter(zero_point.round())
```

At two bits each group spans four integer codes. The code applies straight-through rounding, adds a rounded bounded zero point, clips to the integer range, subtracts the offset and multiplies by the scale ([quantize/quantizer.py, L11–L21](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/quantizer.py#L11-L21), [quantize/quantizer.py, L88–L126](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/quantizer.py#L88-L126)). The output is a floating tensor on a quantization grid.

The block trainer keeps two activation streams. A copy starts from the same initial inputs ([quantize/block_qat.py, L406–L415](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L406-L415)). The original layer advances the full-precision stream first and its output becomes the target. Training receives activations propagated through preceding quantized layers as inputs ([quantize/block_qat.py, L459–L476](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L459-L476), [quantize/block_qat.py, L188–L206](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L188-L206)).

[quantize/block_qat.py, L213–L223](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L213-L223) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
                    current_output = input
                    for module in modules:
                        current_output = module(current_output, attention_mask=attention_mask_batch, position_ids=position_ids_gpu, position_embeddings=pos_emb_gpu)
                    
                    out_layer = current_output
                


                layer_reconstruction_loss = loss_func(out_layer.float(), label_layer.float())
                reconstruction_loss = layer_reconstruction_loss
                loss = reconstruction_loss / gradient_accumulation_steps  # Scale loss for gradient accumulation
```

The loss is mean squared reconstruction error ([quantize/block_qat.py, L115–L117](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L115-L117)). AdamW uses separate parameter groups with cosine schedules at 0.0001 and 0.00002 ([quantize/block_qat.py, L135–L165](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L135-L165), [quantize/block_qat.py, L233–L255](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L233-L255)). The quantization group includes names containing `norm` as well as scale and zero-point parameters. The ordinary weight group excludes them ([quantize/utils.py, L24–L43](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/utils.py#L24-L43), [quantize/utils.py, L53–L59](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/utils.py#L53-L59)).

[quantize/block_qat.py, L479–L482](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L479-L482) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
        for i, (block_index, qlayer) in enumerate(zip(block_indices, trained_qlayers)):
            quant_inplace(qlayer)
            set_quant_state(qlayer, weight_quant=False)
            layers[block_index] = qlayer
```

The helper writes the reconstructed grid values into the weight data. The fitted layer then advances the quantized stream for the next block ([quantize/utils.py, L84–L88](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/utils.py#L84-L88), [quantize/block_qat.py, L503–L509](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L503-L509)). The command leaves the separate packing switch off ([main_block_qat.py, L75–L78](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_block_qat.py#L75-L78), [quantize/block_qat.py, L512–L525](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/block_qat.py#L512-L525)). The saved intermediate checkpoint is intended for another training pass.

## 3. Restore quantization and choose which weights move

**Main body.** Section 4.1 ([p. 5](https://openreview.net/pdf?id=Azsd2qyK6C#page=5)) reports 32,768 OpenThoughts examples, three epochs and a learning rate of 0.000005 for the two-bit 1.7B model. The README supplies those settings. It describes four processes with one example per process and 16 accumulation steps to reach batch size 64 ([README.md, L258–L272](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L258-L272), [README.md, L325–L342](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L325-L342)). The supplied Accelerate file instead declares one process and no distributed execution ([configs/accelerate_config.yaml, L1–L10](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/configs/accelerate_config.yaml#L1-L10)). With those literal settings the nominal effective batch is 16. The entry also reads `LOCAL_RANK` directly, so the launch environment must supply it ([main_e2e_distill.py, L591–L596](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L591-L596)).

The loader reconstructs quantized wrappers with strict checkpoint loading and re-enables quantization ([main_e2e_distill.py, L647–L660](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L647-L660), [quantize/int_linear_fake.py, L130–L160](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/int_linear_fake.py#L130-L160)). A separate BF16 teacher is loaded in evaluation mode ([main_e2e_distill.py, L663–L677](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L663-L677)). The default update path freezes zero points and the embedding unless explicitly selected, while allowing other parameters to move.

[main_e2e_distill.py, L692–L700](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L692-L700) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
        else:
            if 'zero_point' in name:
                param.requires_grad = False
            elif 'embed_tokens' in name:
                param.requires_grad = args.train_emb
            else:
                param.requires_grad = True
            if 'scale' in name:
                scale_param_grad_hook(param, name)
```

The dataset path shuffles the OpenThoughts3 training split, takes the requested slice and converts conversations to messages ([main_e2e_distill.py, L707–L715](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L707-L715), [main_e2e_distill.py, L465–L480](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L465-L480)). The configuration requests supervised distillation with `lmbda=0.0` and `seq_kd=False` ([main_e2e_distill.py, L612–L639](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L612-L639)). Student and teacher receive the same IDs. Teacher inference runs without gradients, and the logits and labels are shifted for next-token prediction ([main_e2e_distill.py, L233–L261](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L233-L261)).

## 4. Teacher-guided reward rectification is opt-in

**Main body.** Section 3.2 and Equation (1) ([p. 4](https://openreview.net/pdf?id=Azsd2qyK6C#page=4), [p. 5](https://openreview.net/pdf?id=Azsd2qyK6C#page=5)) multiply each supervised loss by the detached teacher probability of the labeled token. This factor lies between zero and one. It reduces the contribution of targets that the teacher considers unlikely. The implementation recovers the probability from the negative unreduced cross-entropy.

[main_e2e_distill.py, L65–L72](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L65-L72) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
    with torch.no_grad():
        per_tok_weight_ce = F.cross_entropy(loss_weight, target, ignore_index=ignore_index, reduction="none")
        p_true = torch.exp(-per_tok_weight_ce)
        p_true = p_true * dft_alpha + (1 - dft_alpha)
    # -------------------------------------------------------------

    # 重み付け総和（無効トークンは0）
    weighted_sum = (per_tok_ce * p_true)[valid_mask].sum()
```

The helper excludes ignored targets and divides by the valid count or the supplied item count ([main_e2e_distill.py, L60–L62](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L60-L62), [main_e2e_distill.py, L74–L84](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L74-L84)). Whether this helper receives the teacher probabilities depends on the caller.

[main_e2e_distill.py, L302–L305](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L302-L305) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
        elif self.use_teacher_weight:
            cross_entropy_loss = dft_cross_entropy(shifted_student_logits.view(-1, shifted_student_logits.shape[-1]).float(), shifted_labels.view(-1).to(shifted_student_logits.device), shifted_teacher_logits.view(-1, shifted_teacher_logits.shape[-1]).float(), num_items_in_batch, ignore_index=-100)
        else:
            cross_entropy_loss = student_outputs.loss
```

The flags `--use_teacher_weight` and `--use_dft_loss` are both opt-in ([main_e2e_distill.py, L576–L585](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L576-L585)). The W2 reproduction command passes neither. Ordinary student cross-entropy therefore supplies the first term. The teacher-weight branch implements the labeled-token reweighting. The earlier DFT branch instead uses teacher argmax labels and student probabilities, and takes precedence if both are enabled ([main_e2e_distill.py, L290–L303](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L290-L303)). These three choices train against different signals.

## 5. The top-20 divergence differs from forward KL

The paper's Equation (1) uses KL from teacher to student. The README passes `--kl_weight 1.0`, `--cross_entropy_weight 0.2`, `--kd_loss_type jsd` and `--top_k 20` ([README.md, L331–L337](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L331-L337)). Those are the outer coefficients and the choice of divergence routine.

[main_e2e_distill.py, L111–L121](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L111-L121) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
class PolicyGKDTrainer(GKDTrainer):
    def __init__(self, kl_weight=1.0, cross_entropy_weight=1.0, use_teacher_weight=False, use_dft_loss=False, top_k=None, kd_loss_type="jsd", mean_prob=0, beta=0.5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_weight = kl_weight
        self.cross_entropy_weight = cross_entropy_weight
        self.use_teacher_weight = use_teacher_weight
        self.use_dft_loss = use_dft_loss
        self.top_k = top_k
        self.kd_loss_type = kd_loss_type
        self.mean_prob = mean_prob
        self.beta = beta
```

Although `GKDConfig` receives `beta=1.0`, this subclass assigns its own beta after calling the parent. Its construction passes no separate beta argument ([main_e2e_distill.py, L848–L861](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L848-L861)). The value sent to the generalized routine is therefore 0.5 ([main_e2e_distill.py, L267–L285](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L267-L285)). Likewise the helper's temperature defaults to 1.0 because this call does not pass the training configuration's 0.6 ([main_e2e_distill.py, L157–L159](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L157-L159)).

First the helper normalizes over the full vocabulary and selects indices by teacher probability. It gathers those same positions from both log distributions without renormalizing the retained mass ([main_e2e_distill.py, L177–L201](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L177-L201)). It then combines the **log probabilities** directly.

[main_e2e_distill.py, L205–L213](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L205-L213) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
        interpolated_log_probs = beta * student_log_probs + (1 - beta) * teacher_log_probs

        # Compute KL divergences using F.kl_div
        # PyTorch differs from the standard mathematical definition, so the order of the probability distributions is swapped compared to that defined in the paper.
        kl_teacher = F.kl_div(interpolated_log_probs, teacher_log_probs, reduction="none", log_target=True)
        kl_student = F.kl_div(interpolated_log_probs, student_log_probs, reduction="none", log_target=True)

        # Compute the Generalized Jensen-Shannon Divergence
        jsd = beta * kl_teacher + (1 - beta) * kl_student
```

Let t and s denote the teacher and student probabilities of a retained token. At beta 0.5 the two contributions sum to ¼(t − s)(log t − log s). Summing over the selected set gives a truncated symmetric expression. It differs from the one-way forward KL in Equation (1) and from Jensen–Shannon divergence using an arithmetic mixture of probabilities. The final reduction discards ignored labels and divides by the valid count ([main_e2e_distill.py, L216–L225](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L216-L225)).

[main_e2e_distill.py, L312–L312](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L312-L312) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
        loss = self.cross_entropy_weight * cross_entropy_loss + self.kl_weight * kl_loss
```

Consequently the selected recipe uses 0.2 times ordinary supervised loss plus the top-20 expression above. Matching the paper's outer coefficients alone does not reproduce its objective.

## 6. The serving conversion writes dense weights

The main process unwraps the trained model and materializes the quantized values once more before saving.

[main_e2e_distill.py, L883–L889](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/main_e2e_distill.py#L883-L889) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
    if trainer.is_world_process_zero():
        # アンラップしてからセーブ
        unwrapped_model = trainer.accelerator.unwrap_model(model)
        quant_inplace(unwrapped_model)
        set_quant_state(unwrapped_model, weight_quant=False)
        unwrapped_model.save_pretrained(args.save_quant_dir)
        tokenizer.save_pretrained(args.save_quant_dir)
```

The README's short conversion command uses `--input_dir` and `--output_dir` ([README.md, L90–L96](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/README.md#L90-L96)). The checked-in parser instead requires `--base-id`, `--save-dir`, `--wbits` and `--group-size` ([scripts/convert_to_hf_vllm_compatible_model.py, L13–L24](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/scripts/convert_to_hf_vllm_compatible_model.py#L13-L24)). Its loader defaults to `replace=False` and `strict=False`, so ordinary linear layers receive the materialized checkpoint weights ([quantize/int_linear_fake.py, L123–L146](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/quantize/int_linear_fake.py#L123-L146), [scripts/convert_to_hf_vllm_compatible_model.py, L98–L105](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/scripts/convert_to_hf_vllm_compatible_model.py#L98-L105)).

[scripts/convert_to_hf_vllm_compatible_model.py, L108–L110](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/scripts/convert_to_hf_vllm_compatible_model.py#L108-L110) · commit `c36060fefb05aa8c29dcad47b52feacf95201d37`

```python
    model.save_pretrained(args.save_dir, safe_serialization=True)
    tok.save_pretrained(args.save_dir)
    json.dump(config, open(os.path.join(args.save_dir, "config.json"), "w"))
```

The converter casts the model to BF16 before writing. This path supports testing the quality of the quantized values in a standard model, without establishing a two-bit storage or inference speedup. The evaluation script generator refers to an external evaluation program and YAML directory absent from this revision ([scripts/generate_vllm_eval_tsubame_scripts.py, L275–L299](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/scripts/generate_vllm_eval_tsubame_scripts.py#L275-L299), [scripts/generate_vllm_eval_tsubame_scripts.py, L338–L339](https://github.com/yasu0001/ReasoningQAT/blob/c36060fefb05aa8c29dcad47b52feacf95201d37/scripts/generate_vllm_eval_tsubame_scripts.py#L338-L339)).

**Verification limits.** The data counts are requested allocations, and the loss expression is an algebraic reading of the pinned functions. Training, distributed launch, checkpoint loading, conversion and the reported reasoning benchmarks were not executed. No downloaded code was run.
