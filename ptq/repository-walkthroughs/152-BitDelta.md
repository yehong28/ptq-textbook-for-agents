# BitDelta | Store one sign per weight change and distill a scale per matrix

**James Liu, Guangxuan Xiao, Kai Li, Jason D. Lee, Song Han, Tri Dao and Tianle Cai.** *BitDelta: Your Fine-Tune May Only Be Worth One Bit*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf)

[Figure 1, p. 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=2) separates the shared base model from the changes introduced by fine-tuning. The representation stores the direction of each change as a bit and assigns a single amplitude to the entire projection. The initial amplitude minimizes weight error. Distillation then tries to preserve the fine-tuned model's logits. The one-bit claim applies to **the projection deltas**. The base and some model-specific tensors remain in higher precision.

**Execution path.** [FasterDecoding/BitDelta at `ecbee1e28f6b02444d535e0a165b48cba3fe217a`](https://github.com/FasterDecoding/BitDelta/tree/ecbee1e28f6b02444d535e0a165b48cba3fe217a) is checked out at `ptq/codebases/git-clones/FasterDecoding/BitDelta/HEAD`. [The README](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/README.md#L63-L82) pairs Vicuna 7B v1.5 with Llama 2 7B and requests full exports alongside the compact files.

[README.md, L70–L77](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/README.md#L70-L77) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```bash
CUDA_VISIBLE_DEVICES=0,1 python \
    bitdelta/train.py \
    --base_model meta-llama/Llama-2-7b-hf \
    --finetuned_model lmsys/vicuna-7b-v1.5 \
    --save_dir $MODEL_SAVE_DIR \
    --batch_size 4 \
    --num_steps 200 \
    --save_full_model True
```

[The shell example](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/scripts/train_example.bash#L1-L8) leaves the full export commented out. [The parser](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/utils.py#L11-L32) alone would use the 16k Vicuna variant and 100 steps. The walkthrough follows the README's 200-step run and then distinguishes its ordinary reload path from the multi-model demo.

## 1. Match projections between the two checkpoints

**Main body.** [§3.1, p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=4) defines `Δ = Wfine − Wbase`. A footnote limits quantization to linear layers inside transformer blocks. [Table 5, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=7) discusses leaving embeddings and the vocabulary head uncompressed.

[The driver obtains the tokenizer from the base](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L18-L24), loads the base and a fine-tuned teacher, then [loads a second fine-tuned copy as the student](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L37-L40). [The loader](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/utils.py#L80-L107) requests BF16 for both sharded and single-device models. [The default device settings](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/utils.py#L29-L38) place the base and teacher on device zero and the student on device one.

[bitdelta/diff.py, L60–L64](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L60-L64) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
    for name, module in finetuned_compressed_model.named_modules():
        if "mlp" in name or "self_attn" in name:
            for subname, submodule in module.named_children():
                if "proj" in subname:
                    compress_submodule(name, subname, module, submodule)
```

[The replacement function](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L41-L57) looks up matching qualified names on the base and teacher, detaches their weights, moves them to the student's projection device and replaces that student child. Eligibility is a naming convention. A fused projection named differently can escape it. The wrapper takes weights without a bias argument. The supplied Llama/Mistral route consequently assumes compatible projection names, shapes and bias conventions. [The release's stated support](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/README.md#L13-L18) is narrower than [the experimental model list in §4.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=6), which includes MPT.

## 2. Initialize a scale and pack the sign matrix

**Main body.** [§3.1, Eqs. (1)–(4), p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=4) approximates each delta by `α sign(Δ)`. For the sign chosen to agree with each nonzero entry the squared per-entry error becomes `(|Δᵢⱼ| − α)²`. The derivative of the sum vanishes at the mean absolute delta. This gives a closed-form initialization before any calibration data is read.

[bitdelta/diff.py, L11–L16](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L11-L16) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
        diff = finetune - base
        quantile = diff.float().abs().mean()

        mask = torch.ones_like(diff)
        mask[diff < 0] = 0
        mask = pack(mask.bool().T)
```

Despite its name, `quantile` is the global arithmetic mean of absolute values. The subtraction occurs before conversion to FP32. [The module](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L18-L31) stores the transposed base and mask as buffers and creates one FP32 scalar parameter, `coeff`.

**Zero convention.** Eq. (2) maps zero to −1. The code changes only **negative** entries to bit zero. With [the kernel's two-bit-value mapping](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L266-L272), an unchanged weight receives `+α`. Choosing `−α` would give the same squared weight error for that entry, but the forward contribution differs by `2α` times the corresponding activation. If the whole delta is zero, the initial scale is zero and the tie is initially immaterial.

[bitdelta/binary_gemm_kernel.py, L13–L20](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L13-L20) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
    assert x.shape[-2] % n_bits == 0, "K must be divisible by n_bits"

    shift = torch.arange(n_bits, device=x.device)
    shape = x.shape[:-2]
    x = x.view(-1, x.shape[-2]//n_bits, n_bits, x.shape[-1])
    x = x << shift[None, None, :, None]
    x = x.sum(-2)
    x = x.view(*shape, *x.shape[-2:])
```

For an original `N × K` linear weight the transpose makes the mask `K × N`. [The default packer](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L6-L32) requires `K` divisible by 32, shifts consecutive input-coordinate bits into a word and stores `K/32 × N` signed 32-bit integers. A 4,096 × 4,096 projection therefore needs 2 MiB of sign data plus one scale, excluding the shared base and serialization overhead. [The inverse](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L34-L46) uses the same low-to-high shift order.

## 3. Add a binary product to the base product

[§3.3, Eq. (6), p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=6) splits a linear application into a dense shared projection and a model-specific binary correction. The code uses row-vector activations, explaining both earlier transposes.

[bitdelta/diff.py, L38–L39](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L38-L39) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
        repeated_mask = self.mask.unsqueeze(0).repeat(x.size(0), 1, 1)
        return x @ self.base + self.coeff * binary_bmm(x, repeated_mask)
```

Here all sequences belong to one student. `repeat` creates one mask copy per batch item. The tensor shapes are `B × M × K` for inputs, `B × (K/32) × N` for packed masks and `B × M × N` for the correction. [The wrapper](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L297-L319) requires contiguous tensors on the same device and makes the batch index a separate launch dimension.

[Within the Triton kernel](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L242-L253), integer division selects a packed word and the remainder chooses the bit. The sign conversion is local to the reduction loop.

[bitdelta/binary_gemm_kernel.py, L270–L278](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L270-L278) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
        b = (b >> shifter) & 0x1
        # b = b.to(a.dtype) * 2 - 1
        b = (2*b-1).to(a.dtype)


        # Simply convert to a.dtype
        # b = b.to(a.dtype)
        # We accumulate along the K dimension.
        accumulator += tl.dot(a, b)
```

[The accumulation starts in FP32](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L260-L266), [casts through FP16 before writing](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L280-L295) and uses [an output buffer of the activation dtype](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L310-L318). The packed path avoids allocating a full dense weight delta for each forward application.

**Gradient boundary.** [The wrapper allocates a fresh output and launches Triton directly](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L314-L335). This path defines no autograd backward for the binary product. Multiplying that output by `coeff` in PyTorch gives a local scale gradient, and `x @ self.base` propagates gradients to earlier layers. The derivative of the binary product with respect to `x` is absent from that graph. Consequently earlier scales need not see the derivative of the complete two-term forward expression.

## 4. Distill from teacher logits and inspect the optimizer

**Main body.** [§3.1, Eq. (5), p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=4) freezes the model weights and optimizes the scales by matching logits. [§§3.1–3.2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=5) specify 800 C4 sequences of length 128, Adam at 0.0001, and 200 updates at batch size four.

[bitdelta/train.py, L42–L48](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L42-L48) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
train_num_samples = args.batch_size * args.num_steps
train_dataset = get_dataset(
    args.dataset_name,
    args.subset,
    "train",
    size=train_num_samples,
)
```

[The dataset helper](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/data.py#L12-L19) streams the first requested records with `take`. [The settings](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/utils.py#L17-L25) choose English C4 and length 128. [Tokenization](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/data.py#L6-L10) pads shorter examples and truncates longer ones. [The loader](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/data.py#L22-L35) iterates the resulting batches without an explicit shuffle. This selects 800 records for the example. The [70B script](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/scripts/multigpu_train_example.bash#L1-L12) takes the same number of records in 800 single-item updates, with a CPU base and separate device maps for teacher and student.

[bitdelta/train.py, L58–L61](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L58-L61) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
save_diff(finetuned_compressed_model, os.path.join(args.save_dir, "diff_untrained.pt"))

optimizer = torch.optim.AdamW(finetuned_compressed_model.parameters(), lr=args.lr)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_steps)
```

The initial file corresponds to BitDelta-Initial. Two implementation choices change the optimization relative to the paper.

1. The script uses **AdamW and cosine annealing**. It passes the requested learning rate to the optimizer, then [advances the scheduler once per batch](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L81-L86).
2. It passes **all student parameters** to AdamW. The replaced projections keep base and sign data in buffers, but [the student starts as an ordinary pretrained model](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L37-L40). No blanket freeze or coefficient-only filter appears on this path. Unreplaced trainable embeddings, normalization parameters and the output head remain eligible for updates. The one-scalar optimization claim is exact for each replacement in isolation. It is not enforced for the whole student.

[The teacher runs under inference mode](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L68-L74) on the same batch sent to the student.

[bitdelta/train.py, L76–L79](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L76-L79) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
    loss = F.mse_loss(
        finetuned_outputs.logits.clone().to(finetuned_compressed_outputs.logits.device),
        finetuned_compressed_outputs.logits,
    )
```

This minimizes mean squared difference over logits directly. The model inputs can include an attention mask, but the loss has no mask or slicing of its own. Padded positions therefore enter the reduction. [The final write](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/train.py#L97-L106) names the fitted file `diff.pt` and optionally reconstructs both versions.


## 5. Distinguish a compact checkpoint from a merged model

[bitdelta/diff.py, L69–L77](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L69-L77) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
    for name, module in finetuned_compressed_model.named_modules():
        if isinstance(module, BinaryDiff):
            # diff_dict[name + ".mask"] = (module.mask == 1).bool().cpu()
            diff_dict[name + ".mask"] = module.mask.cpu()
            diff_dict[name + ".coeff"] = module.coeff.cpu()

    for name, param in finetuned_compressed_model.named_parameters():
        if param.requires_grad:
            diff_dict[name] = param.cpu()
```

[The writer](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L66-L79) saves packed masks and scales by name and also includes every remaining trainable parameter. A coefficient already present under the same name is overwritten by its parameter value. The file can thus contain full embedding, normalization and head weights while omitting projection bases. Its meaning depends on the correct shared base revision.

[The reload routine](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L81-L97) walks an ordinary base model. When it finds a mask, it reconstructs the entire delta, transposes it back to the storage convention and adds it in place.

[bitdelta/diff.py, L93–L97](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L93-L97) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
            weight = (unpack(mask)*2-1) * coeff

            module.weight.add_(weight.T.to(module.weight.dtype))
        elif name + ".weight" in diff_dict:
            module.weight = nn.Parameter(diff_dict[name + ".weight"].to(device).to(module.weight.dtype))
```

A standalone weight key instead replaces that module's weight. [The exporter](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/diff.py#L106-L114) updates the vocabulary size, saves a dense Hugging Face model and writes the fine-tuned tokenizer. The exported projection no longer needs the binary kernel. Loading the same delta twice into one mutable base would also add the projection changes twice.

[The perplexity example](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/scripts/ppl_eval_example.bash#L1-L8) selects 100 WikiText-2 records and omits a split override. [The parser defaults to train](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/utils.py#L17-L24). [The evaluation script](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/eval_ppl.py#L14-L38) concatenates the sampled text and uses the base tokenizer. It [loads the base in FP16, merges the delta and checks embedding size](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/eval_ppl.py#L41-L61). [With the default window settings](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/utils.py#L41-L46), [the loop](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/eval_ppl.py#L64-L86) uses up to 1,536 input tokens per pass, scores the final 512 and exponentiates mean window loss. This is a merged-model sanity check. It neither times the packed kernel nor establishes the paper's downstream task results.

## 6. Run distinct deltas in one serving batch

**Main body.** [§3.3, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=5) proposes sharing one resident base across fine-tunes. [§4.3, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=8) considers one simultaneous request per model and focuses on single-token decoding.

[The demo backend](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L21-L43) loads one FP16 Mistral 7B base plus [six configured variants](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/supported_models.json#L1-L29), their tokenizers and templates. It casts floating-point checkpoint data to the model dtype, including the fitted scale. [Module registration](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L107-L149) distinguishes full weights from binary corrections.

[demo/demo_backend.py, L131–L139](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L131-L139) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
                if name not in cached_modules:
                    cached_modules[name] = (
                        torch.stack([checkpoint[f"{name}.mask"] for checkpoint in checkpoint_list], dim=0),
                        torch.stack([checkpoint[f"{name}.coeff"] for checkpoint in checkpoint_list], dim=0),
                    )
                    # clean up
                    for checkpoint in checkpoint_list:
                        checkpoint.pop(f"{name}.mask")
                        checkpoint.pop(f"{name}.coeff")
```

[The full-weight wrapper](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L62-L79) loops over model-specific weights, applies each to its own batch item and pads results where needed. The projection wrapper instead uses one shared base application and a stack of **different** masks.

[demo/demo_backend.py, L93–L98](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L93-L98) · commit `ecbee1e28f6b02444d535e0a165b48cba3fe217a`

```python
    def forward(self, hidden_states):
        # hidden_states: (B, ...)
        output = self.module(hidden_states)
        # TODO: Fuse coeff
        diff = binary_bmm(hidden_states, self.mask) * self.coeff[:, None, None]
        return output + diff
```

[The wrappers are installed at initialization](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L170-L182). [The endpoint](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L270-L315) formats the conversation separately for each configured model and left-pads to one batch. [Prefill and greedy token selection](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L190-L215) transition to [one new token per row using cached keys and values](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/demo/demo_backend.py#L231-L251). The demo binds rows to its configured model order. It does not demonstrate a dynamic request scheduler.

**Limits of the comparison.** [Eq. (6) and the accompanying text, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=6) identify BitBLAS W1A16 for the reported implementation. [The release](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/README.md#L13-L18) explicitly lists the faster BitBLAS implementation as future work and [imports Triton](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/binary_gemm_kernel.py#L1-L5). Likewise [the alternative quantized-base and repeated-delta experiments, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/187d94b3c93343f0e925b5cf729eadd5-Paper-Conference.pdf#page=8) are outside the traced command. [Separate helpers](https://github.com/FasterDecoding/BitDelta/blob/ecbee1e28f6b02444d535e0a165b48cba3fe217a/bitdelta/misc.py#L70-L121) reconstruct 8-bit or 4-bit base weights, whereas the example loads BF16 checkpoints and performs one binary pass. The trace establishes the binary representation, optimizer and serving decomposition without reproducing accuracy, memory or latency measurements.
