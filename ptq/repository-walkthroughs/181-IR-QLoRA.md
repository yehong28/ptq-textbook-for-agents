# IR-QLoRA | Which information is calibrated, and which is learned?

**Haotong Qin et al.** *Accurate LoRA-Finetuning Quantization of LLMs via Information Retention*, ICML 2024. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf) · [Pinned source tree](https://github.com/htqin/ir-qlora/tree/5095825be67ba2237895cc3a486c3b2f6a76404f). The local checkout is `ptq/codebases/git-clones/htqin/ir-qlora/HEAD`.

[§3.1, Eqs. (1)–(4), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=3) combines a frozen low-bit projection with a trainable low-rank path. The proposed method changes both. Information Calibration Quantization (ICQ) chooses a separate translation for every block of weights before quantization. Information Elastic Connection (IEC) adds a fixed grouping operation to the first adapter matrix and a repetition operation to the second. Two trainable scalars control these extra paths. The search sees the original weights alone. Downstream examples enter later, through adapter training.

## 1. Build the quantized model and match it to the original weights

The README points to a longer Alpaca recipe for `huggyllama/llama-7b` ([README.md, L89–L100](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/README.md#L89-L100), [scripts/finetune.sh, L1–L14](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/scripts/finetune.sh#L1-L14)). That script sets the optimizer and calibration options explicitly.

[scripts/finetune.sh, L23–L26](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/scripts/finetune.sh#L23-L26)

```bash
    --optim paged_adamw_32bit \
    --tau_lambda 0.1 \
    --tau_n 100 \
    --blocksize2 256
```

The parser supplies four-bit NormalFloat, double quantization, adapter rank 64, LoRA alpha 16 and zero dropout ([irlora.py, L157–L192](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L157-L192)). This configuration differs from the fallback `tau_n=51` in the utility functions. The driver passes the parsed value down to every replacement ([irlora.py, L403–L409](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L403-L409), [utils.py, L17–L19](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L17-L19), [utils.py, L158–L178](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L158-L178)).

The first model load delegates the ordinary low-bit weights to bitsandbytes. The constructor chooses the compute dtype from the precision flags. With neither mixed-precision flag enabled it selects FP32 ([irlora.py, L315–L336](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L315-L336)).

[irlora.py, L324–L332](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L324-L332)

```python
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=args.bits == 4,
            load_in_8bit=args.bits == 8,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=args.double_quant,
            bnb_4bit_quant_type=args.quant_type,
        ),
```

On a fresh run, the script prepares the model for k-bit training, discovers four-bit linear module names, drops `lm_head` and creates causal-LM LoRA adapters with no trainable bias ([irlora.py, L254–L265](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L254-L265), [irlora.py, L382–L400](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L382-L400)). A prior checkpoint can instead supply the adapters. ICQ still needs access to weight values before rounding.

[irlora.py, L403–L409](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L403-L409)

```python
    from utils import get_my_model
    model_fp = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=(torch.float32 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32)),
        trust_remote_code=args.trust_remote_code
    )
    model = get_my_model(model, model_fp, args.blocksize2, args.tau_lambda, args.tau_n)
```

The replacement walks corresponding modules of both models. Only PEFT's four-bit adapter wrappers are replaced ([utils.py, L158–L181](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L158-L181)). For each, the constructor copies the old wrapper state, takes a contiguous copy of the corresponding original weight on CPU, remembers the low-bit format and device, and deletes the initially rounded base weight ([utils.py, L85–L97](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L85-L97)). The second quantization is therefore a fresh search from the original values. It does not try to estimate missing detail from previously quantized codes.

## 2. Search translations by block entropy

[§3.2.1, Eqs. (5)–(7), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=3) uses the determinism of a fixed quantizer to motivate maximizing the entropy of its output. Within a block, the implemented statistic measures the distribution of discrete **code indices**. It can distinguish a block using many levels from one concentrated at a few indices, without measuring projection error on any activation matrix.

[§3.2.2, Eqs. (8)–(9), p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=4) introduces a translation `τ` and initializes it from the median. The code flattens the weight into groups of 256 blocks, each of width 64, then computes a median and centered absolute maximum for each block.

[utils.py, L63–L66](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L63-L66)

```python
def search(fp_weight: Tensor, fp_weight_shape, compress_statistics, quant_type, device, tau_range=0.1, tau_n=51, blocksize=64, blocksize2=256):
    fp_weight = fp_weight.reshape(-1, blocksize2, blocksize).to(device)
    tau0 = fp_weight.median(2, keepdim=True)[0] # [-1, 256, 1]
    absmax = (fp_weight - tau0).abs().max(2, keepdim=True)[0]
```

The order statistic is PyTorch's dimension-wise median, which selects the lower middle observation for an even block size. A quantile implemented by linear interpolation could differ. The paper proposes `2n` candidates in `[τ₀ − λσ, τ₀ + λσ]` with `σ = 1`, `λ = 0.1` and `n = 100`. The actual interval has two additional scale factors.

[utils.py, L15–L15](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L15-L15)

```python
sigma = 1 / norm.ppf(torch.linspace(0.9677083, 0.5, 9)[:-1]).tolist()[0]
```

[utils.py, L68–L72](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L68-L72)

```python
    entropy_max, factor_best = None, None
    for factor in np.linspace(-tau_range*sigma, tau_range*sigma, tau_n*2+1):
        tau = factor * absmax + tau0
        nf4_weight, _, _ = nf4_quant(fp_weight, fp_weight_shape, tau, compress_statistics, quant_type, device)
        entropy = evaluate_entropy(nf4_weight, blocksize)
```

Here `σ = 1 / Φ⁻¹(0.9677083)`, and the multiplier applies to `a = max|w − τ₀|`. The search covers `τ₀ ± 0.1σa` in **201** equally spaced steps including the center and endpoints. Thus two blocks with the same median but different ranges receive different absolute search radii. The code evaluates one common factor at a time across all blocks, while each block can keep a different winner.

For each trial, `nf4_quant` subtracts the proposed translation before constructing `Params4bit` with the inherited quantization type and statistics-compression flag ([utils.py, L39–L47](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L39-L47)). That dependency supplies the NormalFloat codebook and scale handling. The repository's separate normal quantile calculation above sets the search radius. It does not construct the NF4 codebook in [Eq. (2), p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=3).

[utils.py, L52–L59](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L52-L59)

```python
    _weight_int8 = weight_int8.reshape(-1, 1)
    weight_nf4 = torch.cat((_weight_int8//16, _weight_int8%16), 1).reshape(1, -1, blocksize)
    weight_nf4_repeat = weight_nf4.repeat(16, 1, 1).to(device)
    values = torch.tensor(range(16)).reshape(16, 1, 1).to(device)
    freqs = (weight_nf4_repeat==values).sum(dim=-1, keepdim=True) / blocksize
    entropy = -freqs * torch.log2(freqs)
    entropy = torch.where(torch.isnan(entropy), 0, entropy)
    entropy = entropy.sum(dim=0)
```

Integer division and remainder unpack the two nibbles in each byte. The histogram covers all 16 labels, divides each count by 64 and treats zero-probability contributions as zero. The objective is Shannon entropy in bits. The stored maximum changes only on strict improvement.

[utils.py, L74–L79](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L74-L79)

```python
        if entropy_max is None:
            entropy_max = entropy
            factor_best = torch.full_like(entropy, factor)
        else:
            factor_best = torch.where(entropy > entropy_max, factor, factor_best)
            entropy_max = torch.max(entropy_max, entropy)
```

An entropy tie therefore favors the earliest, most negative tested factor among maximizers. There is no secondary minimum-error or smallest-shift criterion. A final quantization combines the independently winning translations across the tensor ([utils.py, L81–L83](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L81-L83)). This is how a shared candidate loop produces many distinct local offsets.

## 3. Store and reconstruct the translated weights

[§3.2.2, Eqs. (10)–(11), p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=4) calls for a scale and an offset, both double-quantized. The release delegates the scale to the low-bit package and implements the offset representation directly.

[utils.py, L43–L47](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L43-L47)

```python
    _weight = (weight - tau).reshape(weight_shape)
    nf4_weight = bnb.nn.Params4bit(_weight, requires_grad=False, compress_statistics=compress_statistics, quant_type=quant_type).cuda(0)
    tau2 = tau.abs().max(dim=1, keepdim=True)[0]
    tau1 = quantize_tensor(tau / tau2, normal_map_fp8)
    return nf4_weight, tau1.reshape(-1, 256), tau2.reshape(-1, 1)
```

For each set of 256 offsets, `tau2` is their largest absolute value. The normalized offsets are mapped to nearest entries of a dynamic lookup table. The code stores unsigned byte indices, not a direct FP8 cast ([utils.py, L24–L37](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L24-L37)). The secondary maximum retains its tensor dtype. No positive floor is applied to an all-zero maximum. The helper explicitly uses CUDA device zero for `Params4bit`. Its hard-coded `256 × 64` reshapes and the final search reshape also constrain apparently configurable block sizes ([utils.py, L40–L42](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L40-L42), [utils.py, L81–L82](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L81-L82)).

During a trial, the entropy is computed from the packed weight alone. The reconstructed byte-coded translation does not enter that score. The winning weight and both translation tensors are attached to the base layer ([utils.py, L99–L109](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L99-L109)). At each forward pass the layer reconstructs the weight before applying the projection.

[utils.py, L130–L135](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L130-L135)

```python
        with torch.no_grad():
            fp_B = bnb_F.dequantize_fp4(self.base_layer.weight, self.base_layer.weight.quant_state).to(x.dtype)
            tau = (dequantize_tensor(self.base_layer.tau_quant, normal_map_fp8).reshape(-1, 256, 1) * self.base_layer.tau_absmax.reshape(-1, 1, 1)).to(fp_B.device)
            blocksize = torch.prod(torch.tensor(fp_B.shape)) / torch.prod(torch.tensor(tau.shape))
            fp_B = (fp_B.reshape(-1, blocksize.int().item()) + tau.reshape(-1, 1)).reshape(fp_B.shape).to(x.dtype)
        out = torch.nn.functional.linear(x, fp_B, bias)
```

The offset is added **after** decoding, restoring the sign of the translation in Eq. (10). A row of the flattened weight receives the offset of its corresponding block. The materialized matrix is cast to the selected activation compute dtype before `linear`. The local call is named `dequantize_fp4` even though the selected format is `nf4`. It also receives the stored quantization state. The dependency list records bitsandbytes 0.39.0 ([requirements.txt, L22–L22](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/requirements.txt#L22-L22)). The internal dispatch and numerical equivalence of that external decoder to the paper's NF4 reconstruction are unverified here. The function name alone cannot settle which lookup table the dependency actually reads.

## 4. Add two trainable paths around the low-rank matrices

[§3.3.2, Fig. 3 and Eqs. (12)–(15), p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=5) describes reducing the input width `h` to rank `r` by grouping and averaging, then expanding the intermediate representation to output width `o` by repetition. The release adds two parameters to each converted adapter.

[utils.py, L114–L115](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L114-L115)

```python
        self.lora_default_A_scale = torch.nn.Parameter(torch.zeros([1], dtype=self.lora_A.default.weight.dtype).to(self.base_layer.weight.device), requires_grad=True)
        self.lora_default_B_scale = torch.nn.Parameter(torch.zeros([1], dtype=self.lora_A.default.weight.dtype).to(self.base_layer.weight.device), requires_grad=True)
```

Both scalars start at zero, so the new paths initially contribute nothing. The means and repetitions themselves require no fitted matrix. If adapters are disabled or the active adapter is absent, the layer returns the translated base projection alone ([utils.py, L137–L143](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L137-L143)). With a positive rank, the non-autocast path does the following.

[utils.py, L146–L149](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L146-L149)

```python
                x = x.to(self.lora_A[self.active_adapter[0]].weight.dtype)
                x = self.lora_A[self.active_adapter[0]](self.lora_dropout[self.active_adapter[0]](x)) + self.lora_default_A_scale * x.reshape([_ for _ in x.shape[:-1]] + [self.lora_A[self.active_adapter[0]].out_features] + [-1]).mean(dim=-1)
                x = (self.lora_B[self.active_adapter[0]](x).reshape([_ for _ in x.shape] + [-1]) + self.lora_default_B_scale * x.unsqueeze(-1)).reshape([_ for _ in x.shape[:-1]] + [-1])
                output = x.to(expected_dtype) * self.scaling[self.active_adapter[0]]
```

For `h = o = 4096` and `r = 64`, the input view contains 64 contiguous groups of 64 features. Averaging the last dimension contributes one mean to each coordinate of `A(x)`. The regular adapter receives the dropout output while the bypass sees the unmasked input. Zero configured dropout makes these inputs coincide during this training recipe.

The next view arranges `B(x′)` as `[...,r,o/r]`. Broadcasting `x′.unsqueeze(−1)` copies each scalar into a contiguous run, then the layer flattens these runs. For a two-element vector `[a,b]` and width six the bypass would yield `[a,a,a,b,b,b]`. Reading Eq. (14)'s repeated concatenation as three copies of the entire vector would give `[a,b,a,b,a,b]`. The implementation fixes this otherwise consequential ordering choice. The general GCD construction discussed in Eqs. (12)–(13) is absent. Both widths must admit the rank-based reshapes.

The autocast branch uses the same grouping and repetition. A single PEFT scaling factor multiplies the combined adapter output before it is added to the base result ([utils.py, L150–L156](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L150-L156)). The correspondence to Eq. (15) is `base(x) + scaling × U₂(U₁(x))`. The configured LoRA alpha and the two learned IEC scalars have distinct roles.

## 5. Fit the adapters, then save them separately

[§3.1, p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=3) keeps the quantized weights fixed while gradients pass through their projection. The no-gradient block in the code covers reconstruction. The subsequent linear operation remains outside it, allowing the hidden-state gradient to propagate ([utils.py, L130–L135](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L130-L135)). The low-bit weight is explicitly created with `requires_grad=False`, while both new scalar parameters are trainable ([utils.py, L44–L44](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L44-L44), [utils.py, L114–L115](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L114-L115)).

The Alpaca input path loads `tatsu-lab/alpaca` and formats the instruction examples ([irlora.py, L591–L594](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L591-L594), [irlora.py, L619–L624](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L619-L624)). Source and target strings receive separate beginning and end markers, then truncate at 384 and 128 tokens respectively ([scripts/finetune.sh, L8–L12](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/scripts/finetune.sh#L8-L12), [irlora.py, L472–L488](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L472-L488)). With `train_on_source=False`, source positions and padding receive ignored labels.

[irlora.py, L496–L501](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L496-L501)

```python
            if not self.predict_with_generate:
                input_ids.append(torch.tensor(tokenized_source + tokenized_target))
                if not self.train_on_source:
                    labels.append(
                        torch.tensor([IGNORE_INDEX for _ in range(len(tokenized_source))] + copy.deepcopy(tokenized_target))
                    )
```

The trainer disables the generation cache, builds the data module, registers an adapter-saving callback and runs the training loop ([irlora.py, L507–L511](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L507-L511), [irlora.py, L705–L739](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L705-L739), [irlora.py, L816–L824](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L816-L824)). The shell selects batch size 16, a single accumulation step, 10,000 optimization steps and saves every 5,000 ([scripts/finetune.sh, L10–L23](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/scripts/finetune.sh#L10-L23)). The default learning rate is 0.0002 with a constant scheduler ([irlora.py, L207–L215](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L207-L215)).

[irlora.py, L274–L281](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L274-L281)

```python
            checkpoint_folder = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")

        peft_model_path = os.path.join(checkpoint_folder, "adapter_model")
        kwargs["model"].save_pretrained(peft_model_path)

        pytorch_model_path = os.path.join(checkpoint_folder, "pytorch_model.bin")
        if os.path.exists(pytorch_model_path):
            os.remove(pytorch_model_path)
```

In the ordinary path, the adapter goes under `output/checkpoint-<step>/adapter_model`. The callback removes a conventional full-model binary if present. It offers no separate persisted ICQ codebook, translated weight or offset file. The trainer's checkpoint discovery can reload a PEFT adapter, but the custom IEC scalars are created afterward and initialized to zero ([irlora.py, L691–L703](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L691-L703), [irlora.py, L382–L409](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L382-L409), [utils.py, L114–L115](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/utils.py#L114-L115)). The evaluation script has an additional restore step for those scalars.

## 6. Rebuild the base before evaluating the adapter

[scripts/evaluate_mmlu.sh, L1–L8](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/scripts/evaluate_mmlu.sh#L1-L8)

```bash
python3 evaluate_mmlu.py \
    --model_name_or_path huggyllama/llama-7b \
    --output_dir output/ \
    --ntrain 5 \
    --tau_lambda 0.1 \
    --tau_n 125 \
    --blocksize2 256 \
    --lora_ckpt_dir output/llama-7b-nf4-alpaca-ours/checkpoint-10000
```

The example evaluation script points to an extra run-name directory absent from the training shell's `--output_dir`. It also changes `tau_n` from 100 to 125. Both parsers default to 100 ([irlora.py, L190–L192](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/irlora.py#L190-L192), [evaluate_mmlu.py, L91–L93](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/evaluate_mmlu.py#L91-L93)), but this shell override produces **251** candidate factors instead of 201. With the same weight and search endpoints the two grids can still choose different translations. The path and calibration arguments must match the intended training checkpoint to establish that the base has been reconstructed consistently.

The evaluator loads a low-bit base and PEFT adapter, then loads the original model again and reruns `get_my_model` ([evaluate_mmlu.py, L119–L138](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/evaluate_mmlu.py#L119-L138), [evaluate_mmlu.py, L160–L179](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/evaluate_mmlu.py#L160-L179)). After replacement it explicitly expects `adapter_model/adapter_model.bin`, retains keys containing both `lora` and `scale`, and inserts the `default` adapter name into LoRA matrix keys.

[evaluate_mmlu.py, L185–L191](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/evaluate_mmlu.py#L185-L191)

```python
        if 'lora' in key and 'scale' in key:
            new_key = key
            new_checkpoint[new_key] = checkpoint[key]
        if 'lora' in key and 'weight' in key:
            new_key = '.'.join(key.split('.')[:-1] + ['default'] + key.split('.')[-1:])
            new_checkpoint[new_key] = checkpoint[key]
    model.load_state_dict(new_checkpoint, strict=False)
```

The non-strict restore permits missing keys. A successful call alone cannot demonstrate that the saved artifact contained and restored every IEC scalar. At inference the wrapper still invokes both grouping operations. The release follows the runtime form of Eq. (15), with no explicit adapter merge in this evaluation path. The model enters evaluation mode, starts from five examples, reduces the prompt when it exceeds 2,048 tokens and compares the last-position logits for the four answer tokens ([evaluate_mmlu.py, L370–L380](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/evaluate_mmlu.py#L370-L380), [evaluate_mmlu.py, L318–L355](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/evaluate_mmlu.py#L318-L355)).

### Boundary of the integer variant

[§4.3, pp. 8–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/qin24b/qin24b.pdf#page=8) also considers a QA-LoRA variant. Separate instructions describe substituting AutoGPTQ modules ([integer quantizer/README.md, L7–L20](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/integer%20quantizer/README.md#L7-L20)). In that code a factor multiplies both integer range endpoints, and the search selects scale and zero point by minimizing negative entropy ([integer quantizer/quantizer_icq.py, L96–L112](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/integer%20quantizer/quantizer_icq.py#L96-L112)). The corresponding adapter applies QA pooling before its learned first projection ([integer quantizer/peft_utils_iec.py, L84–L94](https://github.com/htqin/ir-qlora/blob/5095825be67ba2237895cc3a486c3b2f6a76404f/integer%20quantizer/peft_utils_iec.py#L84-L94)). The NF4 script imports neither replacement. This walkthrough checks the released source and command arguments without running calibration, fine-tuning or checkpoint reload.
