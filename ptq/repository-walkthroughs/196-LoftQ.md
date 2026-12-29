# LoftQ | Which residual goes into the SVD?

**Yixiao Li, Yifan Yu, Chen Liang, Pengcheng He, Nikos Karampatziakis, Weizhu Chen and Tuo Zhao.** *LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models*, ICLR 2024. [Paper](https://openreview.net/pdf?id=LzPWWPAdY4) · [Archived text](https://openreview.net/pdf?id=LzPWWPAdY4) · [Pinned source](https://github.com/yxli2123/LoftQ/tree/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3)

LoftQ uses two different residuals in every iteration. Quantization sees the pretrained weight minus the previous low-rank product. The SVD sees the pretrained weight minus the newly quantized backbone. Keeping the original weight fixed across both operations is what makes the result an initialization for the sum of two branches. Task training begins after this alternating procedure ends.

**Source boundary.** The checkout is `ptq/codebases/git-clones/yxli2123/LoftQ/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3` at commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`. The DeBERTa GLUE files implement the numerical loop locally and describe their precision as simulated ([glue/readme.md, L1–L2](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/readme.md#L1-L2)). The separate Llama scripts delegate initialization to PEFT and request NF4 loading through bitsandbytes. These packages are listed without versions ([requirements.txt, L1–L18](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/requirements.txt#L1-L18)). The two paths establish different parts of the method.

## 1. Establish the intended DeBERTa experiment

**Main body.** Sections 2.2–2.3, Eqs. (1)–(5) ([p. 3](https://openreview.net/pdf?id=LzPWWPAdY4#page=3)), introduce quantization followed by reconstruction and the usual zero-product LoRA initialization. Replacing `W` by `Q` while leaving that product zero creates an initial discrepancy of `W−Q`. Section 3.1, Eq. (6) ([p. 4](https://openreview.net/pdf?id=LzPWWPAdY4#page=4)), instead minimizes `‖W−Q−ABᵀ‖F` jointly over a quantized matrix and low-rank factors. Section 4.1 ([p. 5](https://openreview.net/pdf?id=LzPWWPAdY4#page=5), [p. 6](https://openreview.net/pdf?id=LzPWWPAdY4#page=6)) includes the embedding table in DeBERTa and considers ranks 16 and 32.

The sample shell selects DeBERTaV3-base, two bits, rank 32, embedding quantization, uniform rounding, five iterations and fresh decomposition ([glue/train_glue.sh, L1–L25](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/train_glue.sh#L1-L25)). Its first line is a launch blocker.

[glue/train_glue.sh, L1–L4](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/train_glue.sh#L1-L4) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```bash
export TASK_NAME=mnl9
export INT_BIT=2
export LR=1e-4
export LowRatio=8
```

The parser restricts the task to the keys of a dictionary containing `mnli` and no `mnl9` ([glue/run_glue.py, L52–L62](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L52-L62), [glue/run_glue.py, L85–L93](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L85-L93)). The following trace analyzes the intended MNLI branch with that spelling corrected. No script was modified.

The driver loads a sequence classifier, names the query, key, value, output and feed-forward projections and excludes the pooler, classifier and LayerNorm from recursive replacement ([glue/run_glue.py, L345–L374](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L345-L374)). The helper tests whether the attribute name is a substring of an allowed name, uses exact module types and handles embeddings whose attribute name omits `token` ([glue/utils.py, L129–L148](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L129-L148), [glue/utils.py, L158–L172](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L158-L172), [glue/utils.py, L188–L194](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L188-L194)). These string and type checks define the actual coverage.

## 2. Alternate against the original matrix

**Main body.** Equations (7)–(9) ([p. 4](https://openreview.net/pdf?id=LzPWWPAdY4#page=4)) and Algorithm 1 ([p. 5](https://openreview.net/pdf?id=LzPWWPAdY4#page=5)) reset the low-rank product to zero for each new matrix. The script's iteration count controls how often the code alternates before attaching trainable parameters. Section 4.4 ([p. 8](https://openreview.net/pdf?id=LzPWWPAdY4#page=8)) studies this count separately from fine-tuning epochs.

[glue/utils.py, L161–L165](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L161-L165) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
            if decomposition:
                weights = target_attr.weight
                L, R = 0,0
                for i in range(args.num_iter):
                    weights, L, R, quant_w, final_residual = quant_first_iter(weights,L,R,reduced_rank,int_bit,quant_method,**kwargs)
```

[glue/utils.py, L91–L100](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L91-L100) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    low_rank_product = L @ R if torch.is_tensor(L) else 0
    residual = weight - low_rank_product
    quant_w = weight_quant_fn(residual,
                              num_bits=int_bit,
                              quant_method=quant_method)

    output = low_rank_decomposition(weight - quant_w, reduced_rank=reduced_rank )
    L, R = output[0], output[1]
    final_residual = weight - quant_w - L @ R
    return weight, L, R, quant_w, final_residual
```

The scalar zero on the first pass makes `Q₁ = q(W)`. On pass two the quantizer receives `W−L₁R₁`, while decomposition receives `W−Q₂`. The helper returns the unchanged `weight` as its first output. The diagnostic `final_residual` is neither the next input nor a criterion for selecting the best iteration. The embedding loop follows the same sequence ([glue/utils.py, L134–L148](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L134-L148)).

[glue/utils.py, L25–L31](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L25-L31) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
    reduced_rank = int(reduced_rank)

    L = U @ (torch.sqrt(torch.diag(S)[:, 0:reduced_rank]))
    R = torch.sqrt(torch.diag(S)[0:reduced_rank, :]) @ Vh

    return L, R
```

For a stored PyTorch weight of shape `[out,in]` the factors have shapes `[out,r]` and `[r,in]`. Their product recovers the truncated SVD because each side includes the square root of the singular values. The paper writes the transformation for row-vector inputs. PyTorch applies the transposed stored matrix, so the forward order is right factor then left factor. No activation data or task labels enter this initialization.

## 3. Determine the quantization function inside each iteration

**Main body.** Section 3.2 permits different approximate quantizers for Eq. (7). Section 4 ([p. 5](https://openreview.net/pdf?id=LzPWWPAdY4#page=5)) describes uniform quantization using a local maximum absolute value. The GLUE helper applies an additional statistical clipping rule to the current residual matrix.

[glue/utils_qaunt.py, L5–L9](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils_qaunt.py#L5-L9) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    elif quant_method == "uniform":
        mean, std = weight.mean(), weight.std()
        clip_val = (mean - num_std * std, mean + num_std * std)
        clip_val = torch.tensor(list(clip_val))
        return quant_uniform(weight,num_bits,clip_val)
```

The default is two standard deviations ([glue/utils_qaunt.py, L2–L4](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils_qaunt.py#L2-L4)). The helper clips both tails and takes the actual extrema of that clipped tensor ([glue/utils_qaunt.py, L73–L77](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils_qaunt.py#L73-L77)).

[glue/utils_qaunt.py, L78–L84](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils_qaunt.py#L78-L84) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    alpha = (input.max() - input.min()).detach()
    beta = input.min().detach()
    input_normalized = (input - beta) / (alpha + 1e-8)  # map to 0 to 1
    s = (2 ** num_bits - 1)
    quant_input = torch.round(input_normalized * s).div(s)  # map to int between 0 and s(2**num_bits-1)
    output = quant_input * (alpha + 1e-8) + beta  #
    return output
```

At two bits the four reconstructed levels span that interval up to the small stabilizer. A single minimum and range serve the entire matrix. Asymmetry can move all levels away from zero. Every subsequent iteration can change these endpoints because its input residual changes. The function directly returns reconstructed values, so the nominal precision describes the grid used during initialization.

The optional `normal_float` branch instead creates asymmetric Gaussian-quantile levels, includes zero, normalizes by the largest level and uses nearest-level distances ([glue/utils_qaunt.py, L14–L35](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils_qaunt.py#L14-L35), [glue/utils_qaunt.py, L38–L50](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils_qaunt.py#L38-L50)). The block implementation reshapes into groups of 64 with one absolute maximum each ([glue/utils_qaunt.py, L60–L70](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils_qaunt.py#L60-L70)). That branch requires a compatible element count and has no explicit guard for an all-zero block. It is separate from both the uniform shell example and the bitsandbytes model loader.

## 4. Separate the trainable path from stored precision

**Main body.** Section 3.3 ([p. 4](https://openreview.net/pdf?id=LzPWWPAdY4#page=4), [p. 5](https://openreview.net/pdf?id=LzPWWPAdY4#page=5)) stores integer indices and a lookup table, freezes the backbone and updates the adapters. The local GLUE implementation separates the two branches explicitly.

[glue/utils.py, L58–L62](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L58-L62) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    def forward(self, x):
        right_output = self.right(x) if self.has_svd_adapter else 0
        LRX = self.left(right_output) if self.has_svd_adapter else 0
        HX = self.quant(x)
        Y = HX + LRX + self.bias if self.has_bias else HX + LRX
```

[glue/utils.py, L69–L76](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L69-L76) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    def initialize_weight(self, quant_weight, left_weight, right_weight, sparse_weight=None, bias=None):
        self.quant.weight = nn.Parameter(quant_weight, requires_grad=False)  # Freeze the backbone

        if self.has_bias:
            self.bias = nn.Parameter(bias, requires_grad=True)
        if self.has_svd_adapter:
            self.left.weight = nn.Parameter(left_weight, requires_grad=True)
            self.right.weight = nn.Parameter(right_weight, requires_grad=True)
```

The base is an ordinary bias-free `nn.Linear` carrying the reconstructed tensor ([glue/utils.py, L34–L50](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L34-L50)). The wrapper adds the original bias separately. For a token embedding, the code looks up the relevant rows of the left factor and multiplies by the right factor before adding to the frozen embedding output ([glue/utils.py, L281–L301](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L281-L301)). No new SVD or quantization runs on the forward path.

The subsequent parameter sweep overrides the bias's initial trainable flag inside DeBERTa.

[glue/utils.py, L200–L207](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L200-L207) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
        for n, m in model.deberta.named_parameters():
            if 'lora' in n or 'left' in n or 'right' in n:
                m.requires_grad = True
                lr_adapter += m.numel()
            else:
                if "quant" in n or "word_embeddings.weight" in n:
                    print(n, m)
                m.requires_grad = False
```

This name filter runs on `model.deberta`, so it leaves the outer classifier and pooler under their original gradient settings. AdamW receives parameter groups taken from the whole model, with separate decay treatment for biases and normalization weights ([glue/run_glue.py, L482–L496](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L482-L496)). Calling this an adapter-only freeze for every parameter of the task model would miss that boundary.

## 5. Check the first training update and reload

The intended shell uses two accumulation steps. The loop starts at zero, divides the loss by that count and calls scaled backpropagation ([glue/run_glue.py, L581–L603](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L581-L603)).

[glue/run_glue.py, L605–L610](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L605-L610) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
            if step % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                # optimizer.step()
                scaler.step(optimizer)
                lr_scheduler.step()
                scaler.update()
                optimizer.zero_grad()
```

The first optimizer step therefore occurs after one half-scaled minibatch. In addition, the periodic validation condition can fire immediately after that first update, since the nominal batch size is 32 and the condition tests for remainder one ([glue/run_glue.py, L544–L552](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L544-L552), [glue/run_glue.py, L617–L628](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L617-L628)). That block enters evaluation mode. Training mode is restored at the next epoch boundary, with no intervening `model.train()` in the remaining inner loop ([glue/run_glue.py, L641–L662](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L641-L662)). Gradients can continue while dropout stays in evaluation mode.

The program saves full state dictionaries and eventually casts the model to half precision for validation. MNLI gets a further mismatched split ([glue/run_glue.py, L695–L724](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L695-L724), [glue/run_glue.py, L735–L754](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L735-L754)). With decomposition disabled, the code creates the replacement structure using placeholder tensors, then loads either the complete dictionary for `--eval` or a prefix-stripped dictionary into the DeBERTa backbone. Both loads use `strict=False` ([glue/utils.py, L174–L188](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/utils.py#L174-L188), [glue/run_glue.py, L376–L385](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L376-L385)). This is a dense simulated-precision checkpoint. The flag selects a loading branch, and the subsequent epoch loop remains present ([glue/run_glue.py, L555–L582](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/glue/run_glue.py#L555-L582)).

## 6. Distinguish the PEFT export from the local solver

The README describes a separate four-bit Llama-2-7B export with rank 16 and five alternating steps ([README.md, L67–L89](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/README.md#L67-L89)). Its example names `quantize_save_load.py`, whereas the source file is `quantize_save.py`. The parser defaults to one step unless overridden ([quantize_save.py, L96–L112](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L96-L112)). There is another mismatch within the file.

[quantize_save.py, L29–L30](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L29-L30) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
from peft import LoftQConfig, LoraConfig, TaskType, get_peft_model
from safetensors import save_open
```

[quantize_save.py, L186–L190](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L186-L190) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    tensors = {}
    with safe_open(os.path.join(lora_model_dir, "adapter_model.safetensors"), framework="pt") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    torch.save(tensors, os.path.join(lora_model_dir, "adapter_model.bin"))
```

The imported spelling and the called spelling differ. The latter name has no matching import here. The intended data flow can still be read from the surrounding code, but a successful export cannot be assumed.

The causal branch requests BF16 and selects seven attention and feed-forward projections ([quantize_save.py, L128–L138](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L128-L138)). It passes bits and iteration count to `LoftQConfig`, then asks PEFT to initialize the adapters.

[quantize_save.py, L155–L164](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L155-L164) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    lora_config = LoraConfig(
        task_type=task_type,
        inference_mode=True,
        r=args.rank,
        lora_alpha=16 if task_type is TaskType.CAUSAL_LM and args.bits == 4 else args.rank,
        lora_dropout=0.1,
        target_modules=target_modules,
        init_lora_weights="loftq",
        loftq_config=loftq_config,
    )
```

The four-bit causal branch fixes alpha at 16 even if the rank changes. PEFT owns the actual numerical loop in this path ([quantize_save.py, L153–L168](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L153-L168)). The script saves the adapter under `loftq_init` first, replaces each wrapped projection with a shell holding the base weight and optional bias, and saves that backbone and tokenizer separately ([quantize_save.py, L33–L57](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L33-L57), [quantize_save.py, L171–L181](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L171-L181)). The final configuration rewrite points at the saved base and changes `init_lora_weights` to avoid reapplying LoftQ on load ([quantize_save.py, L192–L199](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/quantize_save.py#L192-L199)). The shell itself has no inference forward method. Its purpose is to expose a state dictionary.

## 7. Identify the adapter used for GSM8K generation

**Main body.** Section 4.3 and Table 5 ([p. 7](https://openreview.net/pdf?id=LzPWWPAdY4#page=7), [p. 8](https://openreview.net/pdf?id=LzPWWPAdY4#page=8)) study Llama-2 with NormalFloat and score generated numerical answers. The README training command starts from a published rank-64 initialization, independently of the rank-16 DIY example ([README.md, L122–L141](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/README.md#L122-L141)). The training defaults select the quantized path and loading an existing adapter ([train_gsm8k.py, L34–L54](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/train_gsm8k.py#L34-L54)).

[train_gsm8k.py, L213–L218](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/train_gsm8k.py#L213-L218) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
            quantization_config=transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=False,
                bnb_4bit_quant_type='nf4',
            ),
```

[train_gsm8k.py, L248–L255](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/train_gsm8k.py#L248-L255) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
    else:
        model = PeftModel.from_pretrained(
            model,
            model_args.model_name_or_path,
            subfolder='loftq_init',
            is_trainable=True,
            token=model_args.token,
        )
```

The default picks `loftq_init` for training. An explicit adapter path or `--lora_init` changes this choice ([train_gsm8k.py, L223–L247](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/train_gsm8k.py#L223-L247)). The training set concatenates the question and answer, masks question labels and ignores padding ([train_gsm8k.py, L131–L155](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/train_gsm8k.py#L131-L155), [train_gsm8k.py, L173–L193](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/train_gsm8k.py#L173-L193)). The Trainer saves under a path encoding experiment, model, epochs, learning rate and seed ([train_gsm8k.py, L281–L293](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/train_gsm8k.py#L281-L293)).

At test time the NF4 loader is followed by a frozen adapter. Without a supplied checkpoint the selected subfolder is different.

[test_gsm8k.py, L152–L158](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/test_gsm8k.py#L152-L158) · commit `ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3`

```python
        model = PeftModel.from_pretrained(
            model,
            model_args.model_name_or_path,
            subfolder='gsm8k',
            is_trainable=False,
            token=model_args.token,
        )
```

An explicit directory instead enumerates checkpoint subfolders ([test_gsm8k.py, L270–L284](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/test_gsm8k.py#L270-L284)). The local shell example points to `ep_8`, whereas the README training example requests six epochs ([scripts/test_gsm8k.sh, L1–L5](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/scripts/test_gsm8k.sh#L1-L5), [README.md, L125–L133](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/README.md#L125-L133)). Test generation uses seed 42, sampling with temperature 0.1 and a 256-token limit. It strips the prompt, takes the first number after the answer marker when available and otherwise uses the last number. Accuracy uses exact numerical equality ([test_gsm8k.py, L204–L230](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/test_gsm8k.py#L204-L230), [test_gsm8k.py, L236–L267](https://github.com/yxli2123/LoftQ/blob/ae33fd4fd05fd4ba146555cd77c13d307eb4e9b3/test_gsm8k.py#L236-L267)).

**Verification limits.** The local GLUE algorithm and the intended external PEFT export were inspected as source. The launch and import mismatches remain in the pinned release. External package internals, hosted model contents, checkpoint round trips, memory savings and benchmark scores were not verified. No downloaded code was executed.
