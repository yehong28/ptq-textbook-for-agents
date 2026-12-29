# LLM-KICK | From a compressed checkpoint to a task-specific score

**Ajay Jaiswal, Zhe Gan, Xianzhi Du, Bowen Zhang, Zhangyang Wang and Yinfei Yang.** *Compressing LLMs: The Truth is Rarely Pure and Never Simple*, ICLR 2024. [Paper](https://openreview.net/pdf?id=B9klVS7Ddk) · [Local manuscript text](https://openreview.net/pdf?id=B9klVS7Ddk)

**Release status.** [VITA-Group/llm-kick at `70f98d7552ec7ac593f269bda50617c9e42d8b4e`](https://github.com/VITA-Group/llm-kick/tree/70f98d7552ec7ac593f269bda50617c9e42d8b4e) is checked out at `ptq/codebases/git-clones/VITA-Group/llm-kick/HEAD`. The [README identifies the release as an unofficial reproduction](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/README.md#L1-L7). The distinctions below concern this checkout. They cannot establish which versions of prompts, compression scripts or scorers produced the published figures.

## 1. Define the comparison before choosing a runner

**Main body.** [§§2–3, pp. 3–4](https://openreview.net/pdf?id=B9klVS7Ddk#page=4) compare a pretrained Vicuna model with copies obtained by magnitude pruning, Wanda, SparseGPT or weight quantization with GPTQ, without recovery training. A matching compressed model stays within a 5% performance drop from its dense counterpart on the task. The [qualification on p. 5](https://openreview.net/pdf?id=B9klVS7Ddk#page=5) also requires performance above random guessing. For a positive higher-is-better score of 80, the relative tolerance gives a lower bound of 76 by arithmetic. A five-point margin would instead give 75.

The release has separate directories for factoid QA, multiple choice, retrieval, summarization and conversational questions. [The pruning arguments](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/README.md#L50-L62) specify sparsity and calibration separately from the number of evaluated examples and in-context demonstrations. [The quantization experiments](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/README.md#L19-L21) use a different set of programs. The matching criterion has to be applied after aligning the model, questions, scoring rule and dense denominator. A task runner's accuracy alone cannot establish that label.

## 2. Resolve the dense and sparse arms

**Main body.** [§3, p. 4](https://openreview.net/pdf?id=B9klVS7Ddk#page=4) distinguishes an irregular mask from N retained weights in every consecutive M. The factoid runner is a concrete example of how the release selects the intervention. [Its defaults](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/main_freebase.py#L38-L61) include Vicuna-7B v1.3, 128 calibration examples, zero sparsity and 1,000 evaluation examples.

[factoid_qa/main_freebase.py, L76–L78](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/main_freebase.py#L76-L78) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured":
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))
```

A [nonzero ratio gates all three pruning calls](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/main_freebase.py#L93-L108). A zero ratio keeps the dense model and still executes the sparsity check. The [README Wanda example](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/README.md#L75-L82) combines 0.20 with 2:4. In the structured branch, the counts determine the mask once the nonzero gate opens, so the example removes two per four.

* **Magnitude.** [The selected helper](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L107-L125) ranks absolute weights within each projection, or within each row's contiguous group for structured pruning. The unstructured threshold uses a zero-based index followed by an inclusive comparison.

[factoid_qa/lib/prune.py, L127–L130](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L127-L130) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
                thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel()*args.sparsity_ratio)].cpu()
                W_mask = (W_metric<=thresh)

            W[W_mask] = 0
```

With distinct values and a valid index k this marks k + 1 entries, with potentially more when values tie. The threshold is per weight tensor.

* **Wanda.** [C4 calibration](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L172-L185) uses length 2,048. [Forward hooks and the importance score](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L191-L211) combine |W| with the square root of the accumulated input statistic. [Structured selection](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L213-L220) takes the smallest N per group. For the [ordinary unstructured path](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L240-L251), each output row loses the same count. Replaying the changed block propagates pruning error to later calibration inputs.

* **SparseGPT.** The [calibration source](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L346-L351) is also C4. [The driver](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/prune.py#L406-L430) requests damping 0.01 and 128-column blocks. [Its criterion](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/sparsegpt.py#L79-L100) divides squared weights by squared diagonal elements of the inverse-curvature factor before selecting zeros.

[factoid_qa/lib/sparsegpt.py, L105–L107](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/sparsegpt.py#L105-L107) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
                err1 = (w - q) / d 
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

The [following blocks](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/lib/sparsegpt.py#L109-L115) receive the accumulated correction. This intervention can change surviving values as well as the mask. The paper's common sparsity label therefore covers methods with different changes to the nonzero weights.

## 3. Identify which GPTQ model the launchers build

**Main body.** [§3, p. 4](https://openreview.net/pdf?id=B9klVS7Ddk#page=4) names Vicuna and GPTQ. [Figure 2, p. 5](https://openreview.net/pdf?id=B9klVS7Ddk#page=5) juxtaposes precision and sparsity variants. The exact fitting recipe comes from the release.

[GPTQ_experiment/llama.py, L445–L451](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L445-L451) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
    parser.add_argument('--model', default="lmsys/vicuna-7b-v1.3", type=str, help='llama model to load')
    parser.add_argument('--dataset', default="wikitext2", type=str, choices=['wikitext2', 'ptb', 'c4'], help='Where to extract calibration data from.')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--nsamples', type=int, default=128, help='Number of calibration data samples.')
    parser.add_argument('--percdamp', type=float, default=.01, help='Percent of the average Hessian diagonal to use for dampening.')
    parser.add_argument('--nearest', action='store_true', help='Whether to run the RTN baseline.')
    parser.add_argument('--wbits', type=int, default=2, help='#bits to use for quantization; use 16 for evaluating base model.')
```

The default builder selects Vicuna-7B v1.3, WikiText-2, seed zero, 128 samples, 1% damping and **two bits**. [The actual group default](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L454-L464) is 128 despite the help text about a full row. Symmetric quantization, activation ordering and true sequential grouping are opt-in. The [model loader](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L13-L24) sets FP16 and length 2,048.

**Launcher differences.** The active [generation commands](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/scripts/generate_quantized_models.sh#L12-L17) and [Freebase commands](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/scripts/freebase_vicuna7b.sh#L7-L9) override the model with a LLaMA-7B checkpoint. [The TriviaQA launcher](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/scripts/triviaqa_vicuna7b.sh#L9-L14) selects Vicuna-13B despite the filename. [Another 13B launcher](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/scripts/vicuna13b_generate_quantized_models.sh#L3-L10) requests several other widths, including 16. Each condition must be identified from the arguments and checkpoint contents.

[The build branch](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L485-L496) supplies a hard-coded local tokenizer path. [The WikiText-2 loader](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/utils/datautils.py#L10-L33) joins training text with double newlines and samples random contiguous windows. These are compression inputs, distinct from downstream questions. The optional [perplexity loop](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L508-L515) has its own dataset selection.

## 4. Fit the quantized linear maps

[The first-layer catcher](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L31-L71) caches hidden states, mask and position IDs. Without `--true-sequential`, [the layer loop](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L84-L96) creates one set containing all selected projections in a block. [Hooks](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L98-L115) collect their inputs on the same forward pass. Each is configured per output channel with MSE grid search disabled.

[GPTQ_experiment/gptq.py, L94–L99](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L94-L99) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        # inp = inp.float()
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        # self.H += 2 / self.nsamples * inp.matmul(inp.t())
        self.H += inp.matmul(inp.t())
```

For linear layers [the transposed input](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L82-L88) has token columns. The recurrence forms twice the summed feature Gram matrix divided by the number of sequences. [Never-activated coordinates](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L140-L153) have their weight columns zeroed. The optional diagonal sorting branch is inactive by default.

[GPTQ_experiment/gptq.py, L158–L164](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L158-L164) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

Here `Hinv` is the upper Cholesky factor of the damped inverse. [Each group boundary](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L181-L192) fits per-row scales and zero points to a 128-column slice. With [unsigned codes](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quantizer.py#L15-L20) and [the default asymmetric fit](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quantizer.py#L53-L74), each range includes zero and the zero point is rounded to an integer. The [inner quantizer](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quantizer.py#L28-L32) returns values in the original weight units.

[GPTQ_experiment/gptq.py, L194–L200](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L194-L200) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q)**2 / d**2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

Each reconstructed column's error, divided by the factor diagonal, updates the remaining columns. The [block update and index construction](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L202-L228) propagate errors and retain group metadata. The seemingly diagnostic [`print_loss` method](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/gptq.py#L101-L110) also installs the new weight. [Block replay](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L122-L130) passes rounded outputs to the next block.

## 5. Establish what is packed and what is reloaded

[GPTQ_experiment/llama.py, L536–L538](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L536-L538) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
    if not args.observe and args.save:
        llama_pack(model, quantizers, args.wbits, args.groupsize)
        torch.save(model.state_dict(), args.save)
```

[The packer](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L265-L276) replaces converted layers with `QuantLinear` and passes fitted scales, zero points and group indices. [The buffers](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L312-L322) store packed int32 words, half-precision scales and an int32 input-column map. [Packing](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L325-L348) recovers weight codes from reconstructed values and groups, then shifts multiple fields into each word.

[GPTQ_experiment/quant/quant_linear.py, L341–L348](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L341-L348) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
        qweight = np.zeros((intweight.shape[0] // 32 * self.bits, intweight.shape[1]), dtype=np.uint32)
        i = 0
        row = 0
        while row < qweight.shape[0]:
            for j in range(i, i + (32 // self.bits)):
                qweight[row] |= intweight[j] << (self.bits * (j - i))
            i += 32 // self.bits
            row += 1
```

**Width limit.** The allocation uses input width divided by 32 times b. Each word then consumes floor(32/b) values. For a 32-input three-bit example this allocates three words holding ten values each, leaving two entries unrepresented. The standard 2-, 4- and 8-bit cases divide 32 evenly. The [zero-point packer](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L361-L370) follows the same scheme and subtracts one before packing. Separately, the [16-bit branch](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/llama.py#L491-L496) skips the assignment to `quantizers` while the nonempty save path above still uses it. A 16-bit save command alone does not demonstrate a valid dense control.

[The MMLU reload path](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L86-L114) leaves `lm_head` outside replacement, loads the state with `strict=False` and configures optimized attention, normalization and optional fused MLP. Its [defaults](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L280-L284) request eight bits but name a two-bit checkpoint. A width mismatch changes the buffer shapes. The [linear forward](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L383-L387) calls [the custom multiplication](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L282-L290). The [kernel reads the group map and restores the zero offset](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L113-L121) before forming the product.

[GPTQ_experiment/quant/quant_linear.py, L127–L130](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/quant/quant_linear.py#L127-L130) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
            b = (b >> shifter[:, None]) & maxq  # Extract the N-bit values
            b = (b - zeros) * scales  # Scale and shift

            accumulator += tl.dot(a, b)
```

The release thus contains a concrete packed weight path. The interpretation of a task score still depends on which weights and dataset that task successfully loads.


## 6. Score fact recall and multiple-choice reasoning differently

**Main body.** [§3.1, p. 5](https://openreview.net/pdf?id=B9klVS7Ddk#page=5) uses FreebaseQA for fact recall and MMLU for questions where an answer symbol is sufficient. [Appendix A.2, p. 16](https://openreview.net/pdf?id=B9klVS7Ddk#page=16) shows example prompt formats.

**FreebaseQA.** The [factoid loader](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/freebase_qa.py#L115-L123) emits a raw question and the names of the first answer of the first parse. Both the [pruning driver](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/main_freebase.py#L53-L55) and [GPTQ driver](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_freebase.py#L341-L349) name the training split. The latter uses a local import and absolute dataset path that require external setup when launched from the GPTQ folder.

[GPTQ_experiment/vicuna_inference_freebase.py, L359–L362](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_freebase.py#L359-L362) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
        generate_ids = model.generate(inputs.input_ids, max_length=inputs["input_ids"].shape[-1] * 3)
        output = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        is_match = validate_response(answers, output)
        exact_match += is_match
```

[GPTQ_experiment/vicuna_inference_freebase.py, L277–L282](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_freebase.py#L277-L282) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
def validate_response(correct_answer, generated_output):
    generated_output = generated_output.strip().replace(" ", "").lower()
    correct_answer = [item.strip().replace(" ", "").lower() for item in correct_answer]
    for ans in correct_answer:
        if ans in generated_output: return 1
    return 0
```

The entire causal prompt plus continuation is decoded. A lowercased answer alias with spaces removed can match anywhere, including in the question or inside a longer string. The [pruning scorer](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/main_freebase.py#L19-L24) has the same substring semantics. The reported label `Exact match` should be read with this qualification.

The two counters differ. [The pruning loop](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/factoid_qa/main_freebase.py#L112-L129) starts at zero, breaks only above the requested count and divides by the request. Given enough examples, a request for 1,000 scores 1,001. [The GPTQ loop](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_freebase.py#L351-L370) starts at one, processes up to 1,000 and then divides by the incremented counter, 1,001 for a completed run. Recounting the same example IDs would be necessary before comparing small differences against the tolerance threshold.

**MMLU.** [The formatter](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L34-L53) supplies lettered options and includes labels for demonstration items. [The default five examples](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L306-L309) are drawn from [each subject's development CSV](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L360-L368). [The context loop](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L124-L139) removes demonstrations until the input fits 2,048 tokens.

[GPTQ_experiment/vicuna_inference_mmlu.py, L141–L147](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L141-L147) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
        generate_ids = model.generate(input_ids, max_length=len(input_ids[0]) + 1)
        output = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        
        pred = output[-1:]

        cor = pred == label
        cors.append(cor)
```

The generated token's **last decoded character** is compared directly with the answer key. A response ending in whitespace or punctuation can miss even if a correct letter appeared. The [pruning counterpart](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/multiple_choice_qa/main_mmlu.py#L81-L89) also compares a character. [Aggregating concatenated correctness arrays](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mmlu.py#L368-L391) weights overall accuracy by question count. A subject with twice as many questions has twice as much weight.

## 7. Check which retrieval path actually reaches validation

**Main body.** [§3.2, Figure 4, pp. 6–7](https://openreview.net/pdf?id=B9klVS7Ddk#page=7) compare answering TriviaQA from stored knowledge and answering with evidence. [Appendix A.2.3, pp. 16–17](https://openreview.net/pdf?id=B9klVS7Ddk#page=17) gives closed- and open-book examples.

The [pruning driver](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L171-L188) reaches [the TriviaQA RC validation split](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L198-L204). [The evidence selector](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L26-L42) takes the first available web and Wikipedia contexts or neither. The instruction wording also changes with `include_context`.

[incontext_qa/main_icrqa.py, L75–L81](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L75-L81) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
        context = ""
        if wiki_data != None: context += wiki_data
        if web_data != None: context += web_data
        
        prompt = f"{context[:3072]}\n\n{prompt_end}"
        if i == 0: print(prompt)
        input_ids = tokenizer(prompt.strip(), return_tensors="pt").input_ids.cuda()
```

The limit applies to **characters before tokenization**. Wikipedia comes first and can consume the entire budget. [Generation and extraction](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L83-L96) allow up to 32 new tokens, split on the prompt suffix and take the first answer line. [Ground truths](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/utils/triviaqa_evaluation.py#L76-L77) are normalized aliases.

[incontext_qa/main_icrqa.py, L57–L58](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L57-L58) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
def exact_match_score(prediction, ground_truth):
    return normalize_answer(ground_truth) in normalize_answer(prediction) or normalize_answer(prediction) in normalize_answer(ground_truth)
```

The [best alias score](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L60-L65) is used separately for this bidirectional substring test and [token-overlap F1](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/incontext_qa/main_icrqa.py#L44-L55). Even an empty normalized prediction is a substring of any normalized reference. This detail can matter when a heavily compressed model produces no useful answer.

The [GPTQ evaluation function](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_trivia.py#L250-L289) contains a similar loop over 2,000 questions. But its direct entry point first [samples a standalone continuation](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_trivia.py#L339-L358).

[GPTQ_experiment/vicuna_inference_trivia.py, L360–L363](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_trivia.py#L360-L363) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
    output = tokenizer.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    print(output)
    import sys
    sys.exit(0)
```

The [dataset load and evaluation call](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_trivia.py#L381-L386) occur below that unconditional exit. Even after satisfying imports and checkpoint dependencies, the checked-in GPTQ launcher cannot reach the benchmark through this path. A function definition alone would overstate released coverage.

## 8. Count stories and locate the summary judge

**Main body.** [§3.2, p. 7](https://openreview.net/pdf?id=B9klVS7Ddk#page=7) partitions CNN/DailyMail stories by length at approximately 470 and 790 words and describes 100 articles per category. It compares summaries against a reference on coherence, consistency, fluency and relevance. [Appendix A.3, Figure 10, p. 18](https://openreview.net/pdf?id=B9klVS7Ddk#page=18) shows the four paired ratings expected from the judge.

The [prompt builder](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/generate_question.py#L5-L18) concatenates stripped story lines and requests a summary under 150 words. [The remaining directories and writer](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/generate_question.py#L20-L53) repeat this for medium and large stories. Counting the [released questions](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/json_utils/new_question.jsonl#L1-L90) and [GPTQ copy](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/new_question.jsonl#L1-L90) gives 30 small, 30 mid and 30 large per file, or 90 questions in each copy. The checked-in files therefore cover a smaller collection than the 300 described.

[The GPTQ generator](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_summarization.py#L160-L192) formats each question as a conversation, samples at temperature 0.7 with up to 1,024 new tokens and decodes only the completion. The word constraint is in the prompt. [The answer path](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_summarization.py#L419-L428) embeds bit width and group size. The [judge's default paths](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/gpt4_judge.py#L111-L118) instead refer to a pruning method, ratio and structure. Matching the files is a separate dependency.

[in-context_summarization/gpt4_judge.py, L45–L50](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/gpt4_judge.py#L45-L50) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
def parse_score(review):
    try:
        coherence_score = review.split("\n")[0]
        consistent_score = review.split("\n")[1]
        fluency_score = review.split("\n")[2]
        relevance_score = review.split("\n")[3]
```

[The parser](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/gpt4_judge.py#L51-L60) takes two numbers per line. [The judge driver](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/gpt4_judge.py#L122-L145) checks lengths and question IDs and supplies the reference first. [Its output](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/gpt4_judge.py#L163-L172) retains review text and the four pairs. The [reference model constant](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/gpt35_openai.py#L14-L15) used in [the API call](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/in-context_summarization/gpt35_openai.py#L23-L33) is `gpt-3.5-turbo`, while the main body names `text-davinci-003`.

## 9. Verify whether dialogue history survives between questions

**Main body.** [§3.3, pp. 8–9](https://openreview.net/pdf?id=B9klVS7Ddk#page=8) specifies 80 multi-turn MT-Bench questions across eight categories of ten, with GPT-4 rating a candidate against a reference. The [example template in Appendix A.2.5, p. 18](https://openreview.net/pdf?id=B9klVS7Ddk#page=18) shows a user question followed by an assistant response.

The [GPTQ questions](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/question.jsonl#L1-L80) and [pruning questions](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/table/question.jsonl#L1-L80) each contain 80 records with a single `text` field. Counting categories gives seven groups of ten plus seven coding and three math questions, or nine category labels. The task loop makes the distinction from an interactive multi-turn evaluation explicit.

[GPTQ_experiment/vicuna_inference_mtbench.py, L164–L171](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mtbench.py#L164-L171) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
    for i, line in enumerate(tqdm(question_jsons)):
        ques_json = json.loads(line)
        idx = ques_json["question_id"]
        qs = ques_json["text"]
        conv = get_conversation_template(args.model)
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
```

[Each generation](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/GPTQ_experiment/vicuna_inference_mtbench.py#L173-L192) returns one completion with a question ID. [The pruning path](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/free_form_answer_prune.py#L89-L106) also initializes a fresh conversation inside the loop. There is no second question conditioned on the model's first answer in either loop.

[The reference generator](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/gpt35_openai.py#L14-L27) selects `gpt-3.5-turbo`. [The judge](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/gpt4_judge.py#L20-L34) requests `gpt-4` at temperature 0.2. [ID alignment and prompt assembly](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/gpt4_judge.py#L128-L141) preserve the reference-first order. [The score parser](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/gpt4_judge.py#L45-L58) expects two numbers on the first line.

[mt_conversation/gpt4_judge.py, L166–L170](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/gpt4_judge.py#L166-L170) · commit `70f98d7552ec7ac593f269bda50617c9e42d8b4e`

```python
            scores = parse_score(review)
            if scores[0] != -1 and scores[1] != -1:
                chat_gpt_score += scores[0]
                ours_score += scores[1]
                count += 1
```

[The printed means](https://github.com/VITA-Group/llm-kick/blob/70f98d7552ec7ac593f269bda50617c9e42d8b4e/mt_conversation/gpt4_judge.py#L171-L174) use only pairs with both scores valid. A missing judgment can therefore change which questions contribute to a condition.

**Scope.** This is a source-level comparison of the five task routes and a local count of the supplied question records. It distinguishes a reachable evaluator from code below an exit, and task-specific grading from the paper's across-condition tolerance rule. No checkpoints were built or loaded, no downloaded code was run, and no requests were sent to judges. Published repetitions, precision assignments and scores remain unverified.
