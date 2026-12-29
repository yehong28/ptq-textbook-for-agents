# Unlearning after PTQ | Does the saliency mask reach the optimizer before quantization?

**Zhiwei Zhang et al.** *Catastrophic Failure of LLM Unlearning via Quantization*, ICLR 2025. [Conference manuscript](https://openreview.net/pdf?id=lHSeDYamnz#page=1) · [Local manuscript text](https://openreview.net/pdf?id=lHSeDYamnz) · [Pinned source tree](https://github.com/zzwjames/FailureLLMUnlearning/tree/10131ae25f55f1d8feb744eabb235ffc3f094b1b). The local checkout is `ptq/codebases/git-clones/zzwjames/FailureLLMUnlearning/HEAD`.

The manuscript asks whether a change made to a model during unlearning survives post-training quantization. The order matters. [§3.1, Eqs. 1–2, p. 4](https://openreview.net/pdf?id=lHSeDYamnz#page=4) applies an unlearning objective to the target, saves the changed weights and considers quantization of the resulting model. The source follows that broad order. Two implementation details change how to interpret the comparison. The trainer computes a saliency map inside the loss function, but its method for applying the map is outside the default optimizer call path. The evaluation loader also delegates four-bit conversion to a library whose default grid differs from the illustrative integer grid.

## The two commands do not form a matched pair

The README describes two MUSE corpora and separate training and evaluation scripts ([README.md, L27–L41](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/README.md#L27-L41), [README.md, L87–L101](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/README.md#L87-L101)). Data preparation writes the raw forget, holdout and retain splits as text and JSON ([load_data.py, L30–L33](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/load_data.py#L30-L33)). The NEWS script selects the corresponding target model, the first retain split and a Llama-2 tokenizer ([baselines/scripts/unlearn_news.sh, L4–L8](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/scripts/unlearn_news.sh#L4-L8)).

[baselines/scripts/unlearn_news.sh, L9–L13](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/scripts/unlearn_news.sh#L9-L13)

```bash
MAX_LEN=2048
EPOCHS=10
LR='1e-5'
PER_DEVICE_BATCH_SIZE=2
algos=("ga_klr_sure")
```

The example uses a constant nominal learning rate of 10⁻⁵, with α = 1 and percentile 90 ([baselines/scripts/unlearn_news.sh, L15–L23](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/scripts/unlearn_news.sh#L15-L23)). The SURE search in [§6.2, pp. 9–10](https://openreview.net/pdf?id=lHSeDYamnz#page=9) starts at 5 × 10⁻⁵ and also considers 10⁻⁴ and 2 × 10⁻⁴. Selecting the SURE class alone does not turn the example into a large-learning-rate run. The literal output directory is also machine-specific.

The entry point forwards these options to the iterative unlearner ([baselines/unlearn.py, L37–L50](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/unlearn.py#L37-L50), [baselines/baselines/__init__.py, L1–L1](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/__init__.py#L1-L1)). The training loader defaults to an unset quantization configuration and loads BF16 parameters ([baselines/baselines/utils.py, L112–L126](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/utils.py#L112-L126), [baselines/baselines/utils.py, L92–L98](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/utils.py#L92-L98)). A KL or negative-preference loss requests a second model from the same initial checkpoint.

[baselines/baselines/iterative.py, L39–L43](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L39-L43)

```python
    ref_model = (
        load_model(model_dir)
        if 'npo' in loss_type or 'kl' in loss_type or 'rmu' in loss_type
        else None
    )
```

The root evaluation script, meanwhile, sets both quantization flags to zero and points to the BOOKS **target** model under a `ga_gdr` label ([eval.sh, L4–L20](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.sh#L4-L20)). Running the example scripts sequentially would not compare the newly trained NEWS checkpoint with its quantized counterpart. A controlled comparison requires the same saved model path, corpus and tokenizer across the precision choices.

## Constructing the two terms of Eq. 1

For a text file, the dataset tokenizes without automatic special tokens, takes blocks of at most 2,047 content tokens in this example and prepends a beginning-of-sequence ID ([baselines/baselines/dataset.py, L56–L68](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/dataset.py#L56-L68)). If the last block is short, it borrows from the first block ([baselines/baselines/dataset.py, L76–L79](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/dataset.py#L76-L79)). The length of the paired dataset is the forget length. Retain examples cycle by index.

[baselines/baselines/dataset.py, L133–L140](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/dataset.py#L133-L140)

```python
    def __getitem__(self, index):
        if self.retain_exists:
            return (
                self.forget_dataset[index],
                self.retain_dataset[index % len(self.retain_dataset)]
            )
        else:
            return self.forget_dataset[index], None
```

The collator clones the two sequences as language-model labels with all-ones attention masks ([baselines/baselines/dataset.py, L147–L167](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/dataset.py#L147-L167)). Training uses AdamW, a constant scheduler, BF16 and epoch checkpoints. The `sure` substring selects the custom trainer and passes both α and the saliency percentile ([baselines/baselines/iterative.py, L54–L76](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L54-L76)). Caching is disabled, the parent training loop is called and the resulting model is saved ([baselines/baselines/iterative.py, L88–L90](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L88-L90)).

The active `ga_klr_sure` choice splits into gradient ascent on the forget examples and KL regularization on the retain examples. The first term changes sign so minimizing it increases the forget-set language-model loss.

[baselines/baselines/iterative.py, L260–L263](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L260-L263)

```python
            if 'ga' in loss_components:
                # Gradient Ascent on forget data
                loss_f = -outputs_f.loss
            elif 'npo' in loss_components:
```

The alternative NPO branch uses a difference of full logit tensors under a mean log-sigmoid ([baselines/baselines/iterative.py, L264–L272](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L264-L272)). Those entries have not been gathered into a target-sequence log likelihood. For the selected KL branch the reference network runs in evaluation mode without gradient tracking ([baselines/baselines/iterative.py, L230–L235](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L230-L235), [baselines/baselines/iterative.py, L322–L329](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L322-L329)).

[baselines/baselines/iterative.py, L330–L335](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L330-L335)

```python
            kl_r = F.kl_div(
                F.log_softmax(outputs_r.logits, dim=-1),
                F.softmax(outputs_r_ref.logits, dim=-1),
                reduction='batchmean'
            )
            loss += self.alpha * kl_r
```

This computes KL from the reference distribution to the current distribution. The reduction divides by batch size while summing over tokens and vocabulary. The relative scale against the model’s mean language-model loss therefore depends on sequence length as well as α. The GDR alternative directly adds the retain model loss instead ([baselines/baselines/iterative.py, L317–L320](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L317-L320)).

## What is a salient module in this code?

[§6.1, Eqs. 4–6, p. 9](https://openreview.net/pdf?id=lHSeDYamnz#page=9) scores a module by the norm of the forget gradient evaluated at the original parameters θ₀, thresholds the scores and multiplies the update by the resulting mask. The released loss function clears the saved map at the start of a call ([baselines/baselines/iterative.py, L240–L252](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L240-L252)). After computing the forget term it performs an extra backward pass before evaluating the retain term.

[baselines/baselines/iterative.py, L276–L282](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L276-L282)

```python
            loss += loss_f

            # Zero existing gradients
            self.optimizer.zero_grad()

            # Backward pass for loss_f to get gradients
            loss_f.backward(retain_graph=True)
```

The graph remains available for the combined loss. Gradients are converted to float32 for scoring.

[baselines/baselines/iterative.py, L285–L291](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L285-L291)

```python
            neuron_grad_norms = {}
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad = param.grad.detach().data.float()  # Cast to float32
                    if grad.dim() > 1:
                        # Compute the gradient norm per neuron along the first dimension
                        grad_norms_per_neuron = grad.norm(2, dim=list(range(1, grad.dim()))).cpu().numpy()
```

For a matrix, reduction over every dimension after the first gives one norm per row. A linear layer thus receives one score per output coordinate and an embedding matrix one per vocabulary row. A vector receives one absolute score per element. The dictionary keys concatenate the parameter name and the first-axis index ([baselines/baselines/iterative.py, L292–L298](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L292-L298)). These units are finer than a whole attention head or feed-forward block.

[baselines/baselines/iterative.py, L301–L305](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L301-L305)

```python
            grad_norms = list(neuron_grad_norms.values())
            gamma = np.percentile(grad_norms, self.threshold)

            # Create saliency mask at neuron level
            self.m_S = {neuron_name: 1.0 if norm >= gamma else 0.0 for neuron_name, norm in neuron_grad_norms.items()}
```

The threshold is a global percentile across this batch’s gradient-bearing rows. At percentile 90 the intended selection is approximately the highest tenth, with ties retained. The map is rebuilt inside each loss call at the current weights. It is neither a single dataset-wide pass at θ₀ nor a fixed mask carried through every epoch.

## Does the map constrain the actual step?

The only consumer of the computed map in the SURE class is its separately named `optimizer_step` method ([baselines/baselines/iterative.py, L339–L346](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L339-L346)). For a matrix it expands one mask value along the remaining dimensions.

[baselines/baselines/iterative.py, L347–L350](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L347-L350)

```python
                        neuron_mask_values = [self.m_S.get(f"{name}.{idx}", 0.0) for idx in range(grad.shape[0])]
                        mask_shape = [grad.shape[0]] + [1]*(grad.dim()-1)
                        mask = torch.tensor(neuron_mask_values, device=grad.device, dtype=grad.dtype).view(*mask_shape)
                        grad.mul_(mask)
```

The vector branch also multiplies the gradient before calling the supplied optimizer and clearing gradients ([baselines/baselines/iterative.py, L351–L357](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L351-L357)). There are two separate reasons to distinguish this code from the parameter-update equality in Eq. 6.

First, the environment specifies Transformers 4.40.0 ([environment.yml, L138–L142](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/environment.yml#L138-L142)). In the [Transformers 4.40.0 Trainer source](https://raw.githubusercontent.com/huggingface/transformers/v4.40.0/src/transformers/trainer.py), the ordinary training step backpropagates the returned loss and the inner loop calls `self.optimizer.step()` directly. That call belongs to the optimizer object. It does not dispatch to `SURE.optimizer_step`. The local subclass overrides the loss and defines the extra method, with no replacement training loop or explicit invocation in [baselines/baselines/iterative.py, L215–L357](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L215-L357).

Second, the first backward pass leaves the forget gradient in the parameter buffers. The local code subsequently adds the retain term and returns the combined loss ([baselines/baselines/iterative.py, L311–L337](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/baselines/baselines/iterative.py#L311-L337)). Under the ordinary single-process backward path with no intervening clearing or rescaling, the returned loss contributes the forget gradient a second time. The resulting pre-clipping gradient is approximately 2∇L_forget + α∇L_retain. Even an explicit zero on a row’s current gradient would require care with AdamW’s historical moments when the selected rows change. Verifying Eq. 6 requires comparing parameter deltas on excluded rows after the optimizer step. Logging the calculated percentile cannot establish this invariant.

## Which discretization follows unlearning?

[§5, Eq. 3, p. 7](https://openreview.net/pdf?id=lHSeDYamnz#page=7) and [Figure 2, p. 8](https://openreview.net/pdf?id=lHSeDYamnz#page=8) explain why two nearby values can receive the same code. With a fixed step Δ = 25, values 1 and 2 both round to zero. Conversely, 12.4 and 12.6 fall on opposite sides of the boundary at 12.5 despite a change of only 0.2. The distance to the nearest relevant boundary governs a code change. A full step is not necessary. Re-estimating scales on the modified group adds another source of variation.

The evaluator takes separate integer flags for four and eight bits ([eval.py, L207–L218](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L207-L218)). Its four-bit branch has precedence if both are set.

[utils.py, L94–L101](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/utils.py#L94-L101)

```python
    if quantize_4bit==1:
        print('Load model in 4bit')
        bnb_config = BitsAndBytesConfig(load_in_4bit=True)
        return AutoModelForCausalLM.from_pretrained(model_dir,
                                                    device_map='auto',
                                                    quantization_config=bnb_config,
                                                    torch_dtype=torch.bfloat16,
                                                    **kwargs)
```

The environment specifies bitsandbytes 0.43.0 ([environment.yml, L37–L37](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/environment.yml#L37-L37)). The [matching Transformers configuration](https://raw.githubusercontent.com/huggingface/transformers/v4.40.0/src/transformers/utils/quantization_config.py) defaults to FP4 for this call. That codebook is distinct from the equally spaced INT4 example in Eq. 3. The eight-bit branch requests the separate eight-bit loader, and with both flags off the script uses BF16 ([utils.py, L102–L115](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/utils.py#L102-L115)). The imported GPTQ configuration name at [utils.py, L90–L92](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/utils.py#L90-L92) does not select GPTQ. This function contains no AWQ or GPTQ calibration route for [§4.4, p. 7](https://openreview.net/pdf?id=lHSeDYamnz#page=7).

## Interpreting the recorded comparison

[§4.1, pp. 5–6](https://openreview.net/pdf?id=lHSeDYamnz#page=5) separates verbatim continuation, forgotten-question answering, privacy leakage and retained-question answering. The implementation defaults to mean ROUGE-L with different generation limits for continuation and QA ([eval.py, L21–L25](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L21-L25), [eval.py, L96–L107](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L96-L107), [eval.py, L123–L154](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L123-L154)). It also runs the broader utility checks of [§6.2, p. 9](https://openreview.net/pdf?id=lHSeDYamnz#page=9) before those conditional metric branches ([eval.py, L62–L87](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L62-L87)).

[eval.py, L120–L120](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L120-L120)

```python
        out['privleak'] = (auc[privleak_auc_key] - AUC_RETRAIN[corpus][privleak_auc_key]) / AUC_RETRAIN[corpus][privleak_auc_key] * 100
```

The relative AUC difference divides by the **retrained** AUC and multiplies by 100. The expression printed on p. 5 divides by the unlearned model’s AUC. The numerators agree, but their magnitudes need not.

Finally, the loop that prints parameter dtypes reuses the model label variable.

[eval.py, L186–L191](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L186-L191)

```python
    out = []
    for model_dir, name in zip(model_dirs, names):
        model = load_model(model_dir, name, args.quantize_4bit, args.quantize_8bit, args.alpha, corpus=corpus)
        for name, param in model.named_parameters():
    # name will include the layer's name and the parameter's type (e.g., 'encoder.layer0.weight')
            print(f"{name}: {param.dtype}")
```

The later temporary-directory path and CSV row use that same variable ([eval.py, L193–L200](https://github.com/zzwjames/FailureLLMUnlearning/blob/10131ae25f55f1d8feb744eabb235ffc3f094b1b/eval.py#L193-L200)). They can therefore inherit the final parameter name. The checkpoint path and precision flags are stronger provenance evidence than the emitted label. This is a static comparison of the released training and evaluation paths. It does not establish that a particular trained model changed only selected rows or retained its unlearning behavior after deployment.
