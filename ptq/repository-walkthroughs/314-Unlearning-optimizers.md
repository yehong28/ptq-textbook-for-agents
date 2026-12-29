# Unlearning optimizers | Which optimizer changes the model before the four-bit check?

**Yicheng Lang et al.** *Downgrade to Upgrade: Optimizer Simplification Enhances Robustness in LLM Unlearning*, ICLR 2026. [Conference manuscript](https://openreview.net/pdf?id=Sswng2ToR4#page=1) · [Local manuscript text](https://openreview.net/pdf?id=Sswng2ToR4) · [Pinned source tree](https://github.com/OPTML-Group/Unlearn_Optimizer/tree/933dda79b758104db22e5db8270ffd81b6dd316c). The local checkout is `ptq/codebases/git-clones/OPTML-Group/Unlearn_Optimizer/HEAD`.

This study uses quantization in two distinct roles. [§4, Eq. 3, p. 5](https://openreview.net/pdf?id=Sswng2ToR4#page=5) reduces the information in the optimizer’s update direction during unlearning. The four-bit GPTQ comparison on the same page changes model weights **after** unlearning. Only the latter is a deployment-time quantizer. The proposed hybrid in [§5, pp. 7–8](https://openreview.net/pdf?id=Sswng2ToR4#page=7) alternates gradient-based and function-evaluation-based updates before that check.

## Locating the hybrid run

The code README points to a dedicated `muse_hybrid.sh` ([code/README.md, L67–L79](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/README.md#L67-L79)). The checked-in hybrid invocations actually reside in `muse_zo.sh`, after each standalone zeroth-order run. The script’s relative paths assume the directory containing `unlearn.py`. Its BOOKS block selects 512-token examples, batch size four and a nominal learning rate of 3 × 10⁻⁵ ([code/scripts/muse_zo.sh, L4–L15](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/scripts/muse_zo.sh#L4-L15), [code/scripts/muse_zo.sh, L35–L47](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/scripts/muse_zo.sh#L35-L47)).

[code/scripts/muse_zo.sh, L48–L52](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/scripts/muse_zo.sh#L48-L52)

```bash
        --beta 0.1 \
        --coeff 20.0 \
        --zeroth_eps 0.01 \
        --max_steps  600 \
        --switch_steps 20
```

The NEWS block uses 10⁻⁵, retain coefficient 1, 1,000 steps and a switch interval of 50 ([code/scripts/muse_zo.sh, L56–L65](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/scripts/muse_zo.sh#L56-L65), [code/scripts/muse_zo.sh, L87–L105](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/scripts/muse_zo.sh#L87-L105)). The first-order comparison script selects `npo_gdr` in both cases with an epoch-based stopping rule ([code/scripts/muse_fo.sh, L10–L30](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/scripts/muse_fo.sh#L10-L30), [code/scripts/muse_fo.sh, L40–L60](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/scripts/muse_fo.sh#L40-L60)). Comparing the scripts therefore requires tracking total updates and effective learning rates alongside the optimizer names.

There is a concrete import problem before argument parsing. The launcher imports the baseline package ([code/baselines/unlearn.py, L1–L6](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/unlearn.py#L1-L6)). Its initialization imports the iterative trainer, which immediately imports the training utilities ([code/baselines/baselines/__init__.py, L1–L10](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/__init__.py#L1-L10), [code/baselines/baselines/iterative.py, L1–L2](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/iterative.py#L1-L2)).

[code/baselines/baselines/utils.py, L1–L2](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/utils.py#L1-L2)

```python
from .whos_harry_potter import WHPModelForCausalLM
from .task_vector import unlearn as tv_unlearn
```

The corresponding sibling modules are absent from the pinned baseline directory. The package also requests `adam_unlearn` from `zo_iterative.py` ([code/baselines/baselines/__init__.py, L8–L10](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/__init__.py#L8-L10)), whose visible entry is `zo_unlearn` ([code/baselines/baselines/zo_iterative.py, L1–L12](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/zo_iterative.py#L1-L12)) and which defines no `adam_unlearn`. These missing dependencies prevent treating the shell example as a verified run. The remaining source still specifies the intended objective and updates precisely enough to examine them.

## Holding the objective fixed

[§3, Eq. 1, p. 3](https://openreview.net/pdf?id=Sswng2ToR4#page=3) writes unlearning as a forget loss plus λ times a retain loss. The launcher dispatches `hybrid_npo_gdr` by its prefix, forwarding both dataset paths, the model name, β, λ under the name `coeff`, the finite-difference radius and the switching interval ([code/baselines/unlearn.py, L112–L130](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/unlearn.py#L112-L130)). The trainer loads the target and a reference copy for NPO ([code/baselines/baselines/hybrid_iterative.py, L34–L50](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L34-L50)). The ordinary loader requests BF16 weights without a quantization configuration by default ([code/baselines/baselines/utils.py, L93–L99](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/utils.py#L93-L99), [code/baselines/baselines/utils.py, L113–L128](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/utils.py#L113-L128)).

The text path divides each corpus into blocks, reserving an initial position for the beginning-of-sequence token ([code/baselines/baselines/dataset.py, L77–L103](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/dataset.py#L77-L103)). A forget example is paired with a retain example by modular indexing.

[code/baselines/baselines/dataset.py, L152–L159](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/dataset.py#L152-L159)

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

The collator supplies separate labels and attention masks ([code/baselines/baselines/dataset.py, L166–L181](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/dataset.py#L166-L181)). The reference model is put into evaluation mode and scored without gradients ([code/baselines/baselines/hybrid_iterative.py, L107–L111](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L107-L111), [code/baselines/baselines/hybrid_iterative.py, L151–L166](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L151-L166)). The forget helper offers negative cross-entropy for the gradient-ascent variant and a log-sigmoid for NPO.

[code/baselines/baselines/hybrid_iterative.py, L168–L173](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L168-L173)

```python
        loss = 0
        if 'ga' in self.loss_type:
            loss += -loss_f
        elif 'npo' in self.loss_type and 'simnpo' not in self.loss_type:
            neg_log_ratio = outputs_f_ref.logits - outputs_f.logits
            loss += -F.logsigmoid(self.beta * neg_log_ratio).mean() * 2 / self.beta
```

The expression named `neg_log_ratio` subtracts entire logit tensors. The mean therefore includes vocabulary coordinates and sequence positions. A sequence log-likelihood ratio would instead require normalizing the logits, gathering the realized labels and reducing across tokens. The first-order implementation uses the same raw-logit operation ([code/baselines/baselines/iterative.py, L176–L188](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/iterative.py#L176-L188)).

[code/baselines/baselines/hybrid_iterative.py, L190–L197](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L190-L197)

```python
    def _compute_unlearn_loss(self, model, inputs):
        forget_loss = self._compute_forget_loss(model, inputs)
        if '_gdr' in self.loss_type:
            retain_loss = self._compute_retain_loss(model, inputs)
            total_loss = forget_loss + self.coeff * retain_loss
        else:
            total_loss = forget_loss
        return total_loss
```

Both optimization phases call this function. The retain term is the causal model’s ordinary labeled loss ([code/baselines/baselines/hybrid_iterative.py, L179–L188](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L179-L188)). The top-level routine accepts β but omits it from the custom trainer construction ([code/baselines/baselines/hybrid_iterative.py, L69–L80](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L69-L80)). The trainer’s default of 0.1 matches the example ([code/baselines/baselines/hybrid_iterative.py, L92–L105](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L92-L105)). A change only to the launcher’s β would not change this branch.

## What “one bit” describes

The first-order trainer maps algorithm suffixes to optimizer constructors ([code/baselines/baselines/iterative.py, L68–L106](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/iterative.py#L68-L106)). SignSGD subtracts the learning rate times the elementwise sign of the gradient ([code/baselines/baselines/custom_optim.py, L21–L28](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/custom_optim.py#L21-L28)). SignAdam creates two full-shaped moment tensors and updates them with the raw gradient and its square ([code/baselines/baselines/custom_optim.py, L45–L63](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/custom_optim.py#L45-L63)).

[code/baselines/baselines/custom_optim.py, L66–L74](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/custom_optim.py#L66-L74)

```python
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(group['eps'])
                step_size = group['lr'] / bias_correction1

                # Standard Adam update (before sign)
                adam_update = exp_avg / denom
                # SignAdam: take sign of the Adam update
                p.data.add_(-step_size * adam_update.sign())
```

The sign is taken after forming the Adam direction. For a positive denominator it equals the sign of the first moment. The code also keeps the first-moment bias correction outside the sign. With β₁ = 0.9, the first nonzero coordinate step has magnitude 10η, while Eq. 3 written with a constant η gives η. Calling this a one-bit direction says nothing about the storage dtype of the model or its optimizer moments.

The eight-bit suffix creates bitsandbytes `AdamW8bit` ([code/baselines/baselines/iterative.py, L99–L104](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/iterative.py#L99-L104)). No explicit quantizer of the outgoing update vector appears in this dispatch. The class name alone cannot verify an eight-bit quantization of mₜ as written in Eq. 3. Likewise the example without a custom suffix delegates optimizer creation to the parent, with `adamw_torch` in its training arguments ([code/baselines/baselines/iterative.py, L53–L64](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/iterative.py#L53-L64), [code/baselines/baselines/iterative.py, L105–L116](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/iterative.py#L105-L116)).

## What a zeroth-order round computes

[§4, Eqs. 4–5, p. 6](https://openreview.net/pdf?id=Sswng2ToR4#page=6) average centered finite differences along random directions and relate their expectation to a smoothed objective. The hybrid samples one direction per step, built as a list of normalized tensors.

[code/baselines/baselines/hybrid_iterative.py, L134–L140](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L134-L140)

```python
    def _generate_perturb(self, model):
        perturb = []
        for param in model.parameters():
            if param.requires_grad:
                z = torch.randn_like(param)
                z = z / (torch.norm(z) + 1e-8)
                perturb.append(z)
```

Each trainable tensor is normalized independently. For P such tensors the squared norm of the concatenation is approximately P. A global unit vector would have squared norm one. The radius is therefore a per-tensor perturbation scale, with each block receiving roughly equal norm regardless of parameter count.

The step runs under `no_grad` while the model stays in training mode ([code/baselines/baselines/hybrid_iterative.py, L199–L206](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L199-L206)). The perturbation helper adds directly to parameter data ([code/baselines/baselines/hybrid_iterative.py, L146–L149](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L146-L149)).

[code/baselines/baselines/hybrid_iterative.py, L209–L216](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L209-L216)

```python
        self._apply_perturb(model, perturb, eps)
        loss1 = self._compute_unlearn_loss(model, inputs)
        loss1_scalar = loss1.detach().item()

        # Perturb model: theta - 2*eps*z (so now at theta - eps*z)
        self._apply_perturb(model, perturb, -2 * eps)
        loss2 = self._compute_unlearn_loss(model, inputs)
        loss2_scalar = loss2.detach().item()
```

[code/baselines/baselines/hybrid_iterative.py, L219–L222](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L219-L222)

```python
        self._apply_perturb(model, perturb, eps)

        # Central difference gradient estimate
        grad_estimate = (loss1_scalar - loss2_scalar) / (2 * eps)
```

Starting at θ, the three additions take the weights to θ + εz, then θ − εz, then back toward θ. This implements the centered estimator with one pair of evaluations. Both sides evaluate the same forget and retain examples. The perturbations are applied in parameter dtype. Exact restoration in real arithmetic does not guarantee bitwise restoration after BF16 additions and subtractions.

The code uses β₁ = 0.95, β₂ = 0.9 and a denominator guard of 10⁻⁸ for its AdaZO-style state ([code/baselines/baselines/hybrid_iterative.py, L116–L132](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L116-L132)). It multiplies the scalar directional derivative by each block of the sampled direction.

[code/baselines/baselines/hybrid_iterative.py, L234–L243](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L234-L243)

```python
        for param, z, buf in zip(model.parameters(), perturb, self._r_adazo_buffers):
            if param.requires_grad:
                g = grad_estimate * z  # ZO gradient estimate

                buf['m'].mul_(beta1).add_(g, alpha=1 - beta1)
                buf['v'].mul_(beta2).addcmul_(buf['m'], buf['m'], value=1 - beta2)

                denom = (buf['v'].sqrt() + zeta)
                step = lr * buf['m'] / denom
                param.data.add_(-step)
```

The second buffer averages the square of the **updated first moment**, unlike the raw-gradient square in the SignAdam code. The update uses the training-argument learning rate with no explicit bias correction here. The standalone zeroth-order branch has the same two evaluations and moment construction ([code/baselines/baselines/zo_iterative.py, L195–L218](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/zo_iterative.py#L195-L218), [code/baselines/baselines/zo_iterative.py, L224–L245](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/zo_iterative.py#L224-L245)). The separate first-order randomized-smoothing baseline instead perturbs once, evaluates both losses, restores the parameters and backpropagates through the evaluated objective ([code/baselines/baselines/rs_iterative.py, L108–L123](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/rs_iterative.py#L108-L123), [code/baselines/baselines/rs_iterative.py, L172–L192](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/rs_iterative.py#L172-L192)).

## Which phase ends the run?

[§5, p. 7](https://openreview.net/pdf?id=Sswng2ToR4#page=7) specifies N first-order steps followed by N zeroth-order steps, ending with a zeroth-order round. The implementation starts its local counter at zero ([code/baselines/baselines/hybrid_iterative.py, L111–L114](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L111-L114)).

[code/baselines/baselines/hybrid_iterative.py, L251–L257](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L251-L257)

```python
        if self._step_count < self.switch_steps:
            step_type = "fo"  # first phase FO
        elif remaining_steps <= self.switch_steps:
            step_type = "zo"  # last phase ZO
        else:
            cycle_index = ((self._step_count - self.switch_steps) // self.switch_steps) % 2
            step_type = "zo" if cycle_index == 0 else "fo"
```

For the 600-step BOOKS example, steps 0–19 are first order and 20–39 are zeroth order. The pattern gives 15 cycles, ending at step 599. The NEWS example gives ten cycles of 100. The explicit final-window test also forces a zeroth-order finish when a longer run does not divide evenly into full cycles. The counter advances per call to `training_step` ([code/baselines/baselines/hybrid_iterative.py, L275–L276](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L275-L276)).

The first-order optimizer is created lazily and kept across switches.

[code/baselines/baselines/hybrid_iterative.py, L262–L272](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L262-L272)

```python
            if self._adam_optimizer is None:
                params = [p for p in model.parameters() if p.requires_grad]
                
                self._adam_optimizer = torch.optim.Adam(params, lr=1e-5)

            model.train()
            inputs = self._prepare_inputs(inputs)
            self._adam_optimizer.zero_grad()
            loss = self._compute_unlearn_loss(model, inputs)
            self.accelerator.backward(loss)
            self._adam_optimizer.step()
```

Its hard-coded 10⁻⁵ rate differs from the 3 × 10⁻⁵ read by the zeroth-order step for BOOKS ([code/baselines/baselines/hybrid_iterative.py, L228–L232](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L228-L232)). Both sets of moments survive their inactive phases. No quantized checkpoint is produced at a phase boundary.

There is an additional integration issue. The training arguments request an outer AdamW optimizer ([code/baselines/baselines/hybrid_iterative.py, L55–L67](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L55-L67)), while the branch above performs its own Adam update and leaves the gradients populated. The environment selects Transformers 4.40 ([code/environment.yml, L29–L32](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/environment.yml#L29-L32)). The ordinary [Transformers 4.40.0 training loop](https://raw.githubusercontent.com/huggingface/transformers/v4.40.0/src/transformers/trainer.py) performs an optimizer step after `training_step` on an update boundary. The private Adam instance is separate from the trainer’s optimizer. If the imports were supplied and that loop ran as written, a first-order iteration could therefore apply a second update using the existing gradients. The zeroth-order step directly mutates parameters without generating those gradients. This difference matters when interpreting the nominal step count.

## The four-bit evaluation boundary

The training routine disables the KV cache and saves the final model ([code/baselines/baselines/hybrid_iterative.py, L81–L83](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/hybrid_iterative.py#L81-L83)). The evaluation script accepts bit flags and passes them into a separate loader.

[code/eval.py, L184–L193](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/eval.py#L184-L193)

```python
        model = load_model(
            model_dir,
            name,
            quantize_2bit,
            quantize_4bit,
            quantize_8bit,
            alpha,
            corpus=corpus
        )
        tokenizer = load_tokenizer('../news_target')
```

The tokenizer path here is fixed to a local NEWS directory even for another corpus. More importantly, the top-level `utils` module and the `LLama_factory` package imported by the evaluator ([code/eval.py, L1–L14](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/eval.py#L1-L14)) are absent from this checkout. The similarly named training utility has a different signature and a separate eight-bit loader ([code/baselines/baselines/utils.py, L57–L64](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/utils.py#L57-L64), [code/baselines/baselines/utils.py, L130–L151](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/baselines/baselines/utils.py#L130-L151)). It cannot establish the four-bit GPTQ calibration, grouping, packing or inference path referenced in [Figure 1, p. 5](https://openreview.net/pdf?id=Sswng2ToR4#page=5).

The evaluation body does show how verbatim continuation and the two question-answering splits are selected ([code/eval.py, L57–L68](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/eval.py#L57-L68), [code/eval.py, L84–L116](https://github.com/OPTML-Group/Unlearn_Optimizer/blob/933dda79b758104db22e5db8270ffd81b6dd316c/code/eval.py#L84-L116)), consistent with the MUSE comparison in [§3, p. 4](https://openreview.net/pdf?id=Sswng2ToR4#page=4). The release supplies enough source to compare optimizer arithmetic and phase scheduling. A matched before-and-after GPTQ evaluation remains unverified because the evaluation loader is missing.
