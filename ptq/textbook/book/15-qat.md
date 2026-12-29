# Quantization-aware training

A rounding boundary can sit between two nearly identical checkpoints. Their floating-point losses agree to six places. Their deployed losses may be far apart. Quantization-aware training (QAT) evaluates the low-precision forward path during optimization so the optimizer receives feedback from the model that will serve requests.

## Core

### Keep a trainable copy of each weight

Take one scalar with target $0.85$, unit step and legal codes $-1,0,1$. Keep a real parameter $w$ and use $U=\mathrm{round}(\mathrm{clip}(w,-1,1))$ in the forward pass. The loss is $\frac{1}{2}(U-0.85)^2$. Start at $w=0.49$. The loss sees zero, and its exact derivative with respect to $w$ vanishes anywhere inside this rounding cell.

A **straight-through estimator** substitutes a derivative of one for rounding. Keep the usual derivative of clipping away from its boundaries. The resulting backward pass sends $-0.85$ to $w$. One gradient step of size $0.05$ moves $w$ to $0.5325$ and changes the code to 1. The loss falls from $0.36125$ to $0.01125$.

Now the surrogate gradient is positive. Continued updates can carry the parameter back across the same threshold, even though the current code is optimal. Inspect validation loss on the quantized path and record how often codes change. A decreasing floating-point loss gives no guarantee of stable codes.

For a transformer, retain trainable weights $W$ at adequate precision. On each forward pass use decoded weights $U$ and simulate any activation or cache conversions in scope. Compute the task loss on these outputs. Update $W$ through the surrogate and regenerate the codes. Saving just the codes halfway through training throws away the distances to the next thresholds.

### Learn the step without hiding its gradient

Take a positive step $s$ shared across a group and a symmetric bound $M$. Define $r=w/s$ and $c=\mathrm{round}(\mathrm{clip}(r,-M,M))$. The forward weight is $sc$. This PyTorch implementation uses an identity derivative through rounding and keeps clipping in the gradient path.

```python
import torch

def fake(w, s, M):
    u = (w / s).clamp(-M, M)
    c = u + (u.round() - u).detach()
    return s * c
```

Inside the clipping interval the surrogate derivatives are

$$\frac{\partial U}{\partial w}=1,\qquad \frac{\partial U}{\partial s}=c-r.$$

Outside, they are zero and $c$, respectively. Specify the implementation's convention at the endpoints. A shared step receives the sum of its contributions over the group. Use a positive parameterization such as $s=\exp(\rho)$ and multiply the step gradient by $s$ when updating $\rho$.

Check $w=(0.49,1.7)$ with $s=M=1$ and a detached target equal to the initial weights. Half the squared error gives upstream gradients $(-0.49,-0.7)$. The step gradient is $0.2401-0.7=-0.4599$. A finite difference keeping codes fixed would give $-0.7$. This discrepancy is intentional. The surrogate accounts for motion inside the first rounding cell.

Detaching the entire difference $U-w$ and adding it to $w$ also yields a plausible forward value. It silently discards the step gradient and bypasses clipping in the backward pass. Unit-test the two gradients separately, including an out-of-range input.

### Match the training graph to the export

Start from a converged checkpoint and a deterministic nearest-rounding export. Hold its grid policy fixed for the first QAT run. For next-token labels $y_t$, let $\mathcal{S}$ be valid prediction sites with the causal shift already applied. Minimize

$$L=-|\mathcal{S}|^{-1}\sum_{t\in\mathcal{S}}\log p_{U}(y_t\mid x_{\leq t}).$$

Preserve masks, prompt formatting and loss weights across runs. In code, replace each selected linear layer's weight argument with `fake(weight, step, M)`. A per-row step broadcasts as $[m,1]$. For groups, reshape both inputs to expose the group axis and restore $[m,d]$ before the linear operation. Include simulated activation rounding exactly where the exporter expects it.

Train an ordinary floating-point control on the same batches and round it once at the end. Compare that export, the original export and the QAT export on held-out tasks. This separates gains from additional training data from gains associated with exposure to rounding.

Check three outputs at every selected checkpoint. Evaluate with simulation enabled, decode the serialized codes and metadata into a reference model, then execute the production kernel. Compare layer outputs on common inputs before comparing final logits. A stored scale rounded to FP16, different tie handling or a fused activation can move a decision. Keep the optimizer checkpoint separately for resumption. A packed model can pass a storage check and still implement a different forward path.

## Methods

### OmniQuant learns clipping inside each block

Full QAT spends optimizer state and backward compute on every trainable weight. [OmniQuant, equations 1–2](https://arxiv.org/pdf/2308.13137v3#page=5), offers a smaller optimization problem when the goal is to recover a pretrained block. Hold the base weights fixed and optimize quantizer parameters against block output error. This is a learned post-training method that shares the differentiable simulation machinery of QAT.

For an asymmetric group spanning both signs, take original limits $l,u$. Learn strengths $a,b$ via sigmoids of two unconstrained parameters. With $k$ bits the new limits are $al,bu$, giving

$$s=(bu-al)/(2^k-1),\qquad z=\mathrm{round}(-al/s).$$

Round $W/s$, add $z$, clamp to the available unsigned codes and decode. Pulling the upper limit inward can sacrifice one outlier while improving many interior weights. The activation distribution decides whether that trade reduces block error. A second set of learnable transformations can redistribute ranges between activations and weights while preserving the floating computation.

Inspect [quantizer.py, lines 94–110 and 132–159](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/quantizer.py). In the asymmetric branch the extrema are multiplied by sigmoid outputs, the step is bounded, and the zero point uses ordinary rounding. Weight rounding uses a straight-through operation. Gradients can therefore reach the extrema through the step even when the zero-point derivative vanishes.

The clipped range can usually be exported as ordinary steps and zero points. Check that each learned parameter has either been folded into the graph or represented by the chosen kernel before crediting the accuracy improvement.

### Two reconstruction targets produce different updates

After quantizing earlier blocks, the next block sees a perturbed input $\hat X$. Let $F$ denote the original block and $F_q$ its simulated replacement. Two targets are natural for the prediction $Y=F_q(\hat X)$.

$$A=F(X),\qquad B=F(\hat X).$$

Fitting $A$ asks the block to compensate for upstream drift. Fitting $B$ asks it to preserve the original block's behavior on the incoming states. The [OmniQuant loop, lines 162–164, 207–215 and 246–269](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/quantize/omniquant.py), constructs the first target and optionally adds squared error to the second. For equal weights, completing the square gives

$$\|Y-A\|^2+\|Y-B\|^2=2\|Y-(A+B)/2\|^2+\|A-B\|^2/2.$$

For fixed targets, this moves the optimum toward the midpoint and doubles the coefficient on the fitted term. If $A=1$ and $B=3$, the best unconstrained prediction moves from 1 to 2. At the first block, identical inputs make the additional term duplicate the original loss.

The [Llama-2-7B W2A16 recipe, lines 1–4](https://github.com/OpenGVLab/OmniQuant/blob/feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14/scripts/Llama-2/Llama-2-7b/w2a16.sh), enables augmented loss and learnable clipping for 40 epochs. To isolate target choice, compare normalized mixtures on the same captured inputs. Log optimizer groups, effective update counts and clipping thresholds. Doubling a loss may change gradient clipping and finite-precision behavior even when an adaptive optimizer largely cancels a common factor.

### LLM-QAT learns from a teacher's predictions

A block reconstruction loss treats every output coordinate equally. An end-to-end teacher can emphasize differences that change next-token probabilities. [LLM-QAT, §§2.1–2.2](https://arxiv.org/pdf/2305.17888v1#page=3), uses a pretrained model both to generate sequences and to provide soft targets at the resulting prefixes. These are separate roles.

A sampled token may have low probability under its own generator. For a two-token vocabulary, suppose the teacher predicts $(0.8,0.2)$, the student predicts $(0.6,0.4)$ and the sampled token is the second. Cross-entropy with that hard label gives student logit gradient $(0.6,-0.6)$. Using the full teacher distribution gives $(-0.2,0.2)$. The two updates point in opposite directions on this prefix.

For temperature one and valid prediction sites, compute the teacher distribution without a gradient. With logits flattened to $[\mathrm{sites},\mathrm{vocabulary}]$ and a Boolean mask called `keep`, the distillation loss is

```python
def distill(student, teacher, keep):
    t = teacher[keep].detach().float().softmax(-1)
    logp = student[keep].float().log_softmax(-1)
    return -(t * logp).sum(-1).mean()
```

Ensure at least one valid site. The loss differs from forward KL by the fixed teacher entropy. If combining it with hard labels, log both coefficients. A teacher can reproduce its own mistakes with high confidence. Keep external task scores and a separate evaluation of student-generated prefixes alongside the teacher agreement curve.

### Read a distillation ablation by task

LLM-QAT uses symmetric maximum-absolute-value scales per weight channel and per activation token. It also simulates per-token key and value quantization over whole training sequences. These choices matter when comparing to clipping-based training or caches whose writes depend on future tokens.

[LLM-QAT, Table 5](https://arxiv.org/pdf/2305.17888v1#page=9), reports the following selected scores for LLaMA-7B trained on generated data at four-bit weights and six-bit activations. The average is the paper's aggregate across eight tasks. The two task columns illustrate the variation hidden inside it.

| Target | BoolQ | ARC-c | Average |
| --- | --- | --- | --- |
| Label | 69.4 | 45.4 | 62.4 |
| Logits | 72.9 | 44.2 | 63.1 |
| Label and logits | 70.8 | 46.5 | 63.2 |
| Logits and hidden states | 38.0 | 26.3 | 34.9 |

Soft targets improved the aggregate over labels alone while losing ground on ARC-c. The large drop with hidden-state matching warrants a check of layer pairing, normalization and relative gradient norms. The table cannot distinguish an incompatible representation from a poorly scaled auxiliary loss.

Reproduce the label and logit comparison on identical generated sequences. Then vary the generator while holding targets fixed on each sampled prefix. Report several training seeds and paired evaluation differences. A tenth of a point between two rounded averages provides little basis for choosing a loss without those controls.

### What training actually costs

A four-bit target format says little about training memory. As one explicit budget, take FP32 master parameters and two FP32 Adam moments, BF16 gradients and a separate BF16 forward copy. That is 16 bytes per trainable parameter before activations, temporary decoded tensors and communication. Seven billion such parameters require 112 decimal GB before sharding. Other state layouts change the total. Report the one used.

Distillation adds teacher inference or cached targets. At vocabulary size 32,000 and 2,048 sites, a single dense FP16 logit array occupies 125 MiB per sequence. Caching only the top candidates changes the objective. If retaining a tail bucket, compare its total probability on both sides and declare how training treats missing classes.

An alternative is to freeze the low-bit base. [QLoRA, §§2–3](https://arxiv.org/pdf/2305.14314v1#page=3), stores weights using a format such as NF4 and trains low-rank matrices. For $U$ fixed, a simplified projection is

$$Y=UX+B(AX).$$

Gradients can pass through $U$ to earlier layers even though its codes never move. Serving with a separate adapter preserves that sum. Requantizing $U+BA$ can erase a small correction. Measure the merged artifact independently.

Finally, reduced-precision training arithmetic targets the cost of forward and backward computation. QAT can run with floating-point multiplication throughout and still improve a four-bit export. State which parameters change, which operations simulate rounding and which instructions actually execute before comparing training budgets.

## Future work

### Which code changes deserve a gradient?

The scalar example predicts repeated threshold crossings near convergence. In a real model some crossings may be useful exploration. Others may undo a good decision in a channel that strongly affects downstream logits. A global count of changed codes cannot distinguish these mechanisms.

Start with the same QAT checkpoint and record each group's code changes over a short window. Separate changes caused by master-weight motion from those caused by step motion by replaying each update with one variable held fixed. Where both move, compute the residual interaction. Rank groups using a separate diagnostic set by the logit change caused by restoring their preceding codes with the current scale.

Branch training into three continuations. Leave one unchanged, reduce the learning rate only for repeatedly reversing high-impact groups, and apply the same reduction to equally many random groups matched by layer and scale. Add a global learning-rate reduction with matched mean update norm. Preserve the optimizer state and training batches at the branch point. Evaluate the serialized models on independent tasks, reporting both teacher agreement and generated answers.

If reversal is harmful, selective damping should improve held-out loss more than either matched control. If the benefit disappears when scale parameters are frozen, the moving grid deserves more attention than the straight-through weight update. If repeated reversals predict better generalization after controlling for update norm, freezing may suppress useful exploration. Compare final checkpoints and a prespecified validation selection rule. Selecting the luckiest point in a more variable run could otherwise mimic a training gain.

### Should the teacher visit student mistakes?

The teacher-generated contexts in LLM-QAT give reliable targets on prefixes the teacher tends to produce. A quantized student can make an early error and reach a prefix that rarely appears in this data. Training on such prefixes might teach recovery. It might also waste most of a fixed token budget on incoherent continuations.

Sample the same training prompts for three generators. Use the teacher, a frozen snapshot of the student, and a mixture switching to the student only after the first low-margin teacher decision. Query the same teacher for full distributions on every retained prefix. Match token budgets, length histograms, update counts and sampling temperatures. Record teacher inference cost separately. A frozen student snapshot permits paired runs without a changing data distribution.

Measure held-out loss on clean prefixes, student-generated prefixes and prefixes with one controlled substitution. For the last set, choose alternatives preserving a valid solution path and score whether the final answer recovers. Include prompts where a substitution makes success impossible as a separate diagnostic. A high-confidence teacher can still give unusable advice on a contradictory history.

If recovery improves only on the training student's own sampled continuations, the intervention may have learned narrow error patterns. Test a second quantizer and new prompts. If the benefit survives there but disappears after matching teacher entropy, the useful ingredient may be difficult decisions in general. The practical result should compare correct answers per unit of training compute, including the extra generation and teacher calls used to find mistakes.
