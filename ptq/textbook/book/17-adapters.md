# Fine-tuning quantized models

Consider a team maintaining twenty specialized versions of one model. They can keep twenty copies of the weights or share a frozen model and learn twenty small corrections. Compressing the shared weights saves memory across all twenty deployments. It also gives every correction a new error to contend with.

## Core

### Freeze the base and learn a residual

Let $W$ be an $m$ by $d$ weight matrix. A decoder reconstructs $U$ from its packed representation. Leave those codes and scales fixed. For a new task learn an additive update of rank at most $r$.

$$y=Ux+\lambda B(Ax),\qquad A\in\mathbb{R}^{r\times d},\quad B\in\mathbb{R}^{m\times r}.$$

This replaces $md$ trainable entries by $r(m+d)$. At $m=d=4096$ and $r=16$ the update has 131,072 entries, one part in 128 of the base matrix. The scalar $\lambda$ controls its strength.

Start with an ordinary four-bit group quantizer and a wider type for the adapter. Use a random $A$ and zero $B$. The initial function is exactly $Ux$. If both factors were zero, neither would receive a gradient on the first step.

There are two useful references. Train the same adapter on $W$ to estimate the cost of compressing the frozen base. Evaluate $U$ with the adapter disabled to measure how much the new training accomplishes. Keep the optimizer, data order and trainable projections matched across the two training runs.

### What the backward pass still needs

Write $g$ for the gradient with respect to one output column $y$. At a fixed decoded $U$, the gradients are

$$\nabla_B=\lambda g(Ax)^\top,\qquad \nabla_A=\lambda(B^\top g)x^\top,$$

$$\nabla_x=U^\top g+\lambda A^\top(B^\top g).$$

The base needs no parameter gradient or optimizer moments. Its transpose still participates in the gradient sent to earlier layers. Wrapping the entire frozen operation in a no-gradient context can silently remove that term.

```python
def adapted(x, packed, A, B, gain, decode):
    with torch.no_grad():
        U = decode(packed).detach().to(x.dtype)
    base = x @ U.T
    return base + gain * ((x @ A.T) @ B.T)
```

This reference uses rows of a batch as inputs. It deliberately materializes the decoded matrix. An efficient implementation can decode tiles in a kernel or reconstruct them during backward to avoid retaining a wide copy. Check the input gradient as well as both adapter gradients against the reference.

Activation memory remains. Computing the gradient of $A$ needs the original $x$ or a way to recompute it. When sequences grow long, the base may fit comfortably while the saved inputs exhaust memory. Measure peak memory as a function of context and microbatch size before deciding how much additional rank is affordable.

## Methods

### LoRA and the meaning of a merge

[LoRA](https://arxiv.org/pdf/2106.09685#page=4) uses a low-rank update with a frozen pretrained matrix. In real arithmetic, multiplying by $U+\lambda BA$ gives the same output as the separate branches. A wide merged matrix removes the second branch at the cost of storing the result in that wider format.

To keep a low-bit deployment, the merged weights need encoding again. Write $Q$ for encode followed by decode and $D=\lambda BA$. Three possible effective weights are

$$Q(W)+D,\qquad Q(Q(W)+D),\qquad Q(W+D).$$

The first matches a separately executed adapter. The second merges into the decoded weights and compresses again. The third applies the update to the original checkpoint before compressing.

Let the grid consist of integers, $W=0.49$ and $D=0.2$. These three expressions yield $0.2$, zero and one. The middle operation erases the update. The last crosses a threshold the adapter never saw in training.

Refitting scales gives the encoder additional freedom. It also allows an update in one coordinate to change the reconstruction of its untouched neighbors. Evaluate each exported variant from its saved bytes, using the same prompts. Keep the unmerged branch as a reference even when the serving budget demands a merged model. It reveals exactly what the export step costs.

### QLoRA and the four-bit codebook

[QLoRA, Section 3](https://arxiv.org/pdf/2305.14314#page=4) stores the frozen model in four bits and applies wider arithmetic to decoded weights and trainable adapters. Its NormalFloat representation, NF4, uses a fixed nonuniform table with 16 entries. A four-bit code is a table index.

The table is derived from quantiles of a normal distribution, with a construction that includes zero. For a block with absolute maximum $s>0$, choose an index $c_i$ close to $w_i/s$ and reconstruct $sT[c_i]$. A single large value can still compress the rest of the block toward the center. The table offers more resolution there than an equally spaced grid over the same range.

The normal distribution is a design assumption. After division by the block maximum, at least one entry of every nonzero block has magnitude one. That point mass alone distinguishes the normalized population from a continuous normal law. Check errors separately for the element setting the maximum and for its neighbors.

Compare NF4 and uniform four-bit codes with the same block size, scale representation and adapter configuration. Measure the initial gap before training and the remaining gap after the same number of updates. A codebook that reduces the initial error but makes little difference at the end may still shorten training. Record the first step at which each run reaches a prespecified development target.

### QLoRA also compresses the scales

A four-bit weight with an FP32 scale for every 64 weights costs 4.5 bits before padding. The scale alone accounts for one ninth of those bits. [QLoRA’s double quantization](https://arxiv.org/pdf/2305.14314#page=5) centers and quantizes the first-level constants, then shares a second-level constant across blocks.

With one byte per first-level constant and one FP32 constant per 256 of them, the scale cost becomes

$$\frac{8}{64}+\frac{32}{64\cdot256}=0.126953125\quad\mathrm{bits/weight}.$$

The saving is about 0.373 bits per weight, ignoring the centering offset, partial blocks and allocation overhead. For a billion weights that is roughly 46.6 MB in decimal units.

Scale error has a recognizable signature. With table indices fixed and scale perturbation $\delta$, every decoded weight in a block changes by $\delta T[c_i]$. For input $x$ the change in a block’s contribution is

$$\delta\sum_{i\in g}T[c_i]x_i.$$

Treating those changes as independent noise misses their shared direction. To isolate this effect, freeze the indices and toggle only the second quantizer. Then refit the indices with the deployed scales and see how much error remains.

QLoRA also uses paged optimizer states to handle memory spikes. Residency and transfer time are separate from the persistent bits counted above. A memory trace covering only steady iterations can miss the first long batch that triggers a transfer.

### LoftQ gives the adapter a job before training

A zero initial update leaves the entire base quantization error in the model. [LoftQ, Algorithm 1](https://arxiv.org/pdf/2310.08659#page=7) alternates between a quantized matrix and a low-rank correction. Absorb the adapter multiplier into the factors and start with $D_0=0$.

$$U_t=Q(W-D_{t-1}),\qquad D_t=\mathrm{SVD}_r(W-U_t).$$

Here $\mathrm{SVD}_r$ means reconstructing from the largest $r$ singular components. For a fixed $U_t$ it minimizes the residual Frobenius norm among rank-$r$ corrections. The squared error left over is the sum of squared discarded singular values. A practical group quantizer may only approximate its own half of this alternating optimization.

Take an initial residual with diagonal entries 0.4 and 0.1 and zeros elsewhere. A rank-one initialization removes the 0.4 term, reducing squared error from 0.17 to 0.01. Now suppose the second input has 100 times the second moment of the first. Removing the smaller term instead would save more output error.

A low-rank initialization can also consume directions useful for the downstream task. Compare a zero update, a residual initialization and a random update with the same norm. Record the initial function, adaptation speed and final quality. A method that starts closer to the original model need not finish closer to the task optimum.

## Future work

### Should the adapter repair the base or learn the task?

The same rank can be spent restoring the pretrained function or changing it. These goals are compatible when the missing directions are also the ones a task needs. They can compete when the task requires changes orthogonal to the dominant quantization residual.

Estimate two subspaces from separate development data. For the first, compute leading directions of the output error $(W-U)X$. For the second, train an adapter on the original high-precision model and collect its output change on the same inputs. Compare subspaces using the singular values of the product of their orthonormal bases, with one transposed. Near-one values indicate shared directions.

Allocate a fixed total rank in three ways. Initialize all of it for repair and allow it to move. Freeze a small repair component and train the rest. Initialize the entire update to zero. Match the number of stored parameters and report the different trainable counts and compute separately. A random frozen component controls for the effect of reducing trainable rank.

If shared directions predict when repair helps, the overlap should forecast outcomes on new tasks and layers. A correlation measured only after tuning the rank on each task is weak evidence. Freeze the decision rule before moving to a new family.

Computing a high-precision task adapter is expensive. Its role here is to test the explanation. If the explanation survives, the next question is whether a few initial task gradients can predict the same overlap cheaply.

### Can several adapters share one better base?

A service hosts many adapters on one quantized model. Replacing the base with a more accurate quantization can degrade every existing adapter if they learned to cancel errors in the old one. The important quantity is the change in the deployed functions.

Hold all adapter factors fixed. Compare the old and new decoded bases, $U$ and $U'$. For a single layer the output difference on the same input is exactly $(U'-U)x$, independent of the adapter. Deeper layers receive different inputs for each task. The apparent simplicity of the single-layer result can therefore be misleading.

Try a small shared repair fitted to the base difference on a mixture of adapter inputs. Compare it with separate repairs under the same **total** storage budget. Include a control that merely keeps the old base. Measure the worst task regression as well as the mean. A shared correction that preserves a popular adapter but breaks a rare one may be unsuitable for a service with per-task guarantees.

To test whether the repair transfers, reserve several adapters completely during fitting. Replay both early and late layer activations from those tasks. A shared correction that works near the input but fails deeper in the model suggests that task-specific trajectory changes dominate.

Finally compare the reload and dispatch costs. A single shared repair might fuse into a common path. Many tiny task-specific repairs may require extra launches or force a different batching policy.
