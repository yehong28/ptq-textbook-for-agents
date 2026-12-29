# Low-precision training

A weight can survive a low-precision forward pass while its next hundred updates vanish. The numerical requirements for using a parameter and for changing it are different.

## Core

### A training step that makes no progress

Consider gradient descent on a scalar parameter $w$. Let $Q$ round to the nearest number in the storage format. A direct low-precision implementation stores

$$w_{t+1}=Q(w_t-\eta g_t).$$

Take $w_0=1$ in BF16 and a constant update $\eta g_t=2^{-10}$. The BF16 neighbor immediately below one is $1-2^{-8}$. Each update travels only a quarter of that gap. Rounding takes the result back to one. Repeating this step a thousand times has the same effect as doing nothing.

Now store an FP32 copy and perform the subtraction there. After four updates its value is $1-2^{-8}$. Even the rounded copy used by the next forward pass now changes. The gradient could be represented exactly throughout the original experiment. The information disappeared during subtraction and storage.

Classify each tensor by what it must preserve. Forward operands need a good approximation of the current signal. Partial sums need room for many contributions. A persistent parameter or optimizer state must retain small changes over time. A single format rarely serves all three roles equally well.

A useful initial diagnostic records the fraction of nonzero intended updates that leave a stored weight unchanged. Evaluate that fraction over several steps too. In a scheme with a master copy, a temporarily unchanged forward weight may be accumulating a perfectly healthy update.

### Count the operations and the persistent bytes

For $Y=WX$, let $G$ be the output gradient. The three large matrix products in training are

$$Y=WX,\qquad \nabla_X=W^\top G,\qquad \nabla_W=GX^\top.$$

They reuse the same operands in different orientations. If a block scale spans the reduction axis, the arrangement needed by the forward product may be unusable for a backward product. Include transpose and conversion time when evaluating a low-precision recipe.

The following example budgets one parameter with Adam and a separate high-precision master. It assumes a materialized gradient for every parameter, no sharding and no duplicate copies outside the table.

| State per parameter | Bytes |
| --- | --- |
| BF16 compute weight | 2 |
| BF16 gradient | 2 |
| FP32 master | 4 |
| FP32 first and second moments | 8 |
| Total | 16 |

A temporary FP8 copy used by a matrix multiplication can make the product faster while increasing peak memory. Compressing both moments to one byte each instead lowers this table to roughly ten bytes before the scales.

For an actual run measure peak live memory across the whole iteration. Activations saved for backward, workspaces and communication buffers may peak at different times. A format that shortens a product can also expose time spent waiting for gradient synchronization. Record tokens processed per second and tokens needed to reach a fixed validation loss.

## Methods

### Mixed precision separates the update from the product

[Micikevicius and colleagues](https://arxiv.org/pdf/1710.03740#page=3) combine a wider master copy with wide accumulation and loss scaling. These techniques protect distinct operations. The master preserves small updates. A wide accumulator protects sums. Loss scaling rescues small gradients during their computation.

Multiply the loss by a positive scalar $S$. In exact arithmetic every derivative of that loss is multiplied by $S$. A gradient too small for FP16 can now be carried through the backward pass. Restore the original scale before the optimizer interprets its magnitude.

```python
scaled = loss * S
scaled.backward()
grads = [p.grad for p in master if p.grad is not None]
for g in grads:
    g.div_(S)
if all(torch.isfinite(g).all().item() for g in grads):
    torch.nn.utils.clip_grad_norm_(master, max_norm)
    optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

Here `master` is a list of FP32 parameters connected to the graph through differentiable casts. A production scaler also adjusts $S$ and coordinates failures across ranks. Keep one scale during a gradient accumulation interval unless each contribution is unscaled before summation.

Clipping before unscaling changes the effective clipping threshold by a factor of $S$. A large scale can therefore change the optimizer even when every computed number is finite. Conversely, raising $S$ cannot rescue an update that disappears when it is finally added to a low-precision parameter.

### Stochastic rounding retains the mean update

[Gupta and colleagues](https://arxiv.org/pdf/1502.02551#page=3) study an alternative to deterministic rounding. Let $a\le x\le b$ be neighboring representable values with $a<b$. Round to $b$ with probability $(x-a)/(b-a)$ and to $a$ otherwise.

$$\mathbb{E}[Q(x)\mid x]=x,\qquad \mathrm{Var}(Q(x)\mid x)=(x-a)(b-x).$$

In the stalled BF16 example, take the lower neighbor with probability one quarter. The expected update now equals $2^{-10}$. With fresh independent draws the chance of no movement in four attempts is $(3/4)^4$, about 32%. An individual weight can wait a long time.

Unbiased arithmetic at a single step is weaker than unbiased training. Later gradients depend on earlier random weights. For a nonlinear gradient function $g$, generally $\mathbb{E}g(w)\ne g(\mathbb{E}w)$. At saturation there may also be no bracketing pair.

A test should estimate both the mean and variance of an update at fixed inputs. Then test the correlations between coordinates that share a random number stream. Reusing the same random draw over a block can preserve each marginal expectation while making the whole block jump together. Such correlated noise survives averaging far more readily than independent rounding noise.

Compare stochastic rounding with a master copy at equal memory and throughput constraints. Random generation and repeated conversions are real costs even if the optimizer stores fewer bytes.

### Eight-bit optimizers compress the history

For Adam, suppressing bias corrections for a moment, each coordinate carries two running averages.

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

The first is signed. The second is nonnegative and divides the update through $\sqrt{v_t}+\epsilon$. A quantization scheme that often sends small positive second moments to zero can greatly amplify the corresponding step.

[Eight-bit optimizers, Figure 1](https://arxiv.org/pdf/2110.02861#page=2) split the state into blocks, normalize each by its local absolute maximum and encode entries with a nonlinear quantization map. For the next update, reconstruct the moments, perform the arithmetic in a wider type and requantize. The block limits how many neighbors suffer from an exceptionally large entry.

Suppose the first moment incurs a fresh reconstruction error $\delta_t$ after each update. Holding gradients fixed, its discrepancy from an uncompressed history obeys

$$e_t=\beta_1e_{t-1}+\delta_t.$$

A persistent error of one sign can reach $\delta/(1-\beta_1)$ even when each individual error is small. The same calculation applies to the second moment, often with a longer memory.

Replay a recorded gradient stream through both optimizers and compare parameter updates. This isolates state compression. Then let both runs generate their own gradients. A difference seen only in the second experiment points to feedback between the changing model and the optimizer.

### FP8 training and the age of a scale

[FP8 Formats for Deep Learning](https://arxiv.org/pdf/2209.05433#page=3) pairs E4M3 forward operands with the wider exponent range of E5M2 for gradients. Both types often need an external scale. The current maximum gives a natural choice, but obtaining it requires a reduction before an ordinary tensor-wide cast.

[Delayed scaling in Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.19/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html) uses earlier maxima to choose the current scale. A cast can then record today’s maximum for a later iteration. Consider a simple predictor with a history of $h$ steps, a headroom factor $c\ge1$ and largest finite value $M$.

$$s_t=\frac{c}{M}\max_{1\le j\le h}\|X_{t-j}\|_\infty.$$

Initialize the history from a measured tensor and guard the zero case. A sudden spike may saturate before it reaches the history. A long history can then leave the scale too large for many steps, coarsening small values near the subnormal range.

Log saturation during the spike and newly created zeros afterward. Measure these separately for each operand of each product. A stable forward activation scale says little about the next backward gradient.

On restart, decide whether to restore the scale history or rebuild it. Restoring the weights and optimizer alone can change the first low-precision operations after resumption. A controlled restart test compares intermediate casts before comparing final loss curves.

## Future work

### Can an optimizer identify which state needs protection?

The first and second moments need different kinds of accuracy. An error in the first can reverse the sign of a small update. An error in the second can turn a routine update into an outlier. Spending equal bits on both is convenient. How costly is that convenience?

Record short gradient streams at initialization, after warm-up and late in training. Replay each from an identical saved optimizer state. Compare symmetric eight-bit storage with schemes that reserve a small high-precision budget for selected second-moment blocks or first-moment blocks. Charge block identifiers and scale metadata to that budget.

Choose blocks using only past observations. One predictor could track how often moment entries fall below the smallest nonzero level. Another could measure the change in the proposed parameter step when a newly computed moment is encoded and immediately decoded. The second predictor costs more but measures a quantity closer to the actual update.

A useful early result would be a ranking that transfers across phases. If the protected blocks turn over quickly, measure the traffic needed to change formats. Include a random allocation with the same turnover. An advantage that disappears under this control could come from periodic high-precision refreshes alone.

Finally run short training branches from the same checkpoints. Replay cannot detect changes to subsequent gradients. A policy that steadily improves update agreement yet worsens validation loss would warrant examining whether the reference optimizer itself is the right target for that stage.

### Can scale prediction anticipate a rare spike?

A delayed maximum cannot predict a spike caused by entirely new data. Some apparent surprises may instead be regular consequences of batch composition, sequence length or an optimizer transition. A predictor could exploit information already present before launching the kernel.

Start with a trace containing tensor maxima and the metadata available at launch. Build two histories. One follows the tensor across every step. The other keeps separate histories by context-length bucket. Compare them against a current-maximum reference. Give both predictors the same total history storage and tune headroom on an earlier segment.

Measure more than the fraction of clipped entries. Save the contribution of clipped entries to the following matrix product and the loss in small gradients after a spike. A large entry in a direction almost annihilated by the next operand is cheap to clip. Many erased small contributions can be expensive.

A shuffled-metadata control tests whether conditioning really helps. Shuffle labels within short intervals to preserve slow training drift. If the conditional predictor still wins by the same margin, the gain may simply come from holding older maxima in several smaller histories.

A promising predictor must also survive a restart and a change in the batch scheduler. Both alter the age distribution of its histories. Compare elapsed training time to the same validation target, including metadata handling. A more accurate scale that inserts a synchronization into every layer may eliminate the reason for predicting it in the first place.
