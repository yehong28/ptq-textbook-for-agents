# Rotations in transformers

An orthogonal change of coordinates preserves the dense network only if every consumer understands the new coordinates. To implement it, draw the edges between operators first. Some edges can carry a new basis for free. Others require a transform on every token.

## Core

### What changes when the norm stays fixed?

Let $W$ have shape $m\times d$, $X$ have shape $d\times n$ with tokens in columns, and $R$ be orthogonal. Use $X'=RX$ and $W'=WR^\top$. Their product is unchanged. The input second moment becomes

$$H'=RHR^\top,\qquad H=XX^\top/n.$$

If the transformed weight reconstruction is $U'$, the original-coordinate reconstruction is $U=U'R$. With $E=W-U$, the exact weight-only output loss is

$$\|EX\|_F^2/n=\mathrm{tr}(EHE^\top).$$

The rotation preserves the eigenvalues of $H$. Its opportunity comes from changing the coordinates presented to a quantizer that groups values along fixed axes. A max-based group scale depends on $\|x\|_\infty$, which can change even though $\|x\|_2$ cannot.

For a normalized four-point Hadamard transform, $(4,0,0,0)$ becomes $(2,2,2,2)$. Apply the same transform again and the peak doubles. Both inputs have length 4. A rotation chosen for one distribution can concentrate another.

Measure the peak **within each deployed group**, the fraction clipped and the reconstruction loss on held-out tokens. A smaller maximum across a whole tensor may leave most of the scales used by the kernel untouched.

### A reference implementation for one edge

Start with one projection. Put a fixed sign on each input coordinate, then apply a normalized Hadamard transform. Signs change which sums cancel. The inverse applies the transform first and the signs last. Use one set of signs for the entire experiment.

For a small power-of-two width, build the matrix explicitly as a test oracle. This PyTorch sketch takes CPU floating-point tensors, a sign vector containing only $-1$ and $+1$, and a function that returns decoded quantized weights.

```python
def rotated(W, X, signs, fake_w):
    W, X = W.double(), X.double()
    d = W.shape[1]
    assert d and (d & (d - 1)) == 0
    H0 = W.new_ones(1, 1)
    while len(H0) < d:
        top = torch.cat((H0, H0), dim=1)
        bot = torch.cat((H0, -H0), dim=1)
        H0 = torch.cat((top, bot))
    R = H0 * signs / d**0.5
    A, Z = W @ R.T, R @ X
    torch.testing.assert_close(A @ Z, W @ X)
    return fake_w(A) @ Z
```

Compare with `fake_w(W) @ X` on the same tokens. Enable input rounding on both paths in a separate trial. Then replace the explicit transform with a fast implementation. Check its output against the oracle before testing the inverse. Two implementations that share a permutation error can pass a round trip.

A direct rewrite leaves a rotation at the input of every projection. The next question is how many of these multiplications can disappear into existing parameters.

## Methods

### QuaRot and the residual stream

QuaRot uses one residual basis $R$ throughout a pre-normalized decoder. Adjacent layers can now exchange rotated states directly. For a residual update $h+f(h)$ the branch must return $Rf(h)$ given $Rh$. Returning the old coordinates corrupts the addition.

Write $N$ for RMS normalization without its learned gain and $G$ for the diagonal gain. Since $N(Rh)=RN(h)$, a reader $W$ of the normalized state can consume the rotated state through

$$W'=WGR^\top,\qquad W'N(Rh)=WGN(h).$$

Fuse the gain into **every** reader and replace it with ones in the norm. Rotate any branch output bias along with its weight. With column activations the basic rewrite is

| Site | Replacement |
| --- | --- |
| Embedding stored as vocabulary by width | Right multiply by $R^\top$ |
| Q, K, V after one norm | Each uses $WGR^\top$ |
| Gate and up after another norm | Use that norm’s gain |
| Attention output and MLP down | Left multiply by $R$ |
| Final vocabulary projection | Include the final gain before $R^\top$ |

A tied embedding and vocabulary projection deserve a separate test. Absorbing a nonconstant final gain into the vocabulary projection alone can require two distinct tensors. Count the copy or keep an explicit operation at the output. Plain LayerNorm also subtracts a mean. An arbitrary rotation need not preserve the all-ones direction used in that subtraction.

See [QuaRot, pp. 4–5, Eqs. 3–4](https://arxiv.org/pdf/2404.00456v2#page=4) and [the graph rewrite, lines 230–251](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L230-L251). Transpose the paper’s row-token formulas.

### Attention values and shared heads

Inside one attention head, write $V$ with one value vector per column and let $p$ contain a query’s attention probabilities. A head-width rotation $S$ commutes with the weighted sum.

$$S(Vp)=(SV)p.$$

Fold $S$ into the output rows of the value projection. For each query head consuming those values, right multiply the corresponding columns of the output projection by $S^\top$. At runtime the cache can store values in their new basis and the output projection consumes the head results directly.

In grouped-query attention, suppose query heads 0 through 3 share value head 0. There is only one copy of $V_0$ in the cache. An offline rewrite gives all four readers the same $S_0$. For a contiguous head layout the local update, after the residual rewrite, is

```python
Wv[k] = S @ Wv[k]
for h in readers[k]:
    Wo[:, h, :] = Wo[:, h, :] @ S.T
```

Here `Wv` has shape [KV heads, head width, input width] and `Wo` has shape [output width, query heads, head width]. Use the actual head mapping when projections are fused or sharded.

Mixing different heads before attention is harder. Head 0 and head 1 generally have different $p$. A cross-head transform applied after their weighted sums can be undone in the output projection, but moving it before those sums changes the calculation.

[QuaRot, pp. 5–6, Stage 1c](https://arxiv.org/pdf/2404.00456v2#page=5) distinguishes the within-head and across-head factors.

### Queries, keys and rotary position

A query at position $i$ and key at position $j$ use position transforms $P_i,P_j$. Rotate both by the same orthogonal $S$ after position encoding. The unscaled logit is unchanged.

$$(SP_iq)^\top(SP_jk)=q^\top P_i^\top P_jk.$$

Putting the rotation into the projection weights instead produces $q^\top S^\top P_i^\top P_j S k$. Equality for every query and key requires $S$ to commute with the relative position transform.

Take a two-dimensional slice. Let the query and key both be $(1,0)^\top$. Their relative position transform is a quarter-turn. Their reference logit is zero. To expose an ordering bug, use a **different** key, $(0,1)^\top$, and let $S$ negate the second coordinate. A counterclockwise quarter-turn takes the key to $(-1,0)^\top$, scoring $-1$. Negating its second coordinate before the turn gives a score of $+1$. Applying $S$ to both vectors after position encoding preserves $-1$.

Test separated positions, a cache append and the next decode step. At equal positions the relative transform is the identity, so an incorrect pre-rotation can pass every such test.

[QuaRot, p. 6, Stage 1d, Eqs. 13–14](https://arxiv.org/pdf/2404.00456v2#page=6) places the transform after RoPE. Inspect [the wrapper, lines 288–303](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py#L288-L303). Its token-wide key path reshapes using hidden width. For grouped queries, check that the intended width is the number of stored KV heads times their head width before adopting that reshape.

### The cost of the online transform

In a gated MLP, the intermediate vector is $g=\mathrm{SiLU}(W_g x)\odot(W_u x)$. A dense rotation generally commutes with neither the nonlinearity nor the coordinatewise product. Apply $S$ after the gate and replace the down projection by $W_dS^\top$. With the residual rewrite already described, the combined matrix is $RW_dS^\top$.

A normalized Walsh–Hadamard transform at power-of-two width $d$ takes $\log_2 d$ stages. Each butterfly replaces $(a,b)$ by $(a+b,a-b)$. Normalize once by $1/\sqrt{d}$. Random signs applied before the transform must be reused in the inverse in reverse operation order.

At width 4,096 this costs 49,152 additions or subtractions per token, plus normalization. A separate kernel that reads a 16-bit vector and writes another transfers 16 KiB across that memory boundary if each element travels once. Fusion can eliminate the intermediate write and read. Time both paths.

For width 14,336, seven independent transforms of width 2,048 preserve dimension but mix only within a block. Alternatively, pad both the vector and the matching matrix columns with zeros up to 16,384 before applying a full transform. Retain every transformed coordinate. Truncating the last 2,048 after mixing can destroy the identity. Padding raises the down projection’s input width by about 14.3%.

Compare with [QuaRot, p. 5, Stage 1b](https://arxiv.org/pdf/2404.00456v2#page=5). The two width policies here illustrate alternatives a kernel designer can test.

### Learning a basis with SpinQuant

SpinQuant learns foldable residual and value rotations with the model weights frozen. The main experimental recipe optimizes with quantized activations and 16-bit weights, then applies GPTQ. A rotation selected using already quantized weights faces a different objective.

To implement a reference step for a square matrix $R$, let $G$ be the Euclidean gradient of the calibration loss. Take the skew-symmetric part of $GR^\top$ and use a Cayley step with a descending sign.

$$A=(GR^\top-RG^\top)/2.$$

$$(I+\eta A/2)R_{\mathrm{new}}=(I-\eta A/2)R.$$

Solve the system. In exact arithmetic the left multiplier and right multiplier define an orthogonal update because $A^\top=-A$. At zero step size the derivative of $R_{\mathrm{new}}$ is $-AR$. Its inner product with $G$ is $-\|A\|_F^2$. This is a useful sign check on a smooth test loss. A surrogate gradient through rounding need not decrease the actual discrete loss.

A dense residual rotation at width 4,096 alone takes 64 MiB in FP32. Budget gradients, optimizer state, matrix products and saved activations separately. Once folded, its training-time buffers can disappear from the exported model.

See [SpinQuant, pp. 5–6, Eqs. 2–4 and experimental setup](https://arxiv.org/pdf/2405.16406v4#page=5). The formula here is a reference solve. The [released optimizer, lines 136–171](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L136-L171) uses momentum, a negative transposed gradient and a capped step, with [five fixed-point refinements, lines 33–39](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L33-L39).

### Further reading and reproducible comparisons

To decide whether learning the basis paid off, hold the calibration budget and downstream quantizer fixed. Start with an identity control. Sample several random signed transforms and retain the individual scores. Compare learned rotations against both a typical random draw and a random search with comparable selection cost.

Run each basis through four checks.

**Dense equivalence.** Disable quantization. Undo the residual basis at comparison points. Check layer outputs, pre-softmax logits and cached decoding on prompts with unequal lengths. For learned matrices also report $\|R^\top R-I\|_F/\sqrt{d}$.

**Statistics.** Rotate the calibration vectors or recompute them. If the only change is $X'=RX$, conjugating $H$ is exact. After a different quantized prefix has changed the arriving inputs, that shortcut no longer applies.

**Factorial comparison.** Enable weight rounding, activation rounding and cache rounding separately, then together. Keep clipping, grouping, code format and solver order fixed. [QuaRot, p. 7, experimental settings](https://arxiv.org/pdf/2404.00456v2#page=7) and the [example runner’s defaults, lines 97–105 and 135–153](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/utils.py#L97-L153) expose several choices that can otherwise move with the rotation.

**Export and timing.** Save signs, head mappings and any unfused transforms with the artifact. Measure prefill separately from single-token decoding. A faster multiplication can be offset by a new launch, a materialized intermediate or communication when the transform spans shards. Compare at fixed input lengths and batch size before increasing concurrency.

## Future work

### Why does a learned rotation win?

Two rotations can have similar peak activation statistics and very different effects on the logits. A basis might simply suppress a few severe clipping events. It might also steer rounding errors away from directions to which the next block is unusually sensitive. These explanations predict different behavior when the clipping policy changes.

Start from the foldable rotations in [SpinQuant, §3](https://arxiv.org/pdf/2405.16406v4#page=5). Train several seeds. Draw random controls, matching the learned rotations on group-level peak and clipping distributions using a separate selection split. Report the matching error. If no random control comes close, the experiment has yet to isolate the second effect.

At a chosen edge, save a dense activation $h$ and the local quantization residual $\delta$ mapped back to the original basis. Let $J$ be the Jacobian from that edge to the next block’s output on the dense path. Compare $\|\delta\|_2^2$ with $\|J\delta\|_2^2$ by Jacobian-vector products. Also inject the actual perturbation and measure the finite change. This checks whether the local linearization holds at the chosen precision.

Repeat after widening the clipping range and after refitting weight groups. Keep the sample order and quantization seed fixed. A gain that vanishes once saturation is matched weakens the alignment explanation. Lower propagated error at matched residual norm, replicated on fresh documents and actual logits, strengthens it. Finally enable all quantized edges. A result confined to one injection may disappear through cross-layer cancellation.

### How much mixing can a shard afford?

The down projection is a useful place to challenge the assumption that every intermediate feature should mix with every other one. Its input can be split across devices. A full transform over this dimension may demand communication before the local matrix products. [QuaRot’s online MLP transform](https://arxiv.org/pdf/2404.00456v2#page=5) supplies a dense-model reference against which to test cheaper placements.

Start with the layout that the serving stack already shards. Compare independent signed transforms per shard, a full transform and a third option that permutes intermediate channels **offline** before applying local transforms. A permutation commutes with the elementwise gate when applied to both branches. Reorder the gate and up rows and the corresponding down columns before sharding. This changes which features can share a butterfly without inserting a new exchange at runtime.

Try balancing shards by the frequency of high-energy channels and compare against random permutations. If outliers tend to fire together, also try balancing the largest simultaneous loads observed per token. Fit the permutation on calibration only. Include permutation alone to measure its effect on weight grouping.

Match group size, tensor-parallel degree, quantizer and concurrency. Verify dense equivalence, then record tail clipping, held-out loss, collective bytes and the time actually exposed after overlap. If balanced local transforms match global quality, inspect whether the gain survives another domain and a different shard count. If only the global transform succeeds at equal marginal peaks, test whether rare correlated bursts explain the remaining gap. Replay those exact tokens and inspect their group ranges before averaging.
