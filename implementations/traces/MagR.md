# MagR and which samples actually shrink a weight row

Local revision `be9f784deca5d6f1ba78e8d25f19cfe50c7e624e` · [Paper](https://arxiv.org/abs/2406.00800v2) · [Algorithm 1](https://arxiv.org/pdf/2406.00800v2#page=6)

**Can you permute the calibration windows without changing the solver?** For a fixed layer, an accumulated Gram matrix is invariant to input order in exact arithmetic. This release also retains the last hooked activation matrix and feeds it alone to the magnitude reduction step. A faithful port must distinguish three objects with different roles. Replacing one with another can materially change the experiment even if all three come from the same hook.

## Follow the released four-bit path

The [README invocation](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/README.md#L15-L29) is `python llama.py meta-llama/llama-2-7b-hf wikitext2 --wbits 4 --magr`. The [loader](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/datautils.py#L10-L30) samples contiguous windows from training text. The [CLI defaults](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L278-L329) use 128 samples, seed zero, asymmetric grids, no grouping and 1% damping. [Initial capture](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L13-L68) disables cache, catches inputs to the first decoder block and retains the last attention mask and position IDs. At length 2,048 and hidden width 4,096, each half-precision activation buffer requires 2 GiB. There are two such buffers. Verify the catch count because a broad `ValueError` handler can also swallow an unrelated failure during capture.

[The block loop](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L87-L145) attaches hooks to all projections together unless `--true-sequential` requests four ordered subsets. The latter recollects activations after quantizing Q/K/V, then the attention output, then the MLP expansion pair, and finally fits the down projection. Either way, another forward pass through the finished block produces the next block's calibration input. For a projection with input width d and per-window token rows `X_s[2048,d]`, [GPTQ.add_batch](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L28-L64) maintains

| State | Value after N single-window calls | Consumer |
| --- | --- | --- |
| `self.X` | FP32 `X_N`, overwritten each time | MagR |
| `self.H` | `(2/N) Σ X_sᵀ X_s` | GPTQ |
| `self.XtX` | `Σ X_sᵀ X_s` | coordinate descent |

These are per projection. At d = 4,096 the two square FP32 arrays and the last window alone occupy 160 MiB. [The actual call](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L75-L99) resolves which data the proximal step sees, even though the paper presents it in terms of a supplied Hessian.

## Derive the operation before optimizing it

Write `W₀[m,d]` in PyTorch orientation. The paper's channel column becomes a row here. [The per-channel function](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L72-L95) computes an SVD, normalizes singular values by their maximum, reconstructs X and forms its Gram. Provided X is nonzero, this gives `G = XᵀX / σ_max(X)²`. A step in row orientation is

```text
V ← W − (W−W₀) G
W ← V − α Π₁(V / α)
```

Here Π₁ projects each row onto the unit L1 ball. [Sorting and cumulative sums](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L36-L69) determine the threshold for the active magnitudes. Subtracting that projection caps the largest absolute entries together. For example, with α = 0.5 the row (2, −1.8, 0.2) loses magnitudes (0.35, 0.15, 0), producing (1.65, −1.65, 0.2). A row already within the radius shrinks to zero. There is no explicit guard against dividing by a zero largest singular value.

The code's α is the actual proximal threshold after spectral normalization. The paper writes ηα for the threshold on its original objective. The release runs 200 iterations with α = 0.001 per row or 0.0001 [per contiguous group](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/MagR.py#L152-L194), whereas the [experimental description](https://arxiv.org/pdf/2406.00800v2#page=8) specifies 150. Grouped fitting requires exact divisibility. It uses a reduced SVD and groups only the projection. The gradient still accounts for correlations across group boundaries. The per-channel path requests a full SVD before slicing. At d = 11,008 a full square FP32 right factor takes 462.25 MiB even with 2,048 observed rows.

## Separate the fitted weight, rounded weight and returned weight

[The driver](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L73-L113) sets the [scale multiplier](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L56-L77) β to 1 at four bits, 0.9 at three and 0.8 at two. Group sizes 128 and 64 override β to 0.95 and 1 respectively. [GPTQ](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L100-L174) clears dead columns, optionally sorts by diagonal energy, factors the damped inverse into an upper triangle and feeds rounding error forward within 128-column blocks and then across blocks. The initial grid has already been fit to the shrunk weights. Logged GPTQ error therefore omits the initial change from W₀.

There is another optimization even at four bits. [After restoring column order](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/optq.py#L182-L244), a diagonal view adds 0.75 times the mean diagonal directly into `self.XtX`. Call the modified Gram S. The code divides column j by `S[j,j]+0.1`, forms a target product with `W_orig`, then zeros the normalized diagonal for subtracting neighbors' contributions. Within each sweep it corrects for already revised coordinates before rounding. The final assignment writes `Q_CD` in the layer dtype. The log above this loop excludes this refinement. Two bits selects 30 sweeps, consistent with the [paper's dagger variant](https://arxiv.org/pdf/2406.00800v2#page=8). Other widths still select one, even without `--magr`. In that baseline `W_orig = W` aliases a tensor subject to in-place feedback unless later rebound. Clone the reference explicitly when testing a fixed-target baseline.

## Two interruption points for a reproduction

Use a synthetic row (2, 1), α = 0.25 and two one-token windows A = (1, 0) and B = (0, 1). Both orders have aggregate Gram I. After one proximal step the row is (1.75, 1). After two steps, A last restores the first coordinate before shrinking and gives (1.75, 1). B last gives (1.50, 1). Compare here before GPTQ obscures the difference. Then snapshot Q before and after coordinate descent and score both against the same held-out dense outputs.

Finally, [main](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L339-L361) bypasses the sequential solver under `--nearest`, so adding `--magr` there does not test MagR plus RTN. Evaluation uses the [decoded weights](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L201-L245) before saving. The optional [packer](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/llama.py#L249-L261) always targets [three bits and one scale per output](https://github.com/AozhongZhang/MagR/blob/be9f784deca5d6f1ba78e8d25f19cfe50c7e624e/quant.py#L137-L185). A code of eight in the first slot already overlaps the next slot. Do not infer a working grouped or four-bit archive from perplexity. The reported single A100 setup, end-to-end quality and packed inference remain unverified here.

[Compare implementations](../rounding.md) · [Check the arithmetic](../checks/solvers.py)
