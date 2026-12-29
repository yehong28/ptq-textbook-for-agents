# STEPQuant | When does a new state error reach the output?

**Anonymous authors.** *STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization*, ICLR 2027 submission. [Paper](https://openreview.net/pdf?id=OoetS6pSkM) · [Archived text](https://openreview.net/pdf?id=OoetS6pSkM) · [Pinned source](https://github.com/Dreamer-Toby/STEPQuant/tree/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6)

A recurrent head stores a matrix with one row per key coordinate and one column per value coordinate. A write affects future reads of that matrix. STEPQuant estimates how long a write error will survive, estimates which rows matter to a read, then uses the two estimates at different times. A calibration job fixes the precision map. The serving kernels fit new scales to the changing matrix at each decode step.

**Source boundary.** The checkout is `ptq/codebases/git-clones/Dreamer-Toby/STEPQuant/HEAD` at commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`. The path below follows the Qwen3.8-27B six-bit example and identifies where Kimi-Linear-48B-A3B-Instruct takes a different branch. The instructions require model paths, a calibration environment for the checkpoint and a separate serving installation with the plugin available to SGLang workers. See [README.md, L64–L74](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/README.md#L64-L74), [REPRODUCTION.md, L22–L47](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/REPRODUCTION.md#L22-L47) and [stepquant/sglang/__main__.py, L39–L48](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/__main__.py#L39-L48).

## 1. Calibrate on the state that would be written

**Main body.** Equations (2)–(5) and Proposition 1 ([p. 3](https://openreview.net/pdf?id=OoetS6pSkM#page=3)) distinguish the floating-point update $X_t$ from its stored reconstruction $\hat S_t$. With $A_t=(I-\beta_t k_t k_t^\top)D_t$, the head computes $X_t=A_t\hat S_{t-1}+\beta_t k_t v_t^\top$, reads $X_t^\top q_t$, then stores $Q_t(X_t)$. Holding the inputs and gates fixed gives $\Delta y_t=E_{t-1}^\top A_t^\top q_t$. The fresh rounding error at $t$ first enters the stored state. Its earliest possible effect on this head's readout is at $t+1$. The conditional identity alone cannot predict a whole autoregressive trajectory once generated tokens or gates change.

[README.md, L79–L80](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/README.md#L79-L80) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```bash
.venv-eval/bin/python -m stepquant.reproduction \
  --models qwen --formats stepquant6 --devices 0,1,2,3
```

The first requested format runs `calibrate` and writes both statistics and a plan. Additional formats would run `fit` on the saved statistics. This invocation requests only one. A resume manifest records commands, devices, source identity and completed output hashes ([stepquant/reproduction.py, L18–L41](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/reproduction.py#L18-L41), [stepquant/reproduction.py, L60–L87](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/reproduction.py#L60-L87)). Section 5 ([p. 6](https://openreview.net/pdf?id=OoetS6pSkM#page=6)) specifies 32 WikiText-2 training segments of 2,048 tokens. The release pins a dataset revision, joins the train entries with blank lines, tokenizes without special tokens and draws seeded random starts. Segments can overlap ([configs/calibration/paper.json, L1–L11](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/configs/calibration/paper.json#L1-L11), [stepquant/cli.py, L27–L40](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/cli.py#L27-L40)).

Each segment gets a model call with caching enabled. The collector exports the layer statistics, records checkpoint and token provenance, fits the plan and saves it ([stepquant/cli.py, L53–L88](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/cli.py#L53-L88)). Within the recurrent adapter, the code converts the inputs to float, repeats query and key heads to cover value heads if needed, applies optional L2 normalization and scales the query. It observes the state immediately after each delta update ([stepquant/adapters.py, L92–L114](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/adapters.py#L92-L114)).

[stepquant/core.py, L11–L15](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/core.py#L11-L15) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    retained = state * decay.unsqueeze(-1)
    residual = v - torch.einsum("bhk,bhkv->bhv", k, retained)
    updated = retained + k.unsqueeze(-1) * (beta.unsqueeze(-1) * residual).unsqueeze(-2)
    output = torch.einsum("bhk,bhkv->bhv", q, updated)
    return output, updated
```

This residual form expands directly to Eq. (2). The key reads the retained state, the residual corrects it along the key, and the query reads the corrected state. The calibration snapshots therefore sample the target of the write operation.

## 2. Estimate readout impact and lifetime separately

**Main body.** Section 4.1, Eqs. (9)–(10) ([p. 4](https://openreview.net/pdf?id=OoetS6pSkM#page=4), [p. 5](https://openreview.net/pdf?id=OoetS6pSkM#page=5)), assigns each row the mean square of its coefficient in the error readout. Applying $A_t^\top$ to the query first subtracts the key-aligned component scaled by $\beta_t$, then applies retention. The code handles one gate per head in Gated DeltaNet (GDN) and one per key row in Kimi Delta Attention (KDA).

[stepquant/core.py, L20–L24](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/core.py#L20-L24) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    q, k = q.float(), k.float()
    decay = log_decay.float().exp()
    if decay.ndim == q.ndim - 1:
        decay = decay.unsqueeze(-1)
    return (decay * (q - beta.float().unsqueeze(-1) * k * (k * q).sum(-1, keepdim=True))).square()
```

The observer accumulates this quantity and log retention over **every** token. State reconstruction has a smaller sample. Every eighth update is eligible for a seeded reservoir of 64 states per layer ([stepquant/calibration.py, L20–L44](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L20-L44), [configs/calibration/paper.json, L5–L9](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/configs/calibration/paper.json#L5-L9)). With the full protocol and one update per token, 65,536 updates give 8,192 eligible snapshots. Conflating these counts would understate the data behind the gate and readout estimates.

Section 3.2, Eqs. (6)–(8) ([p. 4](https://openreview.net/pdf?id=OoetS6pSkM#page=4)), approximates survival using only the mean log retention $\ell_u$ of a unit. The multiplier is $\sum_{j=0}^{H-1}\exp(2j\ell_u)$, with $H=2{,}048$. Future key directions and gates could attenuate particular errors differently. This is a proxy for persistence.

[stepquant/core.py, L36–L39](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/core.py#L36-L39) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    x = 2 * mean_log_decay.double()
    safe = torch.where(x == 0, torch.full_like(x, -1), x)
    result = torch.expm1(horizon * safe) / torch.expm1(safe)
    return torch.where(x == 0, torch.full_like(result, horizon), result)
```

The ratio of two `expm1` values evaluates the geometric sum. Unit retention gives exactly 2,048 through the special case. Constant half retention gives about $4/3$. Equal instantaneous distortion can therefore carry very different costs before any bits are assigned.

## 3. Fit each candidate before pricing it

**Main body.** Sections 4.2–4.3 and Eqs. (11)–(14) ([p. 5](https://openreview.net/pdf?id=OoetS6pSkM#page=5), [p. 6](https://openreview.net/pdf?id=OoetS6pSkM#page=6)) represent the ordinary integer rows as $\hat X_{ij}=r_i c_j z_{ij}$. A row with mean absolute magnitude $m_i$ gets $r_i=\sqrt{m_i/w_i}$. The release floors the measured impact, raises it to $\gamma/2=1/8$ and divides by the within-head geometric mean of the powered values ([stepquant/core.py, L27–L29](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/core.py#L27-L29), Appendix C, Eq. (21), [p. 20](https://openreview.net/pdf?id=OoetS6pSkM#page=20)). High impact both reduces the row step at fixed column scale and increases the penalty in the column fit.

The reference implementation clamps scales to the positive FP16 range used here and rounds them through FP16. A first column scale comes from the largest normalized magnitude among integer rows. At six bits the ordinary symmetric integer range is $[-31,31]$ as in Eq. (3). KDA uses an additional $2^{8-b}$ factor so mixed widths can share a column scale. The four-bit budget can also assign GDN heads two bits, where groups of 32 value coordinates get separate row factors and the levels are $\{-3,-1,1,3\}$ ([stepquant/quantization.py, L49–L87](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/quantization.py#L49-L87), [stepquant/calibration.py, L76–L89](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L76-L89)).

[stepquant/quantization.py, L89–L97](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/quantization.py#L89-L97) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    z = encode(c)
    v = r_full * norm * z
    weights = w.square() * integer
    num = (weights * v * x).sum(-2, keepdim=True)
    den = (weights * v.square()).sum(-2, keepdim=True)
    c = _fp16_scale(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    z = encode(c)
    reconstructed = r_full * c * norm * z
    reconstructed = torch.where(integer, reconstructed, x.half().float())
```

For fixed preliminary codes, the numerator and denominator solve a weighted one-variable least-squares problem for each column. A zero denominator keeps the initializer. The code rounds the fitted scale, selects codes once more and reconstructs. This is one refit followed by reassignment. The FP16 pivots contribute zero weight to that fit and incur their own half-precision rounding error.

The candidate evaluation loops over snapshots. GDN averages the squared residual weighted by $w_i^2$ across the head. KDA retains separate row losses and averages unweighted squared residuals over value coordinates after the impact-aware fit. The code also measures the FP16 reference error ([stepquant/calibration.py, L47–L73](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L47-L73)).

[stepquant/calibration.py, L93–L97](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L93-L97) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
        w = impact_factors(s['omega']).to(device)
        mask = torch.zeros_like(w, dtype=torch.bool)
        d, fp = _distortions(s, candidates, w, mask, value_group_size, device)
        lifetime = lifetime_weight(s['log_decay'], horizon)
        cost = (d * lifetime[..., None]).reshape(-1, len(candidates))
```

Thus the temporal multiplier acts on an empirically measured reconstruction cost. The impact score has already affected reconstruction before this multiplication.

## 4. Choose pivots and allocate the remaining integer budget

The final paragraph of Section 3.2 ([p. 4](https://openreview.net/pdf?id=OoetS6pSkM#page=4)) describes retaining high-risk units in FP16. Table C1 and Appendix C.2 ([p. 20](https://openreview.net/pdf?id=OoetS6pSkM#page=20)) make the risk definition architecture dependent. The six-bit target allows 4, 6 or 8 integer bits. The four-bit target adds 2. The release concatenates unit costs across layers before selecting 32 of 2,304 Qwen heads or 512 of 81,920 KDA rows ([stepquant/calibration.py, L89–L106](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L89-L106)).

[stepquant/calibration.py, L107–L115](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L107-L115) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    integer_budget = nominal_bits * n - 8 * pivots
    if integer_budget < (n - pivots) * min(candidates):
        raise ValueError("too many pivots for nominal pre-pivot budget")
    if architecture == 'gdn':
        initial = allocate(cost, candidates, nominal_bits * n, architecture)
        choice = torch.searchsorted(torch.tensor(candidates), initial)
        risk = cost.gather(1, choice[:, None]).flatten()
    else:
        risk = cost[:, -1] - fp
```

For Qwen an initial dynamic program spends up to the full **nominal** budget. Each head is ranked by its residual cost at the precision assigned in that first pass. For KDA the last candidate is INT8, so the ranking measures the lifetime-weighted gain from moving INT8 to FP16. A stable descending sort picks the pivots. On KDA the code then measures the candidate losses again with those rows excluded from the shared integer fit. That matters when a pivot had set a column maximum for its neighbors ([stepquant/calibration.py, L116–L129](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L116-L129)).

[stepquant/allocation.py, L78–L81](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/allocation.py#L78-L81) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
def allocate(cost, candidates, budget, architecture):
    if not np.isfinite(np.asarray(cost)).all():
        raise ValueError("candidate distortion must be finite")
    return (allocate_dp if architecture == "gdn" else allocate_lagrangian)(cost, candidates, budget)
```

Qwen solves the remaining discrete problem by dynamic programming and backtracks from the cheapest reachable total ([stepquant/allocation.py, L17–L33](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/allocation.py#L17-L33)). KDA searches for a shared price per bit, then spends residual capacity on feasible upgrades ranked by gain per extra bit ([stepquant/allocation.py, L45–L75](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/allocation.py#L45-L75)). This repair need not find the globally optimal assignment. The plan records actual integer use separately from the budget and expands each GDN head width over its key rows ([stepquant/calibration.py, L130–L143](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/calibration.py#L130-L143)). The eight-bit debit per pivot is a budget convention. The stored pivot itself takes sixteen bits per value.

## 5. Reload the map and separate prefill from decode

**Main body.** Section 4.4 ([p. 6](https://openreview.net/pdf?id=OoetS6pSkM#page=6)) places the fixed map in SGLang's state pool and fuses the decode readout with the state update. The second README command connects that description to the saved plan.

[README.md, L82–L88](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/README.md#L82-L88) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-serving/bin/python -m stepquant.sglang \
  --model-path /path/to/Qwen3.8-27B --tp-size 4 \
  --state-format stepquant6 --plan artifacts/reproduction/plans/qwen-stepquant6.pt \
  --attention-backend triton --reasoning-parser qwen3 \
  --context-length 131072 --chunked-prefill-size 2048 \
  --mem-fraction-static 0.85 --served-model-name stepquant \
  --host 127.0.0.1 --port 31080
```

The launcher defaults to packed storage, enables asynchronous writeback for STEPQuant and requires a plan ([stepquant/sglang/__main__.py, L18–L29](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/__main__.py#L18-L29), [stepquant/sglang/__main__.py, L49–L71](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/__main__.py#L49-L71)). The plugin hooks the state pool, recurrent decode and extend operations, and graph capture ([stepquant/sglang/plugin.py, L37–L61](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/plugin.py#L37-L61)). The runtime loads format version 2, checks the nominal budget, maps model layer numbers to entries and slices heads by tensor-parallel rank ([stepquant/sglang/runtime.py, L24–L29](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/runtime.py#L24-L29), [stepquant/sglang/runtime.py, L47–L77](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/runtime.py#L47-L77)). It initializes the original pool with zero temporal dimensions, substitutes packed pages and rejects speculative decoding and ReplaySSM in this path ([stepquant/sglang/runtime.py, L100–L136](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/runtime.py#L100-L136)). The page data itself is a byte tensor with offset tables and separate groups of integer and pivot heads ([stepquant/kernels/pool.py, L80–L106](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L80-L106)).

[stepquant/sglang/runtime.py, L230–L234](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/runtime.py#L230-L234) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    active=ssm_states.decode(cache_indices).transpose(-1,-2).contiguous()
    indices=torch.arange(cache_indices.numel(),device=cache_indices.device,dtype=cache_indices.dtype)
    output=original(self,q,k,v,g,beta,ssm_states=active,cache_indices=indices,query_start_loc=query_start_loc,**kwargs)
    ssm_states.encode(active.transpose(-1,-2),cache_indices)
    return output
```

For prefill, `kernel_extend` unpacks the active slots into the native orientation, calls the original kernel on the chunk and encodes the resulting states. The 2,048-token prefill setting limits chunk size. The quantization boundary is the end of an extend call. Applying a round trip to every prompt token would give a different computation. This distinction agrees with Appendix F.1 ([p. 23](https://openreview.net/pdf?id=OoetS6pSkM#page=23)).

Decode instead calls `step` on the pool, including when the input arrives as packed QKV ([stepquant/sglang/runtime.py, L205–L222](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/runtime.py#L205-L222)). The pool waits on earlier writes. With packed asynchronous Qwen at batch size 64 or above and the paper's dimensions, the integer heads use a segmented reader. Smaller batches follow the ordinary reader shown next ([stepquant/kernels/pool.py, L203–L235](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L203-L235), [stepquant/kernels/pool.py, L255–L285](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L255-L285), [stepquant/kernels/segment_read.py, L56–L64](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/segment_read.py#L56-L64)). It extracts codes, removes their unsigned offset, loads FP16 scales, applies decay and handles pivot values directly ([stepquant/kernels/readout.py, L60–L104](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/readout.py#L60-L104)).

[stepquant/kernels/readout.py, L110–L115](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/readout.py#L110-L115) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    value=tl.load(Val+batch*VS+head*V+j).to(tl.float32)
    delta=beta*(value-tl.sum(k[:,None]*x,0))
    x+=k[:,None]*delta[None,:]
    output=tl.sum(q[:,None]*x,0)
    tl.store(Out+(batch*H+head)*V+j,tl.where(slot>0,output,0.))
    tl.store(Delta+(batch*H+head)*V+j,delta)
```

At the output store, `x` already includes the correction and has yet to undergo the new integer fit. This is Eq. (4) in kernel order. The reader also emits partial sums of absolute values for the integer rows and can store updated FP16 pivots directly ([stepquant/kernels/readout.py, L116–L121](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/readout.py#L116-L121)).

## 6. Refit the matrix without retaining a dense copy

The asynchronous branch sets `temporary=None` and keeps the update key, decay, delta, partial sums and stable slot identities. The synchronous alternative explicitly allocates a full floating-point temporary ([stepquant/kernels/pool.py, L230–L251](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L230-L251)). Outside graph capture the writer waits for the producing stream, runs the row and column kernels, and records completion for the next consumer ([stepquant/kernels/pool.py, L287–L319](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L287-L319), [stepquant/kernels/pool.py, L337–L358](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L337-L358)).

[stepquant/kernels/rows.py, L36–L42](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/rows.py#L36-L42) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    old=tl.load(base+roff[:,None]//2+rg,integer[:,None]&(slot>0),0).to(tl.float32)
    decay=tl.load(Decay+(batch*H+head)*K+i)
    norm=tl.full((K,),1.,tl.float32,tl.SliceLayout(1,L))
    if KDA:norm=(1<<(8-tl.minimum(b,8))).to(tl.float32)
    rn=r*norm[:,None]
    metric=tl.where(integer[:,None],w[:,None]*w[:,None]*rn*rn,0.)
    stride=H*K*(V//GROUP)
```

The row kernel reduces the partial sums, computes the new row factors and rounds them through FP16 ([stepquant/kernels/rows.py, L21–L32](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/rows.py#L21-L32)). Before replacing the row factors it saves the update key divided by the new effective factor, the decayed old factor divided by the new one, and the squared fitting weight in those normalized coordinates ([stepquant/kernels/rows.py, L43–L49](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/rows.py#L43-L49)).

[stepquant/kernels/fit.py, L68–L74](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/fit.py#L68-L74) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
            key=tl.load(Coefficients+idx)
            retained=tl.load(Coefficients+cs+idx)
            metric=tl.load(Coefficients+2*cs+idx)
            old=tl.load(half+column//2+j,slot>0,0).to(tl.float32)
            delta=tl.load(Delta+(batch*H+head)*V+j)
            x=(z*old[None,:])*retained+key*delta[None,:]
            x=tl.where(bits[:,None]!=16,x,0.)
```

Here `z` still describes the old codes and `old` reads the old column scale. The two terms reconstruct the updated tile already divided by the new effective row factor. That permits the column kernel to repeat the initial scale, weighted refit and final rounding directly in normalized coordinates ([stepquant/kernels/fit.py, L84–L110](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/fit.py#L84-L110)). The packed branch offsets the codes and groups four lanes into a word ([stepquant/kernels/fit.py, L117–L135](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/fit.py#L117-L135)).

[stepquant/kernels/fit.py, L147–L149](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/fit.py#L147-L149) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
                for byte in tl.static_range(3):
                    tl.store(base+rowoff+start*3+byte,(word>>(8*byte)).to(tl.uint8),(bits[:,None]==6)&(slot>0))
        tl.store(half+column//2+j,c,slot>0)
```

Four six-bit values occupy three bytes. The column scale is stored separately. During the captured forward pass the runtime selects a batch profile and requests joined writeback ([stepquant/sglang/runtime.py, L243–L271](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/sglang/runtime.py#L243-L271)). The scheduler splits requests into chunks, releases Qwen writes immediately when appended and joins the background stream before leaving the captured region ([stepquant/kernels/writeback.py, L39–L52](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/writeback.py#L39-L52), [stepquant/kernels/writeback.py, L55–L72](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/writeback.py#L55-L72), [stepquant/kernels/writeback.py, L85–L95](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/writeback.py#L85-L95)). This ordering allows later computations to overlap the fit while preserving the next step's dependency.

## 7. Reconcile the six-bit name with the packed bytes

Equation (22) ([p. 21](https://openreview.net/pdf?id=OoetS6pSkM#page=21)) counts two scale vectors for every head, giving 6.3611 bits per value. The packed layout skips row slots for FP16 rows and skips the column vector when an entire head is FP16 ([stepquant/kernels/pool.py, L44–L66](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L44-L66)).

[stepquant/kernels/pool.py, L61–L64](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/stepquant/kernels/pool.py#L61-L64) · commit `44a0f659d38143f3b7a4faf9aa0082a43f60bdc6`

```python
    for head in bits:
        columns.append(cursor if any(b!=16 for b in head) else -1)
        if any(b!=16 for b in head):
            cursor+=2*value_dim
```

For 2,304 Qwen heads of $128\times128$ elements and a fully used residual budget, the byte count across ranks follows directly.

| Component per request | Calculation | Bytes |
| --- | ---: | ---: |
| Integer codes | $(6\times2{,}304-8\times32)\times128^2/8$ | 27,787,264 |
| FP16 pivot heads | $32\times128^2\times2$ | 1,048,576 |
| FP16 scales | $(2{,}304-32)\times(128+128)\times2$ | 1,163,264 |
| **Packed recurrent matrices** | **Sum** | **29,999,104** |

This gives 6.3576 bits per value and $150{,}994{,}944/29{,}999{,}104\approx5.03$ times compression relative to FP32, matching Appendix F.1 ([p. 23](https://openreview.net/pdf?id=OoetS6pSkM#page=23)). Skipping the 32 pivot heads' scale vectors accounts for a 16,384-byte difference from the analytical convention. This payload excludes convolution state, attention KV caches, weights, workspaces and allocator overhead. Figure 3 ([p. 8](https://openreview.net/pdf?id=OoetS6pSkM#page=8)) and the serving discussion ([p. 9](https://openreview.net/pdf?id=OoetS6pSkM#page=9)) report a separate 68.7% total-memory reduction at batch 512. The README specifies W4/AWQ weights and five prefix-state slots for that accounting and BF16 weights for the decode throughput experiment ([README.md, L58–L60](https://github.com/Dreamer-Toby/STEPQuant/blob/44a0f659d38143f3b7a4faf9aa0082a43f60bdc6/README.md#L58-L60)).

**Verification limits.** The comparison checks the pinned source, control flow and storage arithmetic. It does not establish which heads a freshly calibrated checkpoint would select, numerical agreement of Triton and the reference fit, actual stream overlap or benchmark accuracy and latency. No downloaded code, model or GPU kernel was run.
