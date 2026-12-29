# 292 · Disaggregated Quantization: Specializing LLM Prefill and Decode

[ICLR 2027 manuscript](https://openreview.net/pdf?id=pBIUl16cPA) · [Local manuscript text](https://openreview.net/pdf?id=pBIUl16cPA) · [IST-DASLab/disaggregated-quantization at `4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba`](https://github.com/IST-DASLab/disaggregated-quantization/tree/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba)

## Resolve the shared-weight recipe

[Sections 2.1–2.4, pp. 3–5](https://openreview.net/pdf?id=pBIUl16cPA#page=3) distinguish two choices. A model can change the arithmetic at the boundary between prompt processing and generation, and it can additionally change the weights. The release includes both, plus a path for specializing a new prefiller around an existing decoder. These settings have different storage costs and trainable parameters.

The training example at [README.md L119–138](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/README.md#L119-L138) selects Qwen3-4B and `nvfp4pdshared`. The shell forwards the quantizer argument ([qad/bin/run_qad.sh L75–76](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/bin/run_qad.sh#L75-L76), [qad/bin/run_qad.sh L114–114](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/bin/run_qad.sh#L114-L114)) to the distributed training program with a global batch size of 64 ([qad/bin/run_qad.sh L216–228](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/bin/run_qad.sh#L216-L228)). The registry maps this name to the shared variant, with a separate entry for split weights ([qad/quantizers/__init__.py L103–119](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/__init__.py#L103-L119)). The defaults specify a 100-million-token budget and Tülu data ([qad/training/qad.py L267–275](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L267-L275)), consistent with [§3.1, p. 6](https://openreview.net/pdf?id=pBIUl16cPA#page=6).

[qad/quantizers/dual.py L187–195](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L187-L195)

```python
def apply_nvfp4pdshared(model: nn.Module, block_size: int = BLOCK) -> None:
    replace_linears(model, lambda lin: DualSharedNVFP4Linear.from_linear(
        lin, block_size=block_size))


def apply_nvfp4pdsplit(model: nn.Module, block_size: int = BLOCK) -> None:
    replace_linears(model, lambda lin: DualSplitNVFP4Linear.from_linear(
        lin, block_size=block_size))

```

## Decide the phase at every position

The supervised data already identify prompt positions with ignored labels. The implementation reuses that fact to choose arithmetic. The mask is built before the label shift used for next-token prediction.

[qad/quantizers/dual.py L37–51](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L37-L51)

```python
def prefill_mask_from_labels(labels: Tensor) -> Tensor:
    """[B, T] -> True on prefill (prompt/system) positions."""
    return labels == -100


def _phase_for(x: Tensor):
    """True (all prefill), False (all decode), or a [B, T, 1] bool mask."""
    m = _PHASE_MASK
    if m is None:
        return x.shape[-2] > 1
    if x.dim() != 3:
        raise RuntimeError(
            f"dual-format layer got a {x.dim()}D input under an explicit phase mask; "
            "the mask is per (batch, position) and cannot be aligned")
    return m.unsqueeze(-1)
```

With a mask, the expected hidden tensor has shape $[B,T,D]$ and the final singleton mask dimension broadcasts over features. A flattened token batch cannot recover the mapping automatically. Without the mask, sequence length supplies a heuristic. A single-token prompt would follow the decode branch and a multi-token verification call would follow prefill unless the caller supplies more information.

The training loop enters a phase context around the student computation and backward pass ([qad/training/qad.py L763–778](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L763-L778), [qad/training/qad.py L833–843](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L833-L843)). Keeping the mask live matters for activation checkpointing. A recomputed projection should see the same route as the original forward.

## Quantize only the prompt activations in the shared model

[Section 2.3, p. 4](https://openreview.net/pdf?id=pBIUl16cPA#page=4) specializes NVFP4 arithmetic without adding a second master weight. The activation observer zeros out masked-off contributions before computing its running maximum.

[qad/quantizers/dual.py L57–66](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L57-L66)

```python
    def _quant_act(self, x: Tensor, mask=None) -> Tensor:
        if self.training or self.calibrating:
            with torch.no_grad():
                a = x.detach().float().abs()
                if mask is not None:
                    a = torch.where(mask, a, torch.zeros((), device=a.device, dtype=a.dtype))
                self.act_amax = torch.maximum(self.act_amax, a.amax())
            self._observed = True
        gscale = (self.act_amax / GLOBAL_DEN) if self._observed else None
        return fake_quant_ste(x, self.block_size, gscale)
```

For example, if the largest absolute prompt entry is 3 and a response entry is 90, the mixed-batch observation contributes 3. A previous larger prompt observation persists through the maximum. The observer supplies the global factor to the quantizer.

[qad/quantizers/dual.py L75–87](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L75-L87)

```python
    def forward(self, x: Tensor) -> Tensor:
        w = self.wq if not self.training else self._differentiable_weight()
        phase = _phase_for(x)
        if not torch.is_tensor(phase):
            return qlinear(self._quant_act(x) if phase else x, w, self.bias)
        return qlinear(torch.where(phase, self._quant_act(x, phase), x), w, self.bias)

    @classmethod
    def export_variants(cls) -> list:
        return ["prefill", "decode"]

    def _variant_quantize_act(self, variant) -> bool:
        return variant != "decode"
```

A homogeneous decode call can bypass activation quantization entirely. With the explicit mixed mask, the code constructs a quantized tensor and selects the original activation for decode positions. Both streams share the same projected weight. The projection therefore occurs once after selection. An explicit pair of export variants here denotes different activation policies.

The NVFP4 helper uses blocks of sixteen, with global denominator $6\cdot448=2688$ ([qad/quantizers/blocked.py L42–51](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/blocked.py#L42-L51)). The block step uses an E4M3 round trip. Dividing by the product of block and global scales puts the data in the units of the four-bit grid.

[qad/quantizers/blocked.py L139–146](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/blocked.py#L139-L146)

```python
        block_amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

    block_scale = to_e4m3((block_amax / SCALE_REF) / global_scale)
    eff = block_scale * global_scale
    eff = torch.where(eff.abs() < 1e-12, torch.ones_like(eff), eff)

    q = rounder(xf / eff)
    deq = (q * eff).reshape(*orig_shape[:-1], n_blocks * block)[..., :K].to(x.dtype)
```

The NVFP4 call supplies the E2M1 rounder and a detached forward approximation for the straight-through path ([qad/quantizers/nvfp4.py L82–93](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/nvfp4.py#L82-L93), [qad/quantizers/nvfp4.py L109–116](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/nvfp4.py#L109-L116)). The real weight packer turns the sign and magnitude indices into nibbles ([qad/quantizers/nvfp4.py L73–79](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/nvfp4.py#L73-L79)). Even columns occupy the low nibble.

[qad/quantizers/nvfp4.py L136–143](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/nvfp4.py#L136-L143)

```python
    eff = block_scale.unsqueeze(-1).float() * global_scale                   # [O, nB, 1]
    eff = torch.where(eff.abs() < 1e-8, torch.ones_like(eff), eff)
    wb = w.float().reshape(O, K // block, block)
    codes = e2m1_codes(wb / eff).reshape(O, K)                    # [O, K] uint8 0..15
    packed = (codes[:, 1::2] << 4) | codes[:, 0::2]               # low=even, high=odd
    return (packed.to(torch.uint8).contiguous(),
            block_scale.to(torch.float8_e4m3fn).contiguous(),
            global_scale.reshape(1).float())
```

The separate lookup-table variant implements the paper's prefill conversion by sourcing the prefill quantizer from the rounded decode cache when present ([qad/quantizers/dual.py L401–418](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L401-L418)). It performs another rounding of an already approximated weight. That step is absent from the selected shared NVFP4 recipe.

## Separate weights and observe what changes

[Section 2.4, p. 5](https://openreview.net/pdf?id=pBIUl16cPA#page=5) allows the prompt projection to adapt independently. The split module clones a second master and reserves space for its own rounded state ([qad/quantizers/dual.py L90–100](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L90-L100)). On a homogeneous call it selects just one projection ([qad/quantizers/dual.py L138–147](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L138-L147)). Mixed training computes both outputs.

[qad/quantizers/dual.py L148–153](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L148-L153)

```python
        w_p = ste(self.weight, self.wq) if train else self.wq
        _d = self.wq_dec
        w_d = ste(self.decode_weight, _d) if train else _d
        y_p = qlinear(self._quant_act(x, phase), w_p, self.bias)
        y_d = qlinear(x, w_d, self.bias)
        return torch.where(phase, y_p, y_d)
```

This is a substantive difference from selecting between two activation tensors before one shared matrix product. Separate export hooks choose the corresponding master and scale ([qad/quantizers/dual.py L155–167](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/dual.py#L155-L167)). Splitting linear weights is also distinct from the training program's optional `--full-disag` switch, which duplicates additional modules and has explicit model restrictions ([qad/training/qad.py L312–321](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L312-L321), [qad/training/qad.py L479–496](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L479-L496)).

[Section 2.6, p. 6](https://openreview.net/pdf?id=pBIUl16cPA#page=6) instead keeps a pre-existing decoder fixed. The loader checks the shape, detaches the provided reconstruction and stores it in bfloat16.

[qad/quantizers/frozen_decode.py L103–108](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/frozen_decode.py#L103-L108)

```python
    def set_decode_frozen(self, w: Tensor) -> None:
        if tuple(w.shape) != tuple(self.weight.shape):
            raise ValueError(f"frozen decode weight {tuple(w.shape)} does not match "
                             f"this layer's {tuple(self.weight.shape)}")
        self.decode_frozen = w.detach().to(device=self.weight.device,
                                           dtype=torch.bfloat16)
```

[qad/quantizers/frozen_decode.py L114–119](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/frozen_decode.py#L114-L119)

```python
    def _decode_out(self, x: Tensor) -> Tensor:
        if not self.has_decode:
            raise RuntimeError(
                "decode half ran before load_frozen_decode() filled decode_frozen; "
                "the external checkpoint must be loaded before the first forward")
        return F.linear(x, self.decode_frozen.to(x.dtype), self.bias)
```

This linear operation exposes gradients through its inputs while keeping the decoder tensor fixed. The checkpoint-specific loader and freezing rules are separate ([qad/quantizers/frozen_decode.py L246–273](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/frozen_decode.py#L246-L273), [qad/quantizers/frozen_decode.py L304–325](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/quantizers/frozen_decode.py#L304-L325)). A bfloat16 reconstruction in training need not exercise the original serving kernel.

## Align the distillation target with the phase boundary

The main body specifies teacher-to-student KL divergence and response targets. The training module's opening comments name both directions ([qad/training/qad.py L1–8](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L1-L8)). The live configuration sets beta to zero, which the call site identifies as teacher-to-student, with no hard-loss contribution.

[qad/training/qad.py L658–671](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L658-L671)

```python
    # beta=0 → JSD degenerates to KL(teacher‖student) = Σ p_teacher·log(p_teacher/p_student),
    # matching the paper's objective. beta=1 was KL(student‖teacher) — the wrong direction.
    # return_soft_hard_loss=True: also return the raw CE (NTP) loss for logging without
    # affecting gradients (weight_hard_loss=0 keeps it out of the backward).
    # compiled=False: the NeMo container's Triton is incompatible with inductor (cluster_dims).
    kl_loss_fn = LigerFusedLinearJSDLoss(
        weight_hard_loss=0.0,
        weight_soft_loss=1.0,
        beta=0.0,
        ignore_index=-100,
        compiled=False,
        chunk_size=256,
        return_soft_hard_loss=True,
    )
```

The shift is consequential. Hidden states lose their final position while target labels lose their first position.

[qad/training/qad.py L817–824](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L817-L824)

```python
                s_hidden_q = s_hidden[:, :-1].reshape(N, H).contiguous()
                t_hidden_f = t_hidden[:, :-1].reshape(N, H).contiguous()
                # With --include-prefill-loss: KL on all positions (paper behaviour).
                # Default: assistant reply tokens only (labels_data has -100 elsewhere).
                if args.include_prefill_loss:
                    labels = input_ids[:, 1:].reshape(N)
                else:
                    labels = labels_data[:, 1:].reshape(N)
```

The default labels ignore prompt targets. The optional flag replaces them with all subsequent input IDs. The inline remark describing the alternative as paper behavior conflicts with the response-only explanation on [p. 3](https://openreview.net/pdf?id=pBIUl16cPA#page=3). The default agrees with that explanation.

[qad/training/qad.py L828–841](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/training/qad.py#L828-L841)

```python
                if head_pair is None:
                    loss, kl_soft, ntp_hard = kl_loss_fn(
                        s_hidden_q, student_text.head.weight, t_hidden_f, t_lm_w,
                        true_labels=labels
                    )
                else:
                    # --full-disag: the head is dual, so the loss splits by which head
                    # each scored position uses. See _split_head_loss.
                    head_prefill = prefill_mask[:, :-1].reshape(N)
                    loss, kl_soft, ntp_hard = _split_head_loss(
                        kl_loss_fn, s_hidden_q, head_pair, t_hidden_f, t_lm_w,
                        labels, head_prefill
                    )
                (loss / grad_accum).backward()
```

The shared recipe uses the first branch. When separate heads exist, the head selector keeps the **current** position's phase. If positions 0–2 form a prompt and position 3 begins the response, hidden state 2 predicts label 3 through the prefill head. Hidden state 3 uses decode to predict label 4. Later response gradients can also reach the prompt projections through the keys and values consumed in attention.

## Transfer the cache or stream a prefiller

The serving proxy caps the prefill leg at one token and requests remote decode ([qad/serving/nixl_proxy.py L143–161](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/serving/nixl_proxy.py#L143-L161)). It reads transfer information from the reply ([qad/serving/nixl_proxy.py L193–202](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/serving/nixl_proxy.py#L193-L202)), handles missing metadata explicitly ([qad/serving/nixl_proxy.py L217–227](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/serving/nixl_proxy.py#L217-L227)) and supplies the transfer descriptor on the decode leg ([qad/serving/nixl_proxy.py L230–243](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/serving/nixl_proxy.py#L230-L243)). The connector, engine builds and remote devices are runtime dependencies.

[Section 2.5, p. 5](https://openreview.net/pdf?id=pBIUl16cPA#page=5) proposes reusing memory for streaming prompt weights. The SSD runner waits for the previous computation before copying into a slot ([qad/kernels/prefill/offload_forward.py L413–429](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/kernels/prefill/offload_forward.py#L413-L429)). The consumer waits for the new weights, binds the template and records completion before recycling the slot.

[qad/kernels/prefill/offload_forward.py L490–502](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/kernels/prefill/offload_forward.py#L490-L502)

```python
        try:
            for i in range(self.n):
                k, v = self.kind_of[i], variant_of[i]
                s = filled[k].get()
                cur.wait_event(self.ready[k][s])
                if graphs is not None:
                    # The graph already points at gpu[k][s]; the DMA just refilled it.
                    hidden = graphs.replay(k, s, v, hidden)
                else:
                    bind(self.templates[k], self.plans[k][0], self.gpu[k][s])
                    hidden = layer_fns[k](hidden, **variants[v])
                self.compute_done[k][s].record(cur)   # slot reusable after this compute
                free[k].put(s)
```

The separate `ZeroSSDRunner` models the additional obligation to restore displaced decoder storage. It prepares a seeded byte payload and an initial restoration ([qad/kernels/prefill/offload_forward.py L555–584](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/kernels/prefill/offload_forward.py#L555-L584)), then schedules the copies back into the same slots.

[qad/kernels/prefill/offload_forward.py L657–664](https://github.com/IST-DASLab/disaggregated-quantization/blob/4a99d6e02817a796bfe3f3d7a5edbf75aeb9f4ba/qad/kernels/prefill/offload_forward.py#L657-L664)

```python
            self.h2d_done[k][sl].synchronize()          # staging buffer free to overwrite
            self._read_span(off, n, self.views[k][sl])  # drive -> host, overlaps compute
            self.copy_stream.wait_event(self.compute_done[k][sl])   # arena free, on-stream
            with torch.cuda.stream(self.copy_stream):
                self.gpu[k][sl].copy_(self.host[k][sl], non_blocking=True)
            self.h2d_done[k][sl].record(self.copy_stream)
            off += n
        self.copy_stream.synchronize()   # the timer stops only after restoration lands
```

This establishes the buffer protocol in the benchmark. The synthetic restoration payload does not verify a production decoder reload, actual SSD overlap or end-to-end generation. Those remain outside the source comparison.
