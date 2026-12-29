# GLVQ | What does each group learn and what is stored per vector?

**Xi Zhang, Xiaolin Wu, Jiamang Wang and Weisi Lin.** *Learning Grouped Lattice Vector Quantizers for Low-Bit LLM Compression*, NeurIPS 2025. [Conference manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=1) · [Local PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf) · [Pinned source tree](https://github.com/xzhang9308/GLVQ/tree/4814e8a4152bcc50c3ad421ac12757e8b45a62e3)

[§3, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=4) separates bit allocation from learning a lattice for each group of weights. Given a group, the compressor reshapes weights into short vectors, compresses their dynamic range, assigns discrete coordinates and learns a small matrix that maps those coordinates to useful reconstructions. The criterion is the effect of reconstruction on the layer outputs observed during calibration.

**Execution path.** [README.md, L31–L55](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/README.md#L31-L55) identifies this release as an official PyTorch reimplementation of an internal system. The trace follows the fresh Llama-2-7B configuration in [config.example.json, L1–L16](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/config.example.json#L1-L16) at `ptq/codebases/git-clones/xzhang9308/GLVQ/4814e8a4152bcc50c3ad421ac12757e8b45a62e3`. The launcher reads the configuration and constructs commands for PTQ followed by PV-Tuning ([README.md, L151–L169](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/README.md#L151-L169), [run.py, L350–L364](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L350-L364), [run.py, L124–L136](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L124-L136)). The latter is an additional training stage in this revision.

## 1. Resolve the budget and collect calibration statistics

**Main body.** [§3.1, Eq. 3, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=5) assigns widths $N-1,N,N+1$ at average $N$. Equal numbers of high and low groups keep the budget fixed. A salience ordering and double-pointer search target a KL discrepancy between layer outputs. [§4.4, p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=9) also defines a uniform variant that skips this step.

**Released code.** The configuration requires two bits per scalar, dimension eight and a full learned deformation of the E8P representation. No mixed allocation is performed.

[src/glvq.py, L58–L62](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L58-L62)

```python
    def __post_init__(self) -> None:
        if self.codebook != "e8p" or self.deformation != "full" or self.dimension != 8 or (self.bits != 2):
            raise ValueError("This release supports d8 E8P/full with 2-bit codes only")
        if self.hessian_encoder != "gptq":
            raise ValueError("This release supports the GPTQ encoder only")
```

This is closest in width and dimension to the paper's uniform 8D variant. The public algorithm differs further in how it finds the codes. The launcher overrides three settings in the base recipe for this path.

[run.py, L208–L212](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L208-L212)

```python
    recipe = json.loads((ROOT / "recipe.json").read_text())
    if direct:
        recipe["finetune_max_epochs"] = 8
        if config["profile"] == "llama2-7b":
            recipe.update(glvq_companding_mu=0.1, glvq_hessian_damp=0.03)
```

Consequently the initial curvature is 0.1, Hessian damping is 0.03 and block reconstruction may run eight epochs. Reading [recipe.json, L1–L11](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L1-L11) and [recipe.json, L21–L47](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L21-L47) in isolation would give 0.25, 0.01 and two epochs.

[§4, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=7) specifies approximately four million RedPajama tokens. The Llama profile uses length 4,096 and reserves 128 sequences for validation ([run.py, L24–L30](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L24-L30), [run.py, L213–L234](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L213-L234)). The preparation command freezes 1,024 nonoverlapping windows using seed zero ([run.py, L185–L205](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L185-L205), [scripts/prepare_data.py, L66–L89](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/scripts/prepare_data.py#L66-L89), [scripts/freeze_redpajama_calibration.py, L90–L124](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/scripts/freeze_redpajama_calibration.py#L90-L124)). The PTQ driver permutes and splits them, leaving 896 sequences for fitting and 128 for validation ([main.py, L29–L50](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L29-L50)). That is 4,194,304 total tokens and 3,670,016 training tokens by arithmetic.

The script forces sequential quantization ([main.py, L788–L811](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L788-L811)). Within each decoder layer its groups of **modules** run in the following order. These are separate from the 128-column groups **within** each matrix.

[src/modelutils.py, L135–L140](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/modelutils.py#L135-L140)

```python
        return [
            ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
            ["self_attn.o_proj"],
            ["mlp.up_proj", "mlp.gate_proj"],
            ["mlp.down_proj"],
        ]
```

Before fitting each set, wrappers stream its current inputs into per-linear accumulators ([main.py, L198–L201](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L198-L201), [main.py, L231–L261](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L231-L261), [main.py, L417–L450](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L417-L450)). With token columns $X$ and $n$ observed tokens, the result is $H=XX^\top/n$. The accumulator uses float64 by default and weights the device replicas by their token counts ([aq_engine.py, L17–L25](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/aq_engine.py#L17-L25), [main.py, L483–L493](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L483-L493)).

[aq_engine.py, L34–L39](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/aq_engine.py#L34-L39)

```python
        tmp = inp.shape[0]
        inp = inp.t()
        self.XTX *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(1 / self.nsamples) * inp.to(self.XTX.dtype)
        self.XTX += inp.matmul(inp.t())
```

The first set also captures the original block's outputs on the incoming activations. Later sets see the replacements installed so far ([main.py, L235–L271](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L235-L271)). These two facts determine the distinction between the target for whole-block reconstruction and the inputs used to fit each linear.

## 2. Set the basis, scales, curvature and offsets

**Main body.** [§3.2, Eqs. 4–6, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=5) forms vectors of dimension $d$ with a common $G_g$ per group. [Eqs. 7–8, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=6) initialize $G_g$ from a Cholesky decomposition of the group covariance. [§3.3, Eqs. 9–12, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=6) applies logarithmic $\mu$-law compression before assignment and its inverse afterward. The paper starts $\mu_g$ at $100\tanh(\kappa_g/10)$ using sample kurtosis and projects it to $[10,255]$.

**Released code.** The engine constructs a float32 `GLVQWeight` and passes the accumulated second moment to its fitter ([aq_engine.py, L42–L61](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/aq_engine.py#L42-L61), [aq_engine.py, L68–L106](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/aq_engine.py#L68-L106)). The recipe requests signed normalized Hadamards on both input and output axes, with preferred width 2,048 and seeds 0 and 1 ([recipe.json, L31–L42](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L31-L42), [src/glvq.py, L208–L237](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L208-L237), [src/glvq.py, L336–L371](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L336-L371), [src/glvq.py, L389–L429](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L389-L429)). If the transformed weight is $UWR$, the feature metric becomes $R^\top H R$. Orthogonality of $U$ preserves the sum over outputs.

[src/glvq.py, L431–L436](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L431-L436)

```python
    def rotate_xtx(self, xtx: torch.Tensor) -> torch.Tensor:
        """Return R^T XTX R without materializing the orthogonal matrix R."""
        if not self.hadamard_block_size:
            return xtx
        right_rotated = self.rotate_features(xtx)
        return self.rotate_features(right_rotated.T).T
```

The constructor initializes one log RMS per output row and 128-column group, but only one curvature parameter per group across rows ([src/glvq.py, L237–L267](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L237-L267)). It uses a constant initial curvature and represents the allowed interval by a sigmoid with endpoints 0 and 8 ([src/glvq.py, L441–L455](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L441-L455), [recipe.json, L36–L47](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L36-L47)). A 128-column group contains sixteen contiguous eight-vectors per row after reshaping ([src/glvq.py, L497–L515](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L497-L515)).

**Companding.** For an RMS-normalized value $x$, the implementation applies Eq. 9 to $|x|/3$ inside the central interval and continues linearly outside, using the tangent at one. The matching inverse uses the reciprocal slope ([src/glvq.py, L481–L492](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L481-L492), [src/glvq.py, L570–L584](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L570-L584)).

[src/glvq.py, L470–L476](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L470-L476)

```python
        if clip and self.config.companding_soft_tail:
            magnitude = values.abs() / clip
            core_input = magnitude.clamp_max(1)
            core = torch.log1p(mus * core_input) / torch.log1p(mus)
            slope = mus / ((1 + mus) * torch.log1p(mus))
            transformed = torch.where(magnitude <= 1, core, 1 + slope * (magnitude - 1))
            return values.sign() * transformed * clip
```

**Initialization.** The generator starts at identity. The initial offset solves for the mean vector in generator coordinates. Both become trainable, while byte codes are buffers ([src/glvq.py, L281–L287](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L281-L287), [src/glvq.py, L532–L538](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L532-L538)).

[src/glvq.py, L526–L529](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L526-L529)

```python
    def _initialize_generators(self, vectors: torch.Tensor) -> torch.Tensor:
        return (
            torch.eye(8, device=vectors.device, dtype=vectors.dtype).expand(self.num_groups, -1, -1).clone()
        )
```

Cholesky enters the public code later, on the activation metric used for error feedback. It does not initialize the learned weight basis.

## 3. Assign two-byte codes using a structured search

**Main body.** [Eq. 6, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=5), [Eq. 10, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=6) and [Algorithm 1, lines 3–5, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=7) describe componentwise rounding of $G_g^{-1}F_g(w)$ followed by inverse companding of the generated vector.

**Released code.** Construction initially calls the E8P encoder with an identity metric ([src/glvq.py, L544–L552](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L544-L552)). The source table combines 227 core representatives with padding to make 256. A code's first byte selects a source. Seven low bits of the second byte choose the first seven signs, parity determines the eighth, and its high bit selects the shift. The table and shifts share a normalization to unit coordinate RMS ([src/glvq.py, L159–L187](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L159-L187), [src/glvq.py, L267–L280](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L267-L280), [src/glvq.py, L602–L618](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L602-L618)). Two bytes per eight entries give the logical two-bit rate.

The encoder maps the target into generator coordinates and subtracts the learned offset.

[src/glvq.py, L625–L627](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L625-L627)

```python
        generator = self.generators.detach().float()[group_index]
        offset = self.offsets.detach().float()[group_index]
        latent = torch.linalg.solve(generator, vectors.detach().float().T).T - offset
```

For each of two shifts and 256 sources, it chooses signs, correcting mismatched parity by flipping the coordinate with minimum increase in squared error ([src/glvq.py, L641–L655](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L641-L655)). Euclidean distance in the latent space selects eight candidates out of 512, as set by [recipe.json, L14–L21](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L14-L21). The shortlist is decoded and reranked in the supplied metric ([src/glvq.py, L656–L669](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L656-L669)).

[src/glvq.py, L670–L674](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L670-L674)

```python
            points = self._decode_e8p_codes(shortlisted)
            reconstructed = torch.einsum("ij,nkj->nki", generator, points + offset)
            residual = vectors[chunk_start:chunk_end].float()[:, None, :] - reconstructed
            weighted = torch.einsum("nki,ij,nkj->nk", residual, metric, residual)
            best = weighted.argmin(dim=-1)
```

Thus the deployed coordinate is a finite E8P point plus an offset. The function named `_encode_block_babai` directly delegates to this search ([src/glvq.py, L555–L564](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L555-L564)). Its `apply_local_search` argument has no effect there. The recipe's two local-search sweeps allocate and report diagnostic arrays ([src/glvq.py, L700–L709](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L700-L709), [src/glvq.py, L748–L767](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L748-L767)) without performing two additional assignment sweeps.

## 4. Alternate continuous fitting with a full code proposal

**Main body.** [§3.3, Eq. 11, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=6) adds $0.1\|G_g-G_g^{(0)}\|_F^2$ to the group output error. [Algorithm 1, lines 6–10, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=7) updates the generator and curvature with codes fixed and stops when the relative loss change falls below a tolerance.

**Released code.** After rotating the reference and metric ([src/glvq.py, L968–L974](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L968-L974)), the fitter measures **relative output error for the entire matrix**. It normalizes by $\operatorname{tr}(WHW^\top)$ floored at machine epsilon ([src/glvq.py, L1016–L1022](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1016-L1022)).

[src/glvq.py, L1024–L1026](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1024-L1026)

```python
    def reconstruction_loss(codes: Optional[torch.Tensor] = None) -> torch.Tensor:
        delta = reconstruct(codes) - reference_weight
        return (delta @ xtx * delta).sum() / signal
```

The numerator equals the output error divided by the calibration token count, since reversing the sign of the residual leaves its quadratic form unchanged. Off-diagonal entries of $H$ couple the 128-column groups. The generator penalty is divided by the squared norm of the initial generators. The release adds mean squared deviations for offsets and log scales. All three coefficients default to 0.001 for this command. The separate curvature penalty has coefficient zero ([recipe.json, L22–L30](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L22-L30), [recipe.json, L40–L47](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L40-L47), [main.py, L584–L601](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L584-L601), [src/glvq.py, L981–L994](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L981-L994), [src/glvq.py, L1028–L1039](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1028-L1039)). These changes alter the relative strength of the penalty in Eq. 11.

**Continuous step.** Starting from the initial assignment, each of up to 20 outer iterations first takes ten Adam steps with fixed codes. The rates start at 0.001 for generators, offsets and log scales, and 0.01 for curvature logits ([src/glvq.py, L996–L1016](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L996-L1016)). The analytical scale update returns immediately when companding is enabled ([src/glvq.py, L799–L804](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L799-L804)).

[src/glvq.py, L1080–L1086](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1080-L1086)

```python
        for _ in range(generator_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = reconstruction_loss() + regularization_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(continuous_parameters, max_grad_norm)
            optimizer.step()
            module.project_parameters_()
```

Projection clips singular values to $[10^{-5},5]$, scales to between one quarter and four times their initial values, and offsets to within one of initialization ([main.py, L602–L609](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L602-L609), [src/glvq.py, L834–L855](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L834-L855)). The training gradient includes the regularizer, but the acceptance check uses reconstruction error alone. A nonfinite or worsening update restores the prior state and restarts Adam ([src/glvq.py, L1041–L1061](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1041-L1061), [src/glvq.py, L1087–L1099](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1087-L1099)).

**Discrete step.** For the next proposal the code symmetrizes $H$, adds damping proportional to its mean absolute diagonal and factors the inverse as $H_{\rm damp}^{-1}=R_H^\top R_H$ ([src/glvq.py, L593–L600](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L593-L600), [src/glvq.py, L1017–L1019](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1017-L1019), [src/glvq.py, L770–L780](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L770-L780)). The encoder visits eight columns at a time. For diagonal block $B$ of $R_H$, it uses $B^{-1}B^{-\top}$ to rank the shortlist against the normalized, companded target ([src/glvq.py, L723–L740](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L723-L740)). The feedback instead uses the decoded weight after inverse companding and rescaling.

[src/glvq.py, L741–L747](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L741-L747)

```python
            quantized_block = (
                self._transform_block(self._decode_block(block_codes, group_index), group_index, inverse=True)
                * scales[:, group_index]
            )
            block_error = working[:, start:end] - quantized_block
            normalized_error = torch.linalg.solve_triangular(upper_block.T, block_error.T, upper=False).T
            working[:, start:] -= normalized_error @ inverse_factor[start:end, start:]
```

The triangular solve yields the row error times $B^{-1}$. Subtracting its product with the remaining factor columns adjusts future targets, including later groups. This is additional GPTQ-style feedback beyond the assignment in Eq. 10.

[src/glvq.py, L1101–L1107](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1101-L1107)

```python
            proposed_codes = module.propose_codes(
                reference_weight, xtx=xtx, hessian_inverse_factor=hessian_inverse_factor
            )
            proposed_loss = reconstruction_loss(proposed_codes)
            code_accepted = bool(proposed_loss <= current_loss * (1 + code_update_tolerance))
            if code_accepted:
                module.codes.copy_(proposed_codes)
```

The default code tolerance is zero, so only a nonworsening whole-matrix proposal replaces the old codes. Improvement is measured against the best reconstruction so far. Three iterations without improvement exceeding $10^{-4}$ restore the best state, halve the learning rates and restart Adam. The early exit tests the generator and offset rates against $10^{-6}$, and the function always restores the best snapshot ([src/glvq.py, L1111–L1135](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L1111-L1135)). With 20 outer steps and patience three, at most six halvings fit in the configured run. Starting at 0.001 they cannot reach that floor. This schedule therefore differs from Algorithm 1's direct tolerance exit.

## 5. Distinguish block reconstruction and PV-Tuning from the paper's fit

**Release additions.** After the last module set, the driver reconstructs the whole decoder block against the saved targets ([main.py, L281–L301](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L281-L301)). Adam optimizes trainable continuous quantizer and other block parameters using output MSE. Codes remain fixed. One nonimproving validation epoch triggers early stopping and the best validation parameters are restored ([recipe.json, L4–L10](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/recipe.json#L4-L10), [src/finetune.py, L26–L63](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/finetune.py#L26-L63), [src/finetune.py, L115–L145](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/finetune.py#L115-L145), [src/finetune.py, L184–L213](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/finetune.py#L184-L213), [src/finetune.py, L242–L254](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/finetune.py#L242-L254), [src/finetune.py, L289–L313](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/finetune.py#L289-L313)). The driver saves the block and runs it again to feed the next one ([main.py, L302–L332](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/main.py#L302-L332)).

The default launcher then packs RedPajama data for a second phase, bypassing the two optional fixed-code end-to-end stages ([run.py, L275–L303](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L275-L303)). Its global batch is $2^{20}/4096=256$ sequences. It loads a teacher and a dense student backed by the PTQ quantizers and minimizes the token mean of $D_{\rm KL}(p_{\rm teacher}\|p_{\rm student})$ ([finetune.py, L298–L327](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/finetune.py#L298-L327), [finetune.py, L619–L633](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/finetune.py#L619-L633), [src/memory_efficient_loss.py, L68–L78](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/memory_efficient_loss.py#L68-L78)). This KL loss serves distillation after allocation. It does not implement the bit search in Eq. 3.

The optimizer uses LAMB for the direct pipeline, with learning rates $10^{-4}$ for continuous parameters and $10^{-2}$ for persistent dense weight targets ([run.py, L90–L96](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L90-L96), [run.py, L235–L265](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L235-L265), [finetune.py, L419–L436](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/finetune.py#L419-L436)). Student gradients feed both the targets and the differentiable decoder. After the optimizer step, discrete proposals update the codes and refresh the student's dense shards ([finetune.py, L843–L865](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/finetune.py#L843-L865), [src/pv_optimizer.py, L64–L76](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/pv_optimizer.py#L64-L76), [src/pv_optimizer.py, L96–L113](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/pv_optimizer.py#L96-L113), [src/pv_optimizer.py, L129–L158](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/pv_optimizer.py#L129-L158)).

The code step considers the one percent of vectors with largest squared disagreement between current reconstruction and dense target ([src/glvq_pv.py, L30–L45](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq_pv.py#L30-L45)). It augments the structured shortlist with the old code and all sixteen one-bit neighbors. Reranking now measures squared error **after** inverse companding and scale recovery.

[src/glvq_pv.py, L60–L67](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq_pv.py#L60-L67)

```python
            shortlist = module._encode_e8p_block(normalized, group, identity, return_candidates=True)
            neighbours = old_codes[:, None, :].bitwise_xor(bit_masks[None, :, :])
            candidates = torch.cat((old_codes[:, None, :], shortlist, neighbours), dim=1)
            lattice = module._decode_e8p_codes(candidates).float() + module.offsets[group].float()
            decoded = lattice @ module.generators[group].float().T
            decoded = module._transform_block(decoded, group, inverse=True) * scale[:, None, :]
            losses = (decoded - wanted[:, None, :]).square().sum(-1)
            best = losses.argmin(-1)
```

A cumulative bound limits the norm of accepted code-induced changes to one percent of the current decoded weight norm. Thus the selected fraction is an upper bound on changes.

[src/glvq_pv.py, L78–L81](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq_pv.py#L78-L81)

```python
    norm2 = current.square().sum()
    accepted = delta2.double().cumsum(0) <= float(trust_ratio) ** 2 * norm2.double()
    changed = (proposals != module.codes.flatten(0, 1)[selected]).any(-1) & accepted
    module.codes.flatten(0, 1)[selected[changed]] = proposals[changed]
```

## 6. Export, reload and identify the actual decoding unit

**Main body.** [§3.4, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=6) and [the runtime paragraph on p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=7) describe storing codes plus an FP16 generator and curvature scalar per group, then decoding a few subvectors at a time.

**Released code.** The final PV state includes updated codes. Export loads that state strictly over the PTQ model and writes each layer plus the remaining parameters ([finetune.py, L578–L581](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/finetune.py#L578-L581), [finetune.py, L912–L915](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/finetune.py#L912-L915), [export.py, L35–L59](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/export.py#L35-L59), [run.py, L166–L183](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/run.py#L166-L183), [export.py, L75–L88](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/export.py#L75-L88), [src/modelutils.py, L158–L175](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/modelutils.py#L158-L175)). Reloading begins with the base model, then replaces its blocks and restores the remaining weights ([src/modelutils.py, L63–L82](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/modelutils.py#L63-L82), [src/modelutils.py, L145–L155](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/modelutils.py#L145-L155)).

The logical storage estimate includes offsets, row-group log scales and sign bits along with codes, generators and curvature logits ([src/glvq.py, L309–L333](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L309-L333)). For a $4096\times4096$ projection with groups of 128 and float32 scales, the log scales alone add $32/128=0.25$ bits per weight. The estimate excludes training-only initialization buffers. It does not measure serialized file size.

The decoder expands the E8P points, adds offsets, multiplies by the learned generators, undoes companding, restores scales and reverses the two rotations ([src/glvq.py, L786–L797](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L786-L797), [src/glvq.py, L517–L523](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L517-L523)). Even the reference linear reconstructs its whole matrix for a call.

[src/glvq.py, L873–L876](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/src/glvq.py#L873-L876)

```python
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.quantized_weight().to(inputs.dtype)
        bias = self.bias.to(inputs.dtype) if self.bias is not None else None
        return F.linear(inputs, weight, bias)
```

The default evaluator goes further. It constructs dense replacements, stores decoded weights in bfloat16, replaces the quantized modules and moves the model to the GPU ([scripts/evaluate.py, L64–L78](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/scripts/evaluate.py#L64-L78), [scripts/evaluate.py, L127–L135](https://github.com/xzhang9308/GLVQ/blob/4814e8a4152bcc50c3ad421ac12757e8b45a62e3/scripts/evaluate.py#L127-L135)). This path does not demonstrate streaming sub-block inference.

**Verification boundary.** The comparison covers the public reimplementation and its selected recipe by source inspection. The internal implementation, mixed allocation and the streaming kernel described by the paper remain unverified. The token, storage and schedule calculations are derived from source settings. No checkpoint was loaded or training run executed.
