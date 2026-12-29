# ProjQ | Which errors will the adapter have to correct?

**Wenya Yu, Chao Zhang, Li Wang, Samson Lasaulce and Merouane Debbah.** *ProjQ: Project-and-Quantize for Adapter-Aware LLM Compression*, ICML 2026, PMLR 306. [Proceedings](https://proceedings.mlr.press/v306/yu26bs.html) · [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf) · [Pinned source tree](https://github.com/yy9301/ProjQ/tree/ddbdbaf1121d69129d2a0078079283fe60d4b6ac)

ProjQ chooses low-bit weights for a layer that will later receive a low-rank correction. Its inputs are the original weights, calibration activations, a quantization scheme and two ranks. In the first phase, the quantizer can leave a large error in a few directions if that reduces error elsewhere. In the second phase, a separate fit estimates how much of the final error a particular adapter can cancel.

**Execution path.** The two commands in the README specify equal ranks and leave the model path open. This reading follows a Llama 2 decoder with those arguments through the bundled GPTQModel implementation. The checkout is `ptq/codebases/git-clones/yy9301/ProjQ/ddbdbaf1121d69129d2a0078079283fe60d4b6ac` at commit `ddbdbaf1121d69129d2a0078079283fe60d4b6ac`. Each source link identifies that commit.

**Two barriers to running the recipe.** On a fresh output path, `main.py` requests a calibration argument its parser never defines. Given a compatible base checkpoint, the adapter processor passes a keyword absent from both factorization signatures. The sections below distinguish the reachable branches from the mathematics inside those routines. No checkpoint, model execution or task outcome is inferred from reading the source.

**Notation.** $W_0\in\mathbb R^{m\times n}$ is the pretrained matrix, $Q$ the decoded quantized matrix and $X\in\mathbb R^{n\times N}$ a matrix of token columns. The code stores the tokens in rows until it transposes them. $r_d$ is the designed rank for quantization and $r_a$ is the adapter rank. $W_{\rm work}$ denotes the mutable matrix called `W` in the solver.

## 1. Define which residual the quantizer pays for

**Main body.** [§3, Eq. (1), Fig. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=3) and [§§4.1–4.2, Eqs. (2)–(5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=4) define $R=(W_0-Q)X$. For fixed $Q$, the leading $r_d$ right singular vectors of $R$ span the token-space directions that can capture the most residual energy. If $V$ collects these vectors, $P=VV^\top$ has shape $N\times N$. The score is

$$
J(Q,P)=\|R(I-P)\|_F^2=\|(W_0-Q)X_\perp\|_F^2,\qquad X_\perp=X(I-P).
$$

The projector operates across token positions. A column of $V$ has one entry per token. A new token at inference has no corresponding coordinate in that calibration matrix.

**Released code.** The solver multiplies the weight residual by `X_t` and takes the right singular vectors. The adapter processor later forms `wq_device + (B @ A)`. [gptqmodel/quantization/projq_gptq.py, L666–L675](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L666-L675) · [gptqmodel/looper/eora_processor.py, L264–L283](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/eora_processor.py#L264-L283)

**Comparison.** [Lemma 4.2, Eqs. (6)–(7), and Eq. (8), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) use the adapted weight $Q+BA$, so the remaining error is $(W_0-Q-BA)X$. Eqs. (1) and (2) print a plus sign in the residual. Negating one free factor preserves the minimum over all factors. Once a pair is fitted to the positive residual, the sign is fixed. Adding that pair to the decoded base agrees with the lemma.

## 2. Resolve the two ranks and the checkpoint branch

**Main body.** [§4, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=4) allows the ranks to differ. [§6.1 and the Table 1 caption, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=7) specify two bits, groups of 128, GPTQ, at most five iterations and $r_d=r_a=64$ for the indicated setting.

**Released code.**

[README.md, L29–L36](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/README.md#L29-L36)

```bash
python main.py \
    --model_id /path/to/model \
    --bits 2 \
    --group_size 128 \
    --quant_method PROJQ \
    --rank 64 \
    --iteration 5 \
    --save_dir /path/to/quantized_model
```

[README.md, L41–L45](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/README.md#L41-L45)

```bash
python comp_train.py \
    --model_id /path/to/model \
    --quantized_model_dir /path/to/quantized_model \
    --comp_rank 64 \
    --comp_method lordq  
```

**Comparison.** The README selects 64 for both ranks. The shell script sets `--rank 16` and `--comp_rank 64`. That changes the dimension ignored by the first phase while leaving the number of columns in the correction unchanged. A pre-existing `model.safetensors` skips the solver and goes directly to reload without checking the requested ranks against the file. A directory containing only shards and an index does not satisfy that single-file test. [run.sh, L14–L30](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/run.sh#L14-L30) · [main.py, L281–L298](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L281-L298) · [gptqmodel/models/writer.py, L334–L369](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/writer.py#L334-L369)

## 3. Specify the calibration rows before constructing a model

**Main body.** [§6.1, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=7) specifies 128 random C4 sequences of length 2,048. [Algorithm 1, line 1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) treats the resulting activations as the input $X$.

**Released code.**

[main.py, L304–L309](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L304-L309)

```python
        calibration_dataset = prepare_calibration_data(
            tokenizer,
            rows=args.calib_rows,
            input_max_length=args.input_max_length,
            calib_dataset=args.calib_dataset
        )
```

The parser defines `--nsamples` for evaluation and `--input_max_length` for calibration. It has neither `--calib_rows` nor a default for that attribute. On the fresh path, after the tokenizer loads, evaluating the keyword above would raise `AttributeError` before the function body starts. Passing `--calib_rows` on the command line would also fail parser validation. The dependency list references a local GPTQModel installation. [main.py, L239–L279](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L239-L279) · [main.py, L300–L309](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L300-L309) · [requirements.txt, L27–L29](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/requirements.txt#L27-L29)

**Conditional reconstruction.** With a row count of 128 supplied to the function, the C4 branch streams one hard-coded shard, truncates each text, retains only full-length tokenizations, assigns all-one masks and stops after at most 1,280 candidates. It shuffles these prefixes with Python seed 42 and takes up to 128. The entry point separately seeds NumPy and PyTorch. The choice of that shard and the truncation to document prefixes narrow the sampling distribution. The number 128 here comes from the paper and the separate compensation command. [main.py, L25–L62](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L25-L62) · [main.py, L142–L146](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L142-L146) · [main.py, L364–L368](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L364-L368) · [datautils.py, L7–L9](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/datautils.py#L7-L9) · [comp_train.py, L296–L303](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/comp_train.py#L296-L303)

## 4. Choose the projections and build the first Hessian

**Main body.** [Algorithm 1, lines 1–2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) starts each matrix from an ordinary activation-aware solve on the calibration samples. The paper leaves module scheduling and the solver's intermediate precision open.

**Released code.**

[main.py, L311–L322](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L311-L322)

```python
        quantize_config = QuantizeConfig(
            fail_safe=True,
            quant_method=getattr(METHOD, args.quant_method),
            bits=args.bits,                   
            group_size=args.group_size,       
            desc_act=False,
            sym=False,
            projq_rank=args.rank,
            projq_max_iterations=args.iteration,
            damp_percent=0.1,
            #dynamic={"-:fc1": {}}  # Skip fc1 layer
        )
```

The launcher requests FP16 weights and a calibration batch size of 16. The loader can resolve its own dtype, so the arithmetic below follows the captured activation dtype. The Llama tree groups Q/K/V, then O, then gate/up, then down. With `true_sequential=True` these subsets remain separate. The layer is replayed with fitted weights before the next layer receives inputs. The language-model head is excluded. [main.py, L324–L334](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/main.py#L324-L334) · [gptqmodel/models/loader.py, L177–L191](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/loader.py#L177-L191) · [gptqmodel/models/definitions/llama.py, L17–L27](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/definitions/llama.py#L17-L27) · [gptqmodel/quantization/config.py, L188–L200](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L188-L200) · [gptqmodel/looper/module_looper.py, L1034–L1043](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/module_looper.py#L1034-L1043) · [gptqmodel/looper/stage_layer.py, L191–L219](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/stage_layer.py#L191-L219) · [gptqmodel/looper/stage_layer.py, L366–L370](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/stage_layer.py#L366-L370)

The ProjQ branch creates a processor for tensor-parallel weight handling followed by `ProjQProcessor`. The latter resolves its `ProjQ` alias to `ProjQ_GPTQ`, configures per-row weight grids and hooks each projection's input. [gptqmodel/models/base.py, L985–L990](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/base.py#L985-L990) · [gptqmodel/looper/projq_processor.py, L75–L102](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/projq_processor.py#L75-L102) · [gptqmodel/quantization/projq.py, L1–L3](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq.py#L1-L3)

[gptqmodel/quantization/projq_gptq.py, L371–L372](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L371-L372)

```python
        self.calibration_X = reshaped_inp.detach().to(device=self.module.target_device)
        self.calibration_dtype = self.calibration_X.dtype  # Record activation dtype (e.g., FP16)
```

[gptqmodel/quantization/projq_gptq.py, L456–L465](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L456-L465)

```python
            for partial_device, partial in self._device_hessian_partials.items():
                if partial.device != result_accum.device or partial.dtype != torch.float32:
                    tmp = partial.to(device=result_accum.device, dtype=torch.float32)
                    result_accum.add_(tmp)
                    del tmp
                else:
                    result_accum.add_(partial)
            result_accum.mul_(2.0 / float(total_samples))
            self.H = result_accum
            self.nsamples = total_samples
```

**Comparison.** The two sufficient inputs for this implementation have different lifetimes. The initial Gram matrix accumulates every batch as FP32 products and becomes $H_0=2\sum_j X_jX_j^\top/\sum_j N_j$. In contrast, each hook replaces `calibration_X` with one flattened tensor. The later projection reads only the tensor held at the end, ordinarily the last batch in serial execution. With 128 full sequences, 16 per batch and no splitting, $H_0$ uses 262,144 tokens and the projector uses 32,768. The code does not concatenate the eight activation batches for that projector. [gptqmodel/models/base.py, L754–L773](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/base.py#L754-L773) · [gptqmodel/quantization/projq_gptq.py, L241–L256](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L241-L256) · [gptqmodel/quantization/projq_gptq.py, L314–L335](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L314-L335) · [gptqmodel/quantization/projq_gptq.py, L653–L659](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L653-L659)

## 5. Dampen the curvature and fit the two-bit grids

**Main body.** [§4.2, Eq. (5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=4) reuses the same PTQ solver on a different activation matrix. The details of the grid, the Hessian regularizer and rounding order determine which discrete solution the solver returns.

**Released code.** For either Hessian, `finalize_hessian` adds 10% of the mean diagonal. The initial zero-diagonal test runs after that operation. When the mean is positive, an otherwise unused column therefore has a positive diagonal. The inverse routine then adds another 10% of the new mean on its first attempt. [gptqmodel/quantization/projq_gptq.py, L472–L486](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L472-L486) · [gptqmodel/quantization/projq_gptq.py, L621–L651](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L621-L651)

[gptqmodel/quantization/projq_gptq.py, L524–L535](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L524-L535)

```python
    def hessian_inverse(self, H: torch.Tensor):
        damp = self.qcfg.damp_percent
        mean = torch.mean(torch.diag(H))
        orig_diag = H.diag().clone()
        while 0 < damp < 1:
            try:
                H.diagonal().add_(damp * mean)
                H2 = torch.linalg.cholesky(H)
                Hinv = torch.linalg.cholesky(torch.cholesky_inverse(H2), upper=True)
                H.diagonal().copy_(orig_diag)
                del H2
                break
```

**Comparison.** For finite, nonzero data with no retry or dead-column replacement, let $\mu=\operatorname{mean}(\operatorname{diag} H_0)$. The matrix factored is $H_0+(0.1+0.1\times1.1)\mu I=H_0+0.21\mu I$. Restoring the diagonal afterward leaves the computed upper factor $U$ unchanged. It satisfies $U^\top U=(H_0+0.21\mu I)^{-1}$. Failed Cholesky attempts increase the second fraction by 0.01. The single configuration value of 0.1 describes each addition separately. [gptqmodel/quantization/projq_gptq.py, L536–L550](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L536-L550) · [gptqmodel/quantization/config.py, L303–L307](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L303-L307)

The explicit `desc_act=False` is retained. Automatic group-aware reordering is limited to `METHOD.GPTQ`. The static-group and MSE-search defaults are off. The normal branch visits input columns in their original order, refitting each output row's range when it reaches a 128-column boundary. [gptqmodel/quantization/config.py, L356–L376](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L356-L376) · [gptqmodel/quantization/config.py, L188–L208](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L188-L208) · [gptqmodel/quantization/projq_gptq.py, L757–L780](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L757-L780) · [gptqmodel/quantization/projq_gptq.py, L840–L863](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L840-L863)

[gptqmodel/quantization/quantizer.py, L25–L27](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/quantizer.py#L25-L27)

```python
    else:
        q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
        return scale * (q - zero)
```

The extrema include zero. An all-zero row segment receives endpoints $-1$ and $1$. Otherwise, for $l=\min(0,\min w)$ and $h=\max(0,\max w)$, the grid uses $s=(h-l)/3$ and $z=\operatorname{round}(-l/s)$. Each column is decoded to $s(\operatorname{clip}(\operatorname{round}(w/s)+z,0,3)-z)$ and cast to the activation dtype. The earlier full-row fit is superseded at column zero by the first group fit. [gptqmodel/quantization/quantizer.py, L41–L63](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/quantizer.py#L41-L63) · [gptqmodel/quantization/quantizer.py, L88–L115](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/quantizer.py#L88-L115) · [gptqmodel/quantization/projq_gptq.py, L856–L872](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L856-L872)

## 6. Trace the matrix that survives each GPTQ call

**Main body.** [Algorithm 1, lines 2, 6 and 11, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) keeps the original $W_0$ fixed. Both $R^{(t)}=(W_0-Q^{(t)})X$ and the next call to the PTQ solver use it.

**Released code.** The outer call first clones the module weight. It passes the same `W` object by keyword to the initial solve and each subsequent solve. The inner loop clones a block as `W1`. Each column's normalized error updates that private block. At the boundary the solver also writes into the remaining columns of the caller's matrix. [gptqmodel/quantization/projq_gptq.py, L629–L651](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L629-L651) · [gptqmodel/quantization/projq_gptq.py, L686–L692](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L686-L692) · [gptqmodel/quantization/projq_gptq.py, L840–L848](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L840-L848)

[gptqmodel/quantization/projq_gptq.py, L875–L885](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L875-L885)

```python
                    if Hinv is not None:
                        Losses1[:, i] = (w - q.to(dtype=torch.float32)) ** 2 / d**2
                        err1 = (w.to(dtype=torch.float32) - q.to(dtype=torch.float32)) / d
                        W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                        Err1[:, i] = err1
                
                Q[:, i1:i2] = Q1
               
                if Hinv is not None:
                    Losses[:, i1:i2] = Losses1 / 2
                    W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

**Comparison.** In this configuration neither permutation branch rebinds `W`. With a valid inverse factor, a nonzero cross-block term can therefore persist. For example, at the first boundary columns 128 onward receive $-\mathrm{Err}_1 U_{0:128,128:}$, even though the within-block update occurred on a clone. The next residual is formed against that modified $W_{\rm work}$. There is no restoration from `W_orig` in the alternating loop. For a single block or a block-diagonal inverse factor this particular difference vanishes. The ordinary path uses feedback. The mock path can instead be selected after a failed numerical check. [gptqmodel/quantization/projq_gptq.py, L653–L668](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L653-L668) · [gptqmodel/quantization/projq_gptq.py, L782–L790](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L782-L790) · [gptqmodel/quantization/projq_gptq.py, L888–L899](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L888-L899)

## 7. Find the error directions and quantize their complement

**Main body.** [§4.2, Eqs. (3)–(5), p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=4) alternates between the best rank-$r_d$ projector for the residual and a weight solve on $X_\perp$. [Algorithm 1, lines 5–11, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) uses the same $X$ in the residual and in the complement.

**Released code.**

[gptqmodel/quantization/projq_gptq.py, L666–L675](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L666-L675)

```python
        for t in range(self.max_iterations):
            log.info(f"----------------iteration{t+1}-------------------")
            R = (W - current_W_hat) @ X_t  # (m, N)
            r = self.rank
            U, sigma, V_T = self.randomized_svd(A=R, rank=r)
            sigma = torch.diag(sigma)
            V_r = V_T.T  # (N, r)            
            P = V_r @ V_r.t()  # (N, N)
            I = torch.eye(P.shape[0], device=X.device,dtype=X_t.dtype)
            X_perp = X_t @ (I - P)  #(n,N)
```

[§6.4, p. 9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=9) specifies randomized truncation. The randomized SVD promotes half inputs to FP32, draws up to $r_d+8$ Gaussian probe columns and applies two normalized power iterations. A reduced QR gives an orthonormal basis. The SVD of the smaller matrix, sometimes evaluated through its transpose, supplies the right singular vectors, which are cast back to the residual dtype. [gptqmodel/quantization/projq_gptq.py, L586–L618](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L586-L618)

[gptqmodel/quantization/projq_gptq.py, L678–L682](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L678-L682)

```python
            X_perp_nt = X_perp.T.contiguous()  # (N, in_features)
            H_perp = self.build_hessian_from_X(
                X_new=X_perp_nt,
                target_device=W.device
            )
```

**Comparison.** The right-side projection matches the equation for the retained batch and the current working weight. The singular vectors approximate the leading subspace. The code explicitly materializes both $P$ and $I$. With 32,768 token positions each square array contains $2^{30}$ entries, or 2 GiB per array in FP16. The algebraically equivalent $X-(XV)V^\top$ avoids those square arrays. This is a dimension calculation, independent of runtime memory measurements.

The helper temporarily resets the accumulation state and calls `add_batch` on $X_\perp^\top$ alone. It restores the saved activation reference and counts afterward. The projected solve receives this newly damped matrix and reuses the first solve's `dead` mask. The returned sample count can thus still describe the original aggregate while the fitted curvature comes from a single projected batch. [gptqmodel/quantization/projq_gptq.py, L553–L583](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L553-L583) · [gptqmodel/quantization/projq_gptq.py, L686–L692](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L686-L692) · [gptqmodel/quantization/projq_gptq.py, L731–L733](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L731-L733)

## 8. Distinguish stopping from improvement

**Main body.** [§5.2, Proposition 5.4, Eqs. (14)–(16), p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=6) assumes the discrete step does not increase the objective at the chosen projector. [§6.1, p. 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=7) caps iteration at five.

**Released code.**

[gptqmodel/quantization/projq_gptq.py, L694–L700](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L694-L700)

```python
            current_W_hat = Q         
            final_residual = (W - current_W_hat) @ X_perp
            proj_loss = float((final_residual.to(torch.float32).norm(p='fro') ** 2).item())
            log.info(f"ProjQ: module {self.name} iteration {t+1} proj_loss: {proj_loss:.6f}")
            full_residual = (W - current_W_hat) @ X_t
            full_loss = float((full_residual.float().norm(p='fro') ** 2).item())
            log.info(f"ProjQ: module {self.name} iteration {t+1} full_loss: {full_loss:.6f}")
```

[gptqmodel/quantization/projq_gptq.py, L703–L716](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L703-L716)

```python
            if t >= 1:   
                rel_improve = abs(proj_loss - prev_proj_loss) / prev_proj_loss
                if prev_proj_loss != float('inf') and rel_improve < self.tol:
                    converged = True
                    converge_reason = "relative loss improvement < tol"
                    break

                if P_prev is not None:
                    P_diff = torch.norm(P_prev - P, p='fro').item()
                    log.info(f"ProjQ: {self.name} iter {t+1} P_diff: {P_diff:.6f}")
                    if P_diff < self.tol:
                        converged = True
                        converge_reason = "projector stabilized"
                        break
```

**Comparison.** Starting with the second round, either an absolute relative change below 0.02 or a projector distance below 0.02 stops the loop. A small increase can pass the first test. A previous loss of exactly zero has no denominator guard. The code keeps the current $Q$, including when the iteration budget expires. It never compares the new and old discrete solutions under the same projector to reject a worsening step. `full_loss` is a squared error on the retained unprojected inputs relative to the current `W`. It neither selects the iterate nor measures a post-adapter error. The convergence condition in the proposition remains an assumption. [gptqmodel/quantization/projq_gptq.py, L177–L185](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L177-L185) · [gptqmodel/quantization/projq_gptq.py, L718–L733](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/projq_gptq.py#L718-L733)

## 9. Pack the decoded layer and check its zero points on reload

**Main body.** [Algorithm 1, lines 14 and 21, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) assumes that the output of the weight optimizer is the base used to fit the adapter. A change at serialization would affect the residual before the adapter calculation begins.

**Released code.** The processor saves per-group scales and zero points plus one group index per input feature, replaces the module's dense weight with the solver output for replay, then creates the quantized module and packs it. The default configuration selects the GPTQ checkpoint format, int32 words and the CPU block packer. The default automatic backend resolves to Torch. [gptqmodel/looper/projq_processor.py, L160–L168](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/projq_processor.py#L160-L168) · [gptqmodel/looper/projq_processor.py, L231–L241](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/projq_processor.py#L231-L241) · [gptqmodel/looper/projq_processor.py, L288–L302](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/projq_processor.py#L288-L302) · [gptqmodel/looper/projq_processor.py, L317–L333](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/projq_processor.py#L317-L333) · [gptqmodel/quantization/config.py, L194–L223](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L194-L223) · [gptqmodel/models/base.py, L856–L875](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/base.py#L856-L875)

The CPU path uses `g_idx` to recover each group's offsets, stores FP16 scales and attempts a native implementation with a Python fallback. Sixteen 2-bit codes occupy one 32-bit word along input channels. The zero fields pack along output channels. The native implementation rounds and clamps the reconstructed code. The fallback explicitly rounds without that clamp. Both shown paths insert the supplied zero values directly. [gptqmodel/nn_modules/qlinear/__init__.py, L545–L571](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/__init__.py#L545-L571) · [gptqmodel/nn_modules/qlinear/__init__.py, L587–L608](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/__init__.py#L587-L608) · [gptqmodel_ext/pack_block_cpu.cpp, L123–L132](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel_ext/pack_block_cpu.cpp#L123-L132) · [gptqmodel_ext/pack_block_cpu.cpp, L158–L189](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel_ext/pack_block_cpu.cpp#L158-L189) · [gptqmodel/nn_modules/qlinear/__init__.py, L688–L701](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/__init__.py#L688-L701) · [gptqmodel/nn_modules/qlinear/__init__.py, L726–L738](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/__init__.py#L726-L738)

[gptqmodel/utils/model.py, L780–L785](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/utils/model.py#L780-L785)

```python
        if (
            quantize_config is not None
            and quantize_config.quant_method == METHOD.GPTQ
            and quantize_config.format == FORMAT.GPTQ
            and getattr(quant_linear_cls, "REQUIRES_FORMAT_V2", False)
        ):
```

The save-side conversion from internal V2 zero points to V1 is guarded by `METHOD.GPTQ`. ProjQ has its own method value. The writer serializes the quantization configuration and packed state. The reload path checks the producer version for asymmetric V1 and, for a Torch kernel requiring V2, converts the fields on load. [gptqmodel/quantization/config.py, L75–L81](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L75-L81) · [gptqmodel/models/writer.py, L235–L249](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/writer.py#L235-L249) · [gptqmodel/models/writer.py, L276–L284](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/writer.py#L276-L284) · [gptqmodel/nn_modules/qlinear/torch.py, L45–L53](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/torch.py#L45-L53) · [gptqmodel/models/loader.py, L718–L732](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/loader.py#L718-L732) · [gptqmodel/utils/model.py, L564–L587](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/utils/model.py#L564-L587)

[gptqmodel/utils/model.py, L487–L491](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/utils/model.py#L487-L491)

```python
    if bits == 2:
        if pack_dtype == torch.int64:
            module.qzeros.data += 0b0101010101010101010101010101010101010101010101010101010101010101
        elif pack_dtype == torch.int32:
            module.qzeros.data += 0b01010101010101010101010101010101
```

**Comparison and independent arithmetic.** If the saved fields already hold the unshifted zero values, the V1 load step adds `0x55555555` to an int32 word. Sixteen ones pack as `0x55555555` and become sixteen twos in `0xAAAAAAAA`. A code of 2 at scale 0.5 would then decode as 0 instead of 0.5. This is a prediction for the specified path, conditional on reaching conversion. A direct check would compare the last solver output, the packed zero words before and after reload and the same module's decoded weights. No change in any particular published checkpoint has been observed.

## 10. Recover the base residual for the adapter

**Main body.** [§4.3 and Algorithm 1, lines 13–17, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) require $\Delta W=W_0-Q$ and the original activation second moment $XX^\top$. This fit is independent of the final token-space projector.

**Released code.** The second script loads the quantized directory, sets `quantized_model.quantize_config.comp_method = args.comp_method`, and looks for `comp_adapter_train_64` under it. An existing directory skips generation. On a fresh path it samples up to 128 C4 prefixes and constructs a LoRA configuration. [comp_train.py, L276–L310](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/comp_train.py#L276-L310) · [comp_train.py, L320–L335](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/comp_train.py#L320-L335)

[comp_train.py, L312–L318](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/comp_train.py#L312-L318)

```python
        GPTQModel.adapter.generate(
            adapter=comp_adapter,
            model_id_or_path=args.model_id,
            quantized_model_id_or_path=args.quantized_model_dir,
            calibration_dataset=calibration_dataset_comp,
            calibration_dataset_concat_size=0,
        )
```

[gptqmodel/models/auto.py, L673–L681](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/auto.py#L673-L681)

```python
            quantized_model = GPTQModel.load(
                model_id_or_path=quantized_model_id_or_path,
                backend=BACKEND.TORCH,
                device=CPU,
                trust_remote_code=trust_remote_code,
                dtype=dtype,
            )

            qcfg = quantized_model.quantize_config
```

**Comparison.** The argument above is a path. The generator loads the quantized model again and takes its own configuration. The prior in-memory assignment is absent from the call and `comp_method` is absent from the base configuration's serialized fields. With the stock saved configuration, the generator therefore resolves to `eora` despite the README's `lordq` flag. A checkpoint carrying a separately specified method could choose the other branch. [gptqmodel/quantization/config.py, L262–L267](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L262-L267) · [gptqmodel/quantization/config.py, L608–L645](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/quantization/config.py#L608-L645) · [gptqmodel/looper/eora_processor.py, L57–L67](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/eora_processor.py#L57-L67)

The generator finds the quantized Torch linears, reloads the native model and runs the dequantization and adapter processors. The former transposes the decoded weight to output-by-input shape, then subtracts in FP32. This recomputes the residual from the native weights and the checkpoint, independently of the first phase's mutable working matrix. [gptqmodel/models/auto.py, L683–L710](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/auto.py#L683-L710) · [gptqmodel/models/base.py, L1077–L1111](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/base.py#L1077-L1111) · [gptqmodel/looper/dequantize_processor.py, L46–L62](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/dequantize_processor.py#L46-L62)

## 11. Accumulate the covariance and inspect the actual function call

**Main body.** [Lemma 4.2 and Algorithm 1, lines 15–17, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) use the uncentered sum of activation outer products. Uniformly multiplying that sum by a positive scalar would preserve the best product $BA$ when the inverse exists.

**Released code.** The generation API defaults to batch size one. The hook passes the number of batches $s$ to the statistic routine. For input $X_j$ in column notation and batch size $b_j$, the sequential single-device update is

$$
C_j=\frac{s}{s+b_j}C_{j-1}+\frac{X_jX_j^\top}{s}.
$$

Both helpers compute these weights. The processor multiplies the accumulated total before adding the new contribution. For 128 single-example updates, the first example has $(128/129)^{127}\approx 0.372$ times the weight of the last. This weighting can change the eigenspace, including with equal length examples. [gptqmodel/models/auto.py, L658–L665](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/auto.py#L658-L665) · [gptqmodel/looper/loop_processor.py, L154–L160](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/loop_processor.py#L154-L160) · [gptqmodel/looper/eora_processor.py, L104–L123](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/eora_processor.py#L104-L123) · [gptqmodel/eora/eora.py, L38–L54](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/eora.py#L38-L54) · [gptqmodel/eora/lordq.py, L49–L63](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/lordq.py#L49-L63) · [gptqmodel/looper/eora_processor.py, L148–L168](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/eora_processor.py#L148-L168)

[gptqmodel/looper/eora_processor.py, L249–L261](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/eora_processor.py#L249-L261)

```python
        activation_tensor = self._current_activations.pop(module.name, None)
        if activation_tensor is None:
            raise RuntimeError(f"Activation for module {module.name} not found!")

        A, B = self.eora_compute_lora(
            w_wq_delta=w_wq_delta,
            X=activation_tensor,  # New parameter
            name=module.name,
            eigen_scaling_diag_matrix=eigen_scaling_diag_matrix,
            rank=module.adapter_cfg.rank,
            dtype=module.module_dtype,
            device=module.weight.data.device,
        )
```

**Comparison.** The selected function receives `X=activation_tensor`. Neither `eora_compute_lora` nor `lordq_compute_lora` defines `X` or accepts arbitrary keywords. A call reaching this point would raise a Python argument-binding error before either helper performs the factorization. The following two steps explain the intended computation and the independent path that consumes an existing adapter. [gptqmodel/eora/eora.py, L80–L87](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/eora.py#L80-L87) · [gptqmodel/eora/lordq.py, L81–L88](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/lordq.py#L81-L88)

## 12. Compare both implementations of the factorization

**Main body.** [Lemma 4.2, Eqs. (6)–(7), Algorithm 1, lines 15–20, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) factors $C=U_X\Lambda U_X^\top$, forms $Y=U_X\Lambda^{1/2}$ and takes a rank-$r_a$ SVD of $\Delta WY$. For retained $U_r,\Sigma_r,V_r^\top$ the factors are

$$
B=U_r\Sigma_r^{1/2},\qquad A=\Sigma_r^{1/2}V_r^\top\Lambda^{-1/2}U_X^\top.
$$

**Released helpers, conditional on compatible arguments.** The default helper takes a float64 eigendecomposition, replaces negative eigenvalues by the smallest positive one, constructs $Y$ and $Y^{-1}$, then converts them to FP32. It computes the full reduced SVD before slicing the leading factors. Exact zeros remain exposed to reciprocal square roots. [gptqmodel/eora/eora.py, L92–L115](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/eora.py#L92-L115)

[gptqmodel/eora/eora.py, L117–L126](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/eora.py#L117-L126)

```python
    U, S, V = torch.linalg.svd(delta_scale, full_matrices=False)
    lowrank_r = rank
    truc_s = S[:lowrank_r]
    truc_u = U[:, :lowrank_r]
    truc_v = torch.matmul(V[:lowrank_r, :], scaling_matrix_inv)
    truc_sigma = torch.diag(truc_s)

    sqrtS = torch.sqrt(truc_sigma)
    B = torch.matmul(truc_u, sqrtS).to(dtype=dtype) # default to float16, check if we should save to float32
    A = torch.matmul(sqrtS, truc_v).to(dtype=dtype) # default to float16, check if we should save to float32
```

The `V` returned by this SVD already contains transposed right singular vectors, so the multiplication on line 121 has the order in Eq. (7). The helper returns $(A,B)$ to match the caller. [gptqmodel/eora/eora.py, L133–L137](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/eora.py#L133-L137)

The explicitly named `lordq` helper instead clamps every eigenvalue below $10^{-6}$, adds independent Gaussian jitter scaled by $10^{-6}$ to the weighted residual and uses a randomized SVD with sketch dimension at most $2r_a+5$. Its expression for $B$ casts the square root before multiplication. With FP32 singular vectors and a half target dtype, matching the operands would also need attention. [gptqmodel/eora/lordq.py, L10–L40](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/lordq.py#L10-L40) · [gptqmodel/eora/lordq.py, L97–L113](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/eora/lordq.py#L97-L113)

**Comparison.** Both expressions distribute the square root of the retained singular values between the factors. Neither uses the $N\times N$ projector as an inference operand. Regularization, batch weighting and approximate factorization determine whether the product minimizes exactly the objective printed in the lemma.

## 13. Save the factors and read them at inference

**Main body.** [Algorithm 1, line 21 and §5.1, Eq. (8), p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=5) return the quantized matrix and the pair of factors. The adapted linear is $Q+BA$ before any downstream update.

**Released code.** After a successful fit, the processor would substitute $Q+BA$ for replay and store the two factors separately on CPU. The writer uses per-module `lora_A.weight` and `lora_B.weight` keys with adapter alpha equal to rank. The reload transposes the stored factors for row-vector products. [gptqmodel/looper/eora_processor.py, L266–L283](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/eora_processor.py#L266-L283) · [gptqmodel/looper/eora_processor.py, L333–L355](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/looper/eora_processor.py#L333-L355) · [gptqmodel/models/writer.py, L98–L130](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/models/writer.py#L98-L130) · [gptqmodel/adapter/adapter.py, L204–L240](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/adapter/adapter.py#L204-L240)

With weight caching and streaming off by default, Torch's eager route decodes the grouped weights. The ordinary unpacker shifts and masks codes and zeros, then evaluates $s_g(c-z_g)$ for the input channel's group. The optional Triton decoder uses the same formula when available on suitable CUDA inputs in evaluation mode. [gptqmodel/nn_modules/qlinear/torch.py, L85–L100](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/torch.py#L85-L100) · [gptqmodel/nn_modules/qlinear/torch.py, L129–L137](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/torch.py#L129-L137) · [gptqmodel/nn_modules/qlinear/__init__.py, L446–L460](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/__init__.py#L446-L460) · [gptqmodel/nn_modules/qlinear/__init__.py, L482–L485](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/__init__.py#L482-L485) · [gptqmodel/nn_modules/qlinear/torch.py, L466–L496](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/torch.py#L466-L496) · [gptqmodel/nn_modules/triton_utils/dequant.py, L84–L88](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/triton_utils/dequant.py#L84-L88) · [gptqmodel/nn_modules/triton_utils/dequant.py, L111–L120](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/triton_utils/dequant.py#L111-L120)

[gptqmodel/nn_modules/qlinear/torch.py, L209–L223](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/nn_modules/qlinear/torch.py#L209-L223)

```python
    def _forward_eager(self, x: torch.Tensor, out_shape):
        num_itr = self.g_idx.shape[0] // x.shape[-1]
        weights = self._consume_prefetched_weights(x.dtype)
        if weights is None:
            weights = self.dequantize_weight(num_itr=num_itr).to(x.dtype)
        self._update_cached_weights(weights)
        out = torch.matmul(x, weights).reshape(out_shape)

        if self.bias is not None:
            out.add_(self.bias)

        if self.adapter:
            out = self.adapter.apply(x=x, out=out)

        return out
```

[gptqmodel/adapter/adapter.py, L156–L163](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/gptqmodel/adapter/adapter.py#L156-L163)

```python
        if out.dim() > x.dim() and out.shape[0] > 1:
            out_orgi_shape = out.shape
            out = out.view(-1, out.shape[-1])
            out.add_((x @ A_cast) @ B_cast)
            out = out.view(out_orgi_shape)
            return out
        else:
            return out.add_((x @ A_cast) @ B_cast)
```

**Comparison.** For a row input $x$, inference evaluates $xQ^\top+b+(xA^\top)B^\top$. The native adapter path applies no further scale. The two small products are evaluated for each input. No randomized sketch, curvature matrix or calibration sample enters this forward pass.

## 14. Keep downstream fine-tuning distinct from compensation

**Main body.** [§6.2, p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=8) describes training the initialized adapter on the downstream task. The concrete example in the README is GSM8K. [README.md, L48–L71](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/README.md#L48-L71)

**Released code.** The training script loads the quantized base, prepares it for low-bit training and builds a new PEFT configuration. On the Llama branch, only the query and value projections are targeted. The code remaps keys and loads them with `strict=False`. It logs missing and unexpected keys, so successful loading alone cannot establish that the full compensation adapter is preserved. The README requests rank 64 and alpha 16, whereas the compensation writer sets alpha equal to rank. [peft/gsm8k_ft.py, L273–L310](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_ft.py#L273-L310) · [peft/gsm8k_ft.py, L316–L354](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_ft.py#L316-L354)

Questions and answers are concatenated. Question tokens and label padding are masked for training. A Trainer updates the trainable parameters, after which the model and tokenizer are saved in a run-specific subdirectory. The evaluator separately loads a PEFT adapter, enables the cache and uses nonsampling generation with a 256-token limit. The short README evaluation command omits the adapter path and checkpoint-directory options, which default to `None`. It does not identify that saved subdirectory automatically. [peft/gsm8k_ft.py, L172–L196](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_ft.py#L172-L196) · [peft/gsm8k_ft.py, L214–L240](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_ft.py#L214-L240) · [peft/gsm8k_ft.py, L399–L418](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_ft.py#L399-L418) · [peft/gsm8k_eval.py, L142–L149](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_eval.py#L142-L149) · [peft/gsm8k_eval.py, L199–L216](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_eval.py#L199-L216) · [peft/gsm8k_eval.py, L265–L279](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/peft/gsm8k_eval.py#L265-L279) · [README.md, L74–L77](https://github.com/yy9301/ProjQ/blob/ddbdbaf1121d69129d2a0078079283fe60d4b6ac/README.md#L74-L77)

**Appendix context.** [Table 10, p. 16](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yu26bs/yu26bs.pdf#page=16) specifies three epochs and a learning rate of $3\times10^{-4}$ for 2-bit Llama 2 7B. The generic README uses three epochs at $5\times10^{-5}$. That command is a usage example with an unspecified model path.

## Source coverage and remaining gaps

This reading uses the ICML manuscript's Fig. 1 and §§3–5 on pp. 3–6, the method settings in §§6.1–6.2 and §6.4 on pp. 7–9, and the separately identified appendix table. It traces the stock Llama route through both launchers and the GSM8K example at the pinned commit. Other model families and task scripts were outside that execution path. The manuscript, Git source and arithmetic establish what to check. They do not establish which local patches, C4 sequences, binaries, model weights or adapter files produced the authors' runs.
