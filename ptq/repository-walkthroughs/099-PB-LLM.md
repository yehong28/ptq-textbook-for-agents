# 099 · PB-LLM: Partially Binarized Large Language Models

[ICLR 2024 manuscript](https://openreview.net/pdf?id=BifeBRhikU) · [Local manuscript text](https://openreview.net/pdf?id=BifeBRhikU) · [hahnyuan/PB-LLM at `fe85da943d9df48ab6455d698f75406bb0bfefbc`](https://github.com/hahnyuan/PB-LLM/tree/fe85da943d9df48ab6455d698f75406bb0bfefbc)

[§§3.2–3.4, pp. 5–7](https://openreview.net/pdf?id=BifeBRhikU#page=5) describe two ways of keeping a small set of weights at higher precision. Both assign precision element by element. The two programs choose different subsets, estimate different binary scales and share a mask only under an explicit option. Their final model files contain ordinary dense weights.

## 1. Fix the PTQ recipe and collect activations

[README.md L65–65](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/README.md#L65-L65)

```bash
CUDA_VISIBLE_DEVICES=3 python run.py huggyllama/llama-7b c4 xnor --low_frac 0.9 --high_bit 8 --salient_metric hessian
```

The [§3.3 objective in Eq. 4](https://openreview.net/pdf?id=BifeBRhikU#page=6) is layer-output reconstruction. From `gptq_pb/` the example selects Hessian salience, a target of 90% low-precision entries and eight bits for the remainder. It leaves `nsamples=128`, `percdamp=0.01`, `blocksize=128` and `groupsize=-1` ([gptq_pb/run.py L215–247](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L215-L247)). The negative group size expands to the input width, making a single salience group across the matrix. The 128-column block controls GPTQ scheduling, a separate decision ([gptq_pb/low_quant.py L8–21](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/low_quant.py#L8-L21)).

The code loads Llama with a sequence length of 2,048, samples C4 windows and intercepts the first block's input and attention mask ([gptq_pb/run.py L26–31](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L26-L31), [gptq_pb/run.py L281–292](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L281-L292), [gptq_pb/datautils.py L69–91](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/datautils.py#L69-L91), [gptq_pb/run.py L60–89](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L60-L89)). All selected projections of the current block see the same pre-quantization pass. A second pass after replacing weights supplies the inputs for the next block ([gptq_pb/run.py L116–144](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L116-L144), [gptq_pb/run.py L146–178](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L146-L178)). Hence errors from earlier blocks enter the fit, while an earlier projection's newly rounded weights do not change the already collected statistics of another projection in the same block.

[gptq_pb/gptq.py L45–51](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L45-L51)

```python
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
```

The hook records the number of examples before flattening sequence positions ([gptq_pb/gptq.py L35–44](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L35-L44)). With token columns in $X$ and $N$ examples, the recurrence gives $2XX^T/N$. The output supplied to the hook is only retained for debugging. The scale convention here affects absolute reported errors.

## 2. Choose a fixed set of exceptional weights

[§3.2.1, p. 5](https://openreview.net/pdf?id=BifeBRhikU#page=5) discusses magnitude or Hessian selection, and [§3.3, p. 6](https://openreview.net/pdf?id=BifeBRhikU#page=6) describes a score with a squared inverse-Hessian diagonal in the denominator. The implementation handles dead input columns, adds damping, computes the inverse and then takes another Cholesky factor.

[gptq_pb/gptq.py L69–71](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L69-L71)

```python
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
```

[gptq_pb/gptq.py L75–81](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L75-L81)

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

Let $R$ be this upper triangular factor, with $R^TR=H_{\mathrm{damped}}^{-1}$. The score below uses $W_{ij}^2/R_{jj}^2$. Replacing $R_{jj}$ by the diagonal entry of the full inverse changes the score. Even on a diagonal inverse with entries 1 and 4, weights 1 and 3 score 1 and 2.25 in this code, compared with 1 and 0.5625 using the squared full inverse diagonal. The ranking reverses.

[gptq_pb/gptq.py L93–99](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L93-L99)

```python
            elif self.salient_metric == "hessian":
                tmp = (
                    W[:, st:ed] ** 2
                    / (torch.diag(H[st:ed, st:ed]).reshape((1, -1))) ** 2
                )
                thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * low_frac)]
                mask[:, st:ed] = tmp <= thresh
```

The flattening pools output rows within the input group, and true means **low precision**. For $M$ distinct scores and fraction $f<1$, the zero-based threshold and inclusive comparison select $\lfloor Mf\rfloor+1$ entries. Ties may select more. With ten distinct scores and $f=0.9$, all ten are low precision. The formula also indexes beyond the sorted vector at exactly one. The alternative magnitude branch uses the same threshold convention ([gptq_pb/gptq.py L84–92](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L84-L92)).

## 3. Recover the actual two grids

[§3.3, p. 6](https://openreview.net/pdf?id=BifeBRhikU#page=6) describes per-channel asymmetric quantization, with a mean and binary scale for nonsalient entries and a min–max grid for salient entries. The order of calibration determines which values influence each grid.

[gptq_pb/gptq.py L62–63](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L62-L63)

```python
        if not self.high_quantizer.ready():
            self.high_quantizer.calibrate(W, weight=True)
```

**High grid.** Calibration comes before dead-column replacement and before either mask exists. The constructor selects per-row, asymmetric, no MSE search ([gptq_pb/run.py L132–137](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L132-L137), [gptq_pb/high_quant.py L12–26](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/high_quant.py#L12-L26)). The implementation uses the full original row, expands its range to include zero and replaces a zero range by $[-1,1]$. For this example the step is the resulting range divided by 255 and the zero point is rounded ([gptq_pb/high_quant.py L29–38](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/high_quant.py#L29-L38), [gptq_pb/high_quant.py L50–69](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/high_quant.py#L50-L69)). At use time the rounded code is offset, clipped and decoded ([gptq_pb/high_quant.py L6–8](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/high_quant.py#L6-L8), [gptq_pb/high_quant.py L113–116](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/high_quant.py#L113-L116)). The high grid stays per row even if the user shortens the low groups.

**Low grid.** The release checks block alignment, replaces the exceptional entries by zeros and passes this tensor into the XNOR calibrator.

[gptq_pb/gptq.py L102–105](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L102-L105)

```python
            assert self.low_quantizer.groupsize % blocksize == 0
            self.low_quantizer.calibrate(
                W[:, st:ed] * mask[:, st:ed], mask[:, st:ed], groupi=groupi
            )
```

[gptq_pb/low_quant.py L25–32](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/low_quant.py#L25-L32)

```python
        if self.method=="xnor":
            # TODO: seems to have problem
            w_mean = w.mean(-1).view(-1, 1)  # oc, ic(blocksize)
            self.mean[groupi]=w_mean
            w = w - w_mean  # oc, ic(blocksize)
            # non_zero_nums = (w != 0).float().sum(-1,keepdim=True)
            # scale = w.abs().sum(-1,keepdim=True)/(non_zero_nums+1e-5)
            scale=w.abs().mean(-1,keepdim=True)
```

For a group with $g$ columns in one output row let $v_j=M_j w_j$ where $M_j=1$ selects low precision. The fitted values are $\mu=\sum_j v_j/g$ and $\alpha=\sum_j|v_j-\mu|/g$. Masked-out entries still contribute $|\mu|$ to the numerator. For weights $(1,3,100,100)$ with only the first two selected, the fitting vector is $(1,3,0,0)$ and $(\mu,\alpha)=(1,1)$. Using only selected entries would give $(2,1)$. The current column is then decoded as $\mu+\alpha\,\operatorname{sign}(w-\mu)$. At equality `sign(0)` returns zero, giving the center itself.

[gptq_pb/low_quant.py L75–82](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/low_quant.py#L75-L82)

```python
        if self.method=="xnor":
            # return torch.zeros_like(w)
            w_mean = self.mean[groupi]
            w = w - w_mean  # oc, ic
            w = w.sign()
            # TODO remove to
            w = w * self.scale[groupi]
            w+=w_mean
```

## 4. Apply feedback with the correct sign

For each column the two grids decode the current, already corrected values. The Boolean mask and calibration parameters remain fixed ([gptq_pb/gptq.py L128–147](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L128-L147)). A true entry selects the low grid.

[gptq_pb/gptq.py L149–155](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L149-L155)

```python
                    q_high = self.high_quantizer.quantize(w.unsqueeze(1)).flatten()
                    # TODO: support groupsize>1
                    groupi = col_st // self.low_quantizer.groupsize
                    q_low = self.low_quantizer.quantize(
                        w.unsqueeze(1), groupi
                    ).flatten()
                    q = q_high * ~mask1[:, i] + q_low * mask1[:, i]
```

[gptq_pb/gptq.py L161–168](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L161-L168)

```python
                    err1 = (w - q) / d
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                    Err1[:, i] = err1

                W[:, col_st:col_ed] = Q1
                Losses += torch.sum(Losses1, 1) / 2

                W[:, col_ed:] -= Err1.matmul(Hinv[col_st:col_ed, col_ed:])
```

For current value $w$ and reconstruction $q$, the next columns receive $-(w-q)R_{i,j}/R_{i,i}$. The code applies the same subtraction to trailing blocks through accumulated normalized errors. The comparison branch `--disable_gptq` uses the same precision assignment and both grids but skips feedback ([gptq_pb/gptq.py L116–127](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L116-L127)).

**Equation check.** The [ICLR text, Eq. 5](https://openreview.net/pdf?id=BifeBRhikU#page=6) extracts as addition with numerator $w-\widehat w$. The [author preprint, rendered p. 6](https://arxiv.org/pdf/2310.00034#page=6) visibly prints the plus sign with that numerator. The pinned code subtracts. For the first column of a two-feature problem, take $H^{-1}$ with diagonal 1 and off-diagonal 0.5. Its first Cholesky row is $(1,0.5)$. Rounding 0.4 to zero moves a later value of 0.6 to 0.4 by subtraction or 0.8 by addition. The corresponding residuals are $(0.4,0.2)$ and $(0.4,-0.2)$. In the quadratic metric $H$ they cost 0.16 and approximately 0.3733. Subtraction minimizes the conditional loss for this pair before the second rounding decision. This check isolates the sign from the triangular-factor convention.

## 5. Understand what the QAT option freezes

The separate example uses OPT-1.3B, RedPajama and 10% outliers. The README's singular `--train_step` abbreviates `--train_steps` in the default argument parser ([qat/run_qat.py L152–180](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/run_qat.py#L152-L180)). The example below selects the ordinary variant.

[README.md L83–83](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/README.md#L83-L83)

```bash
CUDA_VISIBLE_DEVICES='1' python qat/run_qat.py --binarization_method=xnor_outlier --model_id=facebook/opt-1.3b --train_step=10000 --dataset=red_pajama --outlier_fraction 0.1
```

The training helper freezes the existing model, promotes low-precision parameters to float32 and enables gradient checkpointing ([utils.py L29–50](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/utils.py#L29-L50)). The script then replaces every `nn.Linear` it finds, creating new parameters from the original storage ([qat/run_qat.py L45–66](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/run_qat.py#L45-L66), [quant/outlier_quantizer.py L33–49](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L33-L49)). The printed trainable-parameter count precedes this replacement. It therefore cannot describe the final optimizer inputs ([qat/run_qat.py L83–110](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/run_qat.py#L83-L110)). The data dispatcher is at [datautils.py L40–49](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/datautils.py#L40-L49). The training arguments specify four-step accumulation, BF16, AdamW and cosine scheduling ([qat/run_qat.py L112–138](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/run_qat.py#L112-L138)).

[§3.4.1, p. 7](https://openreview.net/pdf?id=BifeBRhikU#page=7) says the salient entries are selected by magnitude and frozen at the start. The ordinary release path takes two order statistics of **signed** weights, each across the entire matrix. It keeps entries strictly outside the thresholds ([quant/outlier_quantizer.py L54–71](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L54-L71)). For a skewed distribution, two signed tails allocate exceptions differently from a common absolute-value cutoff.

[quant/outlier_quantizer.py L69–75](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L69-L75)

```python
            outliers = (w < lower_threshold) | (w > upper_threshold)

            self.outlier_mask = outliers.detach()
            self.binary_scale = (
                w[~self.outlier_mask].abs().mean(-1).view(-1, 1).detach()
            )
            self.weight.data = weight_quant_8bit(w)
```

The mask is captured before `weight_quant_8bit` replaces the entire underlying matrix. The routine rounds the row minimum itself, scales by the row range, casts to unsigned bytes **before** clipping, then returns floating reconstructions ([quant/outlier_quantizer.py L10–29](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L10-L29)). For example, in a row $(-0.25,0.25)$ the rounded minimum is zero and the first pre-cast code is negative. Clipping an already unsigned tensor cannot recover which original entries were negative. The formula also contains no floor on a zero range. Thus the values protected by detachment need not equal the starting pretrained values.

[§3.4.2, Eqs. 6–9, p. 7](https://openreview.net/pdf?id=BifeBRhikU#page=7) gives the mean absolute value as the least-squares scale for a sign vector. Which values form that vector matters. Boolean indexing below produces one flat vector. The mean over its final axis is one detached scalar for the matrix, even when output rows differ strongly in scale.

[quant/outlier_quantizer.py L90–99](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L90-L99)

```python
        if self.training:
            self.binary_scale = (
                self.weight[~self.outlier_mask].abs().mean(-1).view(-1, 1).detach()
            )
        scaled_weight = self.weight * self.outlier_scale
        binary_weight = STEBinary().apply(self.weight) * self.binary_scale
        if not self.train_outlier:
            scaled_weight = scaled_weight.detach()
        w_sim = torch.where(self.outlier_mask, scaled_weight, binary_weight)
        return w_sim
```

The forward sign has a straight-through backward rule ([quant/quantizer.py L18–25](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/quantizer.py#L18-L25)). The selected outlier branch has no direct weight gradient because `train_outlier` defaults to false. The ordinary branch receives the upstream gradient multiplied by the detached scalar. The two are merged for a dense floating-point linear operation ([quant/outlier_quantizer.py L101–106](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L101-L106)). This describes the local gradient path, without asserting bitwise constancy under every possible optimizer.

**Separate Hessian option.** The command in [README.md L87–89](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/README.md#L87-L89) requests a previously saved PTQ mask. The PTQ writer uses model-plus-module identity and the low fraction in the filename ([gptq_pb/run.py L38–39](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L38-L39), [gptq_pb/gptq.py L108–114](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L108-L114)). The QAT reader complements the mask and falls back to signed tails if the file is absent ([quant/outlier_quantizer.py L126–143](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L126-L143)). Its filename has no saliency criterion, group size or calibration split. The existence of a file alone cannot establish that it was produced by Hessian selection. In particular, the Llama example does not prepare OPT masks.

## 6. Separate storage estimates from serialized weights

[§3.2.1, Eq. 3, p. 5](https://openreview.net/pdf?id=BifeBRhikU#page=5) counts binary entries, salient values and an optional bitmap. The 90/10 eight-bit example costs $0.9+0.1(8)+1=2.7$ bits per weight in that accounting. The QAT logger instead creates a temporary CSR representation of masked unsigned values and charges eight bits each for column indices, stored values and row pointers. It adds one bit per weight for the binary part ([qat/run_qat.py L101–110](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/run_qat.py#L101-L110)).

[quant/outlier_quantizer.py L116–122](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L116-L122)

```python
    def calc_memory_consumption(self):
        w =weight_quant_8bit(self.weight.data,simulated=False)
        w_outlier=w*self.outlier_mask

        w2=w_outlier.to_sparse_csr()
        outlier_nbits=(w2.col_indices().numel()*8+w2.values().shape.numel()*8+ w2.crow_indices().numel()*8)/w.numel()
        self.outlier_nbits=outlier_nbits
```

The count is a modeled cost. It uses fixed bit assumptions for indices and excludes explicit scales. An exceptional entry that becomes a zero byte can also disappear from the sparse count.

**PTQ output.** The default mask writer is enabled ([gptq_pb/gptq.py L8–9](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L8-L9)) and creates `./outputs/mask` with a single-level directory call ([gptq_pb/gptq.py L108–114](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L108-L114)). A fresh working directory without `./outputs` will need that parent for the command to reach the sweep. The code writes reconstructed values back in the original layer dtype ([gptq_pb/gptq.py L180–184](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/gptq.py#L180-L184)). The README invocation omits `--save`. When enabled, saving and loading use a pretrained model directory whose name ends with `.pt` ([gptq_pb/run.py L261–268](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L261-L268), [gptq_pb/run.py L276–282](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L276-L282), [gptq_pb/run.py L315–319](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/gptq_pb/run.py#L315-L319)).

**QAT output.** After training, `eval()` prevents the binary scale from being recomputed. Conversion reuses the last cached scalar, materializes the mixed tensor and substitutes regular linear layers before saving ([qat/run_qat.py L69–80](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/run_qat.py#L69-L80), [qat/run_qat.py L138–148](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/run_qat.py#L138-L148), [quant/outlier_quantizer.py L83–99](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L83-L99)).

[quant/outlier_quantizer.py L108–114](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/quant/outlier_quantizer.py#L108-L114)

```python
    def to_regular_linear(self):
        w = self.binarize_except_outliers()
        linear = nn.Linear(w.shape[1], w.shape[0], bias=self.bias is not None)
        linear.weight.data = w
        if self.bias is not None:
            linear.bias.data = self.bias
        return linear
```

The evaluation script opens a regular FP16 causal model ([qat/eval_after_qat.py L11–24](https://github.com/hahnyuan/PB-LLM/blob/fe85da943d9df48ab6455d698f75406bb0bfefbc/qat/eval_after_qat.py#L11-L24)). The two released save paths establish dense simulation. No packed binary inference path, measured compression ratio or model run was verified. The ICLR comparison uses the local text extraction, with the preprint PDF used for the visual equation check.
