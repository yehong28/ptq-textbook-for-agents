# 098 · Model-Preserving Adaptive Rounding

[ICML 2026 manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf) · [Cornell-RelaxML/yaqa-quantization at `f9508723251ad839f0162326569f17fe70486fcc`](https://github.com/Cornell-RelaxML/yaqa-quantization/tree/f9508723251ad839f0162326569f17fe70486fcc)

YAQA asks how changing one weight matrix perturbs the final predictions of a language model. [Eqs. 1–2, p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=1) expand the original-to-modified KL divergence near the original weights $W^*$. A local reconstruction loss penalizes the error at this layer. The extra factor in YAQA estimates which directions of that output error the rest of the model amplifies.

## 1. Select a path that actually uses two factors

[§§3.2 and 4, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=5) distinguish Sketch A and Sketch B. The main weight-only comparison omits recovery fine-tuning. The release recommends B and delegates the quantization command to QTIP ([README.md L9–14](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/README.md#L9-L14), [hessian_llama/README.md L27–42](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/README.md#L27-L42)). The reconstruction here uses the documented B settings, a fresh output directory and one pass.

[hessian_llama/README.md L36–39](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/README.md#L36-L39)

```bash
    --hessian_sketch B \
    --power_iters 1 \
    --ctx_size 2048 \
    --n_seqs 65536 \
```

For the subsequent `quantize_llama/quantize_finetune_llama.py` run, in addition to `--base_model`, `--hess_path` and `--save_path`, the choices here are `--decode_mode quantlut_sym --tlut_bits 9 --scale_override 1 --ft_epochs 0`. These are explicit choices for tracing a compatible two-bit path. The release does not identify this exact combination as a paper command.

[quantize_llama/quantize_finetune_llama.py L47–53](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L47-L53)

```python
parser.add_argument('--td_x', default=16, type=int)
parser.add_argument('--td_y', default=16, type=int)
parser.add_argument('--L', default=16, type=int)
parser.add_argument('--K', default=2, type=int)
parser.add_argument('--V', default=2, type=int)
parser.add_argument('--tlut_bits', default=0, type=int)
parser.add_argument('--decode_mode', default='lut', type=str)
```

The default codebook arguments alone fail a check. The launcher passes all five settings directly, with no table supplied ([quantize_llama/quantize_finetune_llama.py L111–117](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L111-L117)). In ordinary Python with assertions enabled, `0 == 16` fails here.

[lib/codebook/bitshift.py L102–106](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L102-L106)

```python
        if decode_mode == 'lut':
            if tlut is None:
                assert tlut_bits == L
                self.register_buffer('tlut', torch.randn(2**L, V))
                self.register_buffer('lut', self.tlut.T.contiguous())
```

The selected mode uses the symmetric table construction ([lib/codebook/bitshift.py L146–170](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L146-L170)). At $V=2$ it loads a local k-means cache if present and otherwise fits on random pairs and rescales the centroids. The helper at [lib/utils/kernel_check.py L1–14](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/utils/kernel_check.py#L1-L14) also requires $L=16$, two to four bits, 9 table bits and $16\times16$ tiles. Eligibility alone does not establish that the compiled operations exist. The other two overrides avoid the parser's scale of −1 and its five recovery epochs ([quantize_llama/quantize_finetune_llama.py L27–44](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L27-L44), [lib/algo/finetune.py L300–312](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L300-L312)).

## 2. Sample the teacher and contract the gradients

[§3.2.2, Eqs. 12–13, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=5) starts both factors at identity. For sequence $b$ write $G_b=\sum_t g_{bt} x_{bt}^T$, where $x$ is an input and $g$ is the gradient with respect to the output of that linear map. One pass estimates $H_I$ proportional to the average of $G_b^T G_b$ and $H_O$ proportional to the average of $G_bG_b^T$.

The collector replaces projections in a half-open layer interval with custom backward paths, keeping their original weights ([hessian_llama/get_hess_llama.py L81–104](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L81-L104), [hessian_llama/get_hess_llama.py L174–189](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L174-L189)). Sampling comes from shuffled RedPajama contexts. The number of iterations uses floor division by local worker count and batch size ([hessian_llama/get_hess_llama.py L60–69](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L60-L69), [hessian_llama/get_hess_llama.py L217–241](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L217-L241)). The loss targets are categorical draws from the reference logits. The integer seed is the step index, with no rank term in this block.

[hessian_llama/get_hess_llama.py L243–249](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L243-L249)

```python
        with torch.no_grad():
            with isolate_rng():
                torch.manual_seed(i)
                fake_target = torch.distributions.categorical.Categorical(
                    logits=logits).sample()

        torch.nn.functional.cross_entropy(logits, fake_target).backward()
```

The backward pass returns the usual input gradient for upstream layers ([hessian_llama/custom_linear_B.py L44–56](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L44-L56)). The two contractions use the **same sequence** label `b` and two independent token labels `t` and `s`. Hence different positions of one sequence contribute cross terms. Different sequences do not. Summing gradients over the whole minibatch before taking the product would introduce terms $G_b^T G_{b'}$ for different sequences.

[hessian_llama/custom_linear_B.py L61–65](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L61-L65)

```python
                    grad_output = grad_output.float()
                    input = input.float()
                    in_hess = sym_to_flat(
                        torch.einsum('btm,btn,bsm,bsk->nk', grad_output, input,
                                     grad_output, input))
```

[hessian_llama/custom_linear_B.py L71–73](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L71-L73)

```python
                    out_hess = sym_to_flat(
                        torch.einsum('btm,btn,bsk,bsn->mk', grad_output, input,
                                     grad_output, input))
```

Both results are stored as lower triangles, averaged across ranks and divided by the sequence count on the owner ([hessian_llama/custom_linear_B.py L16–29](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L16-L29), [hessian_llama/custom_linear_B.py L66–94](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L66-L94)). The last step resets the counter, so the save routine uses a denominator of one after that division ([hessian_llama/get_hess_llama.py L251–260](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L251-L260)). The explicit $1/m$ and $1/n$ in the paper do not appear in these contractions. Constant positive multipliers cancel in the quantizer's independent mean-diagonal normalizations below.

**Two collection details matter.** The README describes optional FP64 accumulation ([hessian_llama/README.md L5–8](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/README.md#L5-L8), [hessian_llama/README.md L40–42](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/README.md#L40-L42)). The parser accepts the option ([hessian_llama/get_hess_llama.py L43–47](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L43-L47)), then overrides it inside the layer loop before constructing all seven wrappers ([hessian_llama/get_hess_llama.py L93–188](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L93-L188)). Consequently B selects FP32 storage ([hessian_llama/custom_linear_B.py L209–214](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L209-L214)).

[hessian_llama/get_hess_llama.py L88–91](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/get_hess_llama.py#L88-L91)

```python
    for i in range(len(model.model.layers)):
        l = model.model.layers[i]
        collect_hess = (i >= args.start_layer and i < args.end_layer)
        args.fp64_accum = False
```

The wrapper can preload both factors from matching files ([hessian_llama/custom_linear_B.py L214–235](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L214-L235)). In B's first iteration the reset clears only the input factor. The output factor is subsequently incremented and divided by the fresh count along with the input factor ([hessian_llama/custom_linear_B.py L83–94](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L83-L94)). A rerun in a populated directory can therefore include an old output term. If that old mean is $S$ and the fresh unnormalized sum is $T$, the saved result is $(S+T)/N$ for $N$ fresh sequences per worker.

[hessian_llama/custom_linear_B.py L57–59](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_B.py#L57-L59)

```python
                if it == 0:
                    if reset and is_buffer:
                        ctx.parent_class.hin.mul_(0)
```

**Separate A path.** [Eqs. 10–11, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=5) use within-token statistics. In [hessian_llama/custom_linear_A.py L51–72](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_A.py#L51-L72), the sequence axis is flattened with the batch axis and iteration zero builds an input Gram. Alternating steps contract a token with the opposite factor and weight its outer product ([hessian_llama/custom_linear_A.py L86–105](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_A.py#L86-L105), [hessian_llama/custom_linear_A.py L118–138](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/custom_linear_A.py#L118-L138)). This is why the six passes in [hessian_llama/README.md L10–21](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/hessian_llama/README.md#L10-L21) cannot be interpreted as six simultaneous B updates.

## 3. Change coordinates before factoring

[§3.1.1, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=4) uses a Kronecker approximation $H_O\otimes H_I$. At deployment it is the codes that matter. The two large factors are offline inputs for selecting them. The driver caches full-precision decoder outputs before spawning quantization ([quantize_llama/quantize_finetune_llama.py L177–212](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L177-L212)). It orders linear maps V, Q, K, O, up, gate, down. Each has its own two filenames ([quantize_llama/quantize_finetune_llama.py L79–99](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L79-L99)). The check for an already completed layer omits the gate file from its suffix list ([quantize_llama/quantize_finetune_llama.py L60–66](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L60-L66)), so a partial layer missing only that file can pass the check.

[lib/algo/finetune.py L154–164](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L154-L164)

```python
        in_hess_path = f'{args.hess_path}/{idx}_{in_hess_name}_hin.pt'
        out_hess_path = f'{args.hess_path}/{idx}_{out_hess_name}_hout.pt'

        H_data = torch.load(in_hess_path,
                            map_location=torch.device('cpu')).to(device)
        Hin = utils.flat_to_sym(H_data, n).to(torch.float64)
        Hin /= torch.diag(Hin).mean()
        H_data = torch.load(out_hess_path,
                            map_location=torch.device('cpu')).to(device)
        Hout = utils.flat_to_sym(H_data, m).to(torch.float64)
        Hout /= torch.diag(Hout).mean()
```

For a matrix with $m$ outputs and $n$ inputs, independent random sign vectors `SV` and `SU` have lengths $m$ and $n$ ([lib/algo/finetune.py L145–152](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L145-L152)). Signed Hadamard transforms change the bases of the weights and both factors. Each transformed factor receives a diagonal increment on each attempt until block factorization returns a result. The default increment is 0.01 ([quantize_llama/quantize_finetune_llama.py L30–35](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L30-L35), [lib/algo/finetune.py L167–187](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L167-L187)).

[lib/utils/math_utils.py L24–29](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/utils/math_utils.py#L24-L29)

```python
    DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    D = (DL @ DL.permute(0, 2, 1)).cpu()
    DL = torch.linalg.inv(DL)
    L = L.view(n, m, b)
    for i in range(m):
        L[:, i, :] = L[:, i, :] @ DL[i, :, :]
```

[lib/utils/math_utils.py L36–41](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/utils/math_utils.py#L36-L41)

```python
    L.view(m, b, m,
           b).permute(0, 2, 1,
                      3)[torch.arange(m), torch.arange(m)] = torch.stack(
                          [torch.eye(b, device=L.device, dtype=H.dtype)] * m)

    return (L, D.to(DL.device))
```

The helper takes Cholesky, right-divides each block column by its own diagonal block, and writes exact identity blocks. The caller then removes the diagonal, giving zero diagonal blocks and leaving **strict block** lower factors. Cholesky failure and a NaN factor return `None` ([lib/utils/math_utils.py L14–23](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/utils/math_utils.py#L14-L23), [lib/utils/math_utils.py L31–34](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/utils/math_utils.py#L31-L34)). In the selected run, $W$ in the rounding routine is the following normalized rotated matrix.

[lib/algo/finetune.py L192–197](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L192-L197)

```python
        Wr = utils.matmul_hadUt(utils.matmul_hadUt(W.T.to(device) * SV).T * SU)

        Wscale = Wr.square().mean().sqrt() / (
            cb.lut.to(torch.float64).square().mean().sqrt().float() *
            args.scale_override)
        Wr /= Wscale
```

## 4. Trace one diagonal of Eq. 6

[Eq. 6, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=4) has three feedback terms. With $E=W-\widehat W$ in the transformed coordinates, let $A$ and $B$ denote the strict output and input factors. The target is

$$
W + A^T E B + A^T E + E B .
$$

The terms read residuals below and to the right, below in the current column, and to the right in the current row, respectively. The strict blocks explain why it is safe for the slices to include a tile that still has a zero reconstruction.

[lib/algo/ldlq.py L35–38](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/ldlq.py#L35-L38)

```python
            thing = W[jm*td_x:(jm+1)*td_x, jn*td_y:(jn+1)*td_y] + (
                Lout[jm*td_x:, jm*td_x:(jm+1)*td_x].T @ (W[jm*td_x:, jn*td_y:] - hatW[jm*td_x:, jn*td_y:]) @ Lin[jn*td_y:, jn*td_y:(jn+1)*td_y] + \
                Lout[jm*td_x:, jm*td_x:(jm+1)*td_x].T @ (W[jm*td_x:, jn*td_y:(jn+1)*td_y] - hatW[jm*td_x:, jn*td_y:(jn+1)*td_y]) + \
                (W[jm*td_x:(jm+1)*td_x, jn*td_y:] - hatW[jm*td_x:(jm+1)*td_x, jn*td_y:]) @ Lin[jn*td_y:, jn*td_y:(jn+1)*td_y])
```

The diagonal traversal starts along the right edge and continues along the top. Each walk increments the row while decrementing the column. Its tiles are stacked before any of them is written ([lib/algo/ldlq.py L28–34](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/ldlq.py#L28-L34), [lib/algo/ldlq.py L39–44](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/ldlq.py#L39-L44), [lib/algo/ldlq.py L53–59](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/ldlq.py#L53-L59)).

[lib/algo/ldlq.py L23–26](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/ldlq.py#L23-L26)

```python
    starts = [
        *[(m // td_x - i - 1, n // td_y - 1) for i in range(m // td_x)],
        *[(0, n // td_y - i - 1) for i in range(n // td_y)]
    ]
```

The two lists both include the top-right corner. Thus an $R\times C$ grid visits $R+C$ starting points for $R+C-1$ distinct diagonals. On a two-by-two grid, the starts are $(1,1),(0,1),(0,1),(0,0)$. The second walk from $(0,1)$ recomputes both off-diagonal tiles. They depend only on the bottom-right tile. For deterministic coding with unchanged factors the extra work leaves the result unchanged.

**Independent scalar check.** Take $W_{00}=0.32$, $W_{11}=0.4$, other entries zero, $A_{10}=0.7$ and $B_{10}=0.75$. Nearest-integer coding rounds the bottom-right and both off-diagonal entries to zero. The mixed term contributes $0.7(0.4)0.75=0.21$, enough to move the top-left target from 0.32 to 0.53. Removing it changes the rounded result. This checks the dependency algebra separately from the release's trellis quantizer.

## 5. Store the code path and recover a linear map

The paper treats the quantizer as a separate design choice ([§3, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=3)). For the kernel path, the release permutes each flattened tile before coding and reverses the permutation on the reconstruction alone. This keeps future feedback in weight coordinates while leaving the codes in kernel order ([lib/algo/ldlq.py L10–22](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/ldlq.py#L10-L22), [lib/algo/finetune.py L199–206](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L199-L206)).

[lib/algo/ldlq.py L45–51](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/ldlq.py#L45-L51)

```python
        if for_kernel:
            qtarget, targetidx = cb.quantize(target[..., _PERMUTE])
            qtarget = qtarget[..., _INV_PERMUTE].reshape(-1, td_x, td_y)
        else:
            qtarget, targetidx = cb.quantize(target)
            qtarget = qtarget.reshape(-1, td_x, td_y)
        targetidx = targetidx.reshape(-1, td_x, td_y // V)
```

Each tile is first encoded after a cyclic shift. A state from this trial fixes the overlap for a second Viterbi pass in unshifted order ([lib/codebook/bitshift.py L229–273](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L229-L273), [lib/codebook/bitshift.py L281–302](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L281-L302)).

[lib/codebook/bitshift.py L303–312](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L303-L312)

```python
    def quantize(self, X, **kwargs):
        X = X.T.contiguous().to(torch.float16)
        T = X.shape[0]
        roll_X = torch.roll(X, T // (2 * self.V) * self.V, 0)
        state = self.quantize_seq(roll_X, overlap=None)
        overlap = state[T // (2 * self.V)] >> self.K * self.V
        state = self.quantize_seq(X, overlap=overlap)
        hatX = self.recons(state).transpose(0, 1).reshape(X.shape)
        return hatX.T.contiguous().to(X.device), state.T.contiguous().to(
            X.device)
```

With $K=2,V=2$, each new state contributes four bits. A tile has 128 states and 512 payload bits. The packer checks adjacent overlap and removes the redundant tail before padding to words ([lib/codebook/bitshift.py L314–347](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L314-L347)). The kernel path additionally rearranges bytes across groups of tiles ([lib/algo/finetune.py L209–222](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L209-L222)). The 64 bytes per tile exclude the table, signs and scales.

[lib/algo/finetune.py L227–231](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L227-L231)

```python
        hatW = (utils.matmul_hadU((utils.matmul_hadU(hatWr) * SU).T) * SV).T
        W = W.to(device)
        err_num = torch.trace((Wr - hatWr) @ Hin @ (Wr - hatWr).T @ Hout)
        err = err_num / torch.trace(Wr @ Hin @ Wr.T @ Hout)
        print(f'{idx}_{name} 2 sided proxy err {err.item()}', err_num)
```

The two-sided numerator matches the trace form on [p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/tseng26b/tseng26b.pdf#page=4), evaluated with the transformed, regularized factors. The file stores the numerator as `proxy_err`, even though the printout also gives a ratio. The file includes the packed trellis, signs, scale and optional table ([lib/algo/finetune.py L238–260](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L238-L260)). The in-memory module folds the scale into `SV`. Its final save divides the scale back out ([lib/algo/finetune.py L278–293](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L278-L293), [lib/algo/finetune.py L317–329](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/algo/finetune.py#L317-L329)).

The conversion script builds a quantized Llama from the saved configuration, reads each projection and saves the assembled model ([quantize_llama/quantize_finetune_llama.py L122–138](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/quantize_finetune_llama.py#L122-L138), [quantize_llama/hfize_llama.py L21–42](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/hfize_llama.py#L21-L42), [quantize_llama/hfize_llama.py L68–80](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/hfize_llama.py#L68-L80), [quantize_llama/hfize_llama.py L111–130](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/quantize_llama/hfize_llama.py#L111-L130)). The selected path writes `rcp_int = 0`, so unpacking restores the scale on the output side ([lib/utils/data_utils.py L281–303](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/utils/data_utils.py#L281-L303)). The linear wrapper constructs the decoder on first use and passes both sign vectors with the trellis ([lib/linear/quantized_linear.py L93–112](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/linear/quantized_linear.py#L93-L112), [lib/linear/quantized_linear.py L138–151](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/linear/quantized_linear.py#L138-L151)).

[lib/codebook/bitshift.py L463–468](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L463-L468)

```python
            if bs == 1 and self.has_kernel:
                wrapper = getattr(
                    torch.ops.quip_lib,
                    f"decompress_matvec_qtip_{m}_1_{x.numel()}_{self.cb.K}")

                x = wrapper(trellis, x, self.cb.tlut)
```

Evaluation applies the input signs and Hadamard transform before the coded product. A single flattened token with kernel support selects a shape-specific operator. Larger batches follow a separate kernel path. Without kernel support, evaluation unpacks the trellis and multiplies by a reconstructed matrix. The output transform and scaled `SV` restore the output coordinates ([lib/codebook/bitshift.py L448–461](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L448-L461), [lib/codebook/bitshift.py L470–494](https://github.com/Cornell-RelaxML/yaqa-quantization/blob/f9508723251ad839f0162326569f17fe70486fcc/lib/codebook/bitshift.py#L470-L494)).

**Verification boundary.** This trace checks the source and the two-by-two dependency example. It does not verify an external Hessian archive, compiled operators, model quality or a checkpoint round trip.
