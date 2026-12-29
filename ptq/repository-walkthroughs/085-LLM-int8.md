# LLM.int8() | Which values reach the high-precision product?

**Tim Dettmers, Mike Lewis, Younes Belkada and Luke Zettlemoyer.** *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, NeurIPS 2022. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf) · [Pinned source](https://github.com/bitsandbytes-foundation/bitsandbytes/tree/43bbf8bdef94f0120dba1a7180fd4baa9e077f04)

A single large feature can set the scale for every other value in its token row. LLM.int8() gives each dot product its own pair of scales and diverts selected feature dimensions into a floating-point product. The precision of that product and the precision of the weights supplied to it are separate questions.

**Source boundary.** The checkout is `ptq/codebases/git-clones/bitsandbytes-foundation/bitsandbytes/43bbf8bdef94f0120dba1a7180fd4baa9e077f04` at commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`. This trace follows the CUDA path of `Linear8bitLt` with FP16 activations, stored INT8 weights, a threshold of 6.0 and no weight gradient. The projection call, the repository's Transformers benchmark and the paper's original model experiments are distinguished below.

## 1. Resolve two switches before interpreting the class name

**Main body.** Section 3 and Figure 2 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=3), [p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=4)) combine vector-wise absolute-maximum quantization and mixed-precision decomposition. Section 3.2 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5)) reports a threshold $\alpha=6.0$.

[benchmarking/int8/int8_benchmark.py, L20–L29](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/benchmarking/int8/int8_benchmark.py#L20-L29) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_threshold=6.0,
    ),
    attn_implementation="sdpa",
    torch_dtype=torch.float16,
)
```

This generation benchmark specifies the threshold and requests eight-bit loading for Llama-3.1-8B. The short LLaMA-2 example only passes `load_in_8bit=True` and leaves the remaining configuration to Transformers ([examples/int8_inference_huggingface.py, L4–L18](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/examples/int8_inference_huggingface.py#L4-L18)). The pinned repository directly supplies both switches in its projection tests.

[tests/test_linear8bitlt.py, L179–L185](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/tests/test_linear8bitlt.py#L179-L185) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    linear_custom = Linear8bitLt(
        linear.in_features,
        linear.out_features,
        linear.bias is not None,
        has_fp16_weights=False,
        threshold=6.0,
    )
```

The test copies a floating-point projection into a frozen `Int8Params` and moves it to an accelerator ([tests/test_linear8bitlt.py, L175–L193](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/tests/test_linear8bitlt.py#L175-L193)). This fixes the local code path independently of the external Transformers version. Direct construction has different defaults.

[bitsandbytes/nn/modules.py, L1050–L1057](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L1050-L1057) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    def __init__(
        self,
        input_features: int,
        output_features: int,
        bias=True,
        has_fp16_weights=True,
        threshold=0.0,
        index=None,
```

With `has_fp16_weights=True` the parameter retains its floating-point values. With `threshold=0.0` the mixed branch is disabled. In particular, the custom layer example in the quickstart sets only the first switch to false ([docs/source/quickstart.mdx, L121–L131](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/docs/source/quickstart.mdx#L121-L131)). It stores INT8 weights but does not select outlier columns. The constructor copies both settings into the multiplication state ([bitsandbytes/nn/modules.py, L1082–L1093](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L1082-L1093)).

## 2. Quantize the stored projection along the correct axis

**Main body.** Section 2.1 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=3)) defines the symmetric range $[-127,127]$. Equation (7) in Section 3.1 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=4)) calls for one scale per activation row and one per weight **column** for $XW$.

PyTorch stores $B=W^\top$ with shape $[o,h]$ for $o$ outputs and $h$ input features. Taking maxima along the last dimension of $B$ therefore gives the paper's weight-column statistics. For a floating-point CPU parameter moving to a real device, the transfer method calls the quantizer ([bitsandbytes/nn/modules.py, L785–L809](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L785-L809)).

[bitsandbytes/nn/modules.py, L737–L748](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L737-L748) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    def _quantize(self, device):
        if self.has_fp16_weights:
            return super().to(device)

        # We quantize the weight and store in 8bit row-major
        B = self.data.contiguous().to(device=device, dtype=torch.float16)
        CB, SCB, _ = bnb.functional.int8_vectorwise_quant(B)
        self.data = CB
        self.CB = CB
        self.SCB = SCB

        return self
```

The weight call omits a threshold, so the functional wrapper passes zero ([bitsandbytes/functional.py, L1657–L1675](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/functional.py#L1657-L1675)). For nonzero row maximum $b_j=\max_k|B_{jk}|$, the weight code is $C_{B,jk}=\mathrm{round}(127 B_{jk}/b_j)$. The vector `SCB` holds the maxima themselves. A single quantization covers **all** input features before any prompt is seen. There is no calibration pass or fixed list of high-precision weight columns in this path.

[bitsandbytes/nn/modules.py, L1159–L1163](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L1159-L1163) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    def init_8bit_state(self):
        self.state.CB = self.weight.CB
        self.state.SCB = self.weight.SCB
        self.weight.CB = None
        self.weight.SCB = None
```

On first use the layer transfers the code and scale references into the multiplication state. It aligns the bias dtype with the input and calls `bnb.matmul` ([bitsandbytes/nn/modules.py, L1180–L1194](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L1180-L1194)). The forward function reuses those codes when the layer has frozen INT8 weights. A missing cache or the floating-weight branch can trigger weight quantization in the forward call ([bitsandbytes/autograd/_functions.py, L152–L162](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/autograd/_functions.py#L152-L162)).

## 3. Construct the outlier set for this particular input

**Main body.** Equation (8) and its preceding definition ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5)) select an entire feature dimension if any input along it has magnitude larger than $\alpha$.

The CUDA call reaches `MatMul8bitLt` ([bitsandbytes/autograd/_functions.py, L396–L411](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/autograd/_functions.py#L396-L411)). It flattens a three-dimensional tensor to $[\mathrm{batch}\times\mathrm{tokens},h]$. A weight-gradient request uses double quantization. The traced inference path only needs the row-wise representation ([bitsandbytes/autograd/_functions.py, L132–L148](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/autograd/_functions.py#L132-L148)).

[bitsandbytes/backends/cuda/ops.py, L238–L246](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L238-L246) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    if threshold > 0.0:
        # TODO we could improve perf of this
        outliers = A.abs() >= threshold

        if outliers.any():
            outlier_cols = torch.argwhere(outliers.any(dim=0)).view(-1)
        else:
            # Needed for torch.compile support.
            outlier_cols = torch.empty(0, device=A.device, dtype=torch.int64)
```

Two details affect which values cross the boundary. The implementation uses **greater than or equal**, so both $+6$ and $-6$ qualify at the reported threshold. It also takes the union over the flattened rows. A single token in one sequence can move the same feature of every other sequence in that call into the correction. The selection is recomputed for the next call.

The registered CUDA operator allocates FP32 statistics and INT8 codes. It passes the original contiguous FP16 input and the threshold to a kernel with one thread block per row ([bitsandbytes/backends/cuda/ops.py, L221–L235](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L221-L235), [bitsandbytes/backends/cuda/ops.py, L248–L257](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L248-L257), [csrc/pythonInterface.cpp, L582–L586](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/pythonInterface.cpp#L582-L586), [csrc/ops.cu, L510–L519](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/ops.cu#L510-L519)). The native reduction tests **individual values**.

[csrc/kernels.cu, L1348–L1352](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu#L1348-L1352) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```cuda
        if constexpr (SPARSE_DECOMP) {
            row_local_absmax = fmaxf(row_local_absmax, absval < T(threshold) ? absval : row_local_absmax);
        } else {
            row_local_absmax = fmaxf(row_local_absmax, absval);
        }
```

Only entries strictly below the threshold can contribute to that row's maximum. After the reduction the kernel uses $127/a_i$ for a nonzero row maximum $a_i$, with nearest-integer rounding. It writes zero at each threshold crossing ([csrc/kernels.cu, L1355–L1375](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu#L1355-L1375)).

[bitsandbytes/backends/cuda/ops.py, L259–L264](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L259-L264) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    # Zero out values from outlier columns across all rows.
    # The kernel will handle this for outliers themselves, so we can optimize for rows=1.
    if rows > 1 and outlier_cols is not None:
        out_row[:, outlier_cols] = 0

    return out_row, row_stats, outlier_cols
```

For multiple rows the wrapper then removes every selected column from the integer product. It does not recompute the row maxima after this second mask.

**Independent check.** For the two rows $(6,1,0,0)$ and $(5,0.25,0,0)$ at threshold six, feature zero is selected. The kernel's maxima are 1 and 5. The second row's 0.25 receives code $\mathrm{round}(127\times0.25/5)=6$, even though its 5 is subsequently zeroed in the integer array. Removing the whole column before fitting scales would give 0.25 code 127. The order of the two masks can therefore change the regular product as well as the correction.

## 4. Trace the regular product through the CUDA dispatch

**Main body.** Equations (6)–(7) ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=4)) use INT32 accumulation and rescale each output by the inverse of the corresponding two quantization multipliers. The zeropoint expansion in Eqs. (4)–(5) describes an alternative. This path uses symmetric codes.

The package imports the default operator implementations and registers CUDA kernels when available ([bitsandbytes/__init__.py, L12–L20](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/__init__.py#L12-L20), [bitsandbytes/__init__.py, L35–L36](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/__init__.py#L35-L36)). With a positive threshold the forward call supplies the original activations, the INT8 activations and weights, their statistics, the selected indices and the bias.

[bitsandbytes/autograd/_functions.py, L165–L177](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/autograd/_functions.py#L165-L177) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
        if state.threshold > 0.0:
            state.idx = outlier_cols

            # Mixed Int8 Matmul + Dequant + Bias
            output, subA = torch.ops.bitsandbytes.int8_mixed_scaled_mm(
                A,
                CA,
                state.CB,
                SCA,
                state.SCB,
                outlier_cols,
                bias,
            )
```

The default mixed operator calls the scaled multiplication for the full matrix shapes, including the zeroed activation columns ([bitsandbytes/backends/default/ops.py, L89–L100](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/default/ops.py#L89-L100)). With a zero threshold the forward call goes directly to the scaled operation ([bitsandbytes/autograd/_functions.py, L179–L184](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/autograd/_functions.py#L179-L184)).

[bitsandbytes/backends/default/ops.py, L112–L119](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/default/ops.py#L112-L119) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    out_i32 = torch.ops.bitsandbytes.int8_linear_matmul.default(A, B)
    return torch.ops.bitsandbytes.int8_mm_dequant.default(
        out_i32,
        row_stats,
        col_stats,
        dtype=dtype or torch.float16,
        bias=bias,
    )
```

The backend forms $C_A C_B^\top$ with one INT32 result per token and output feature. The CUDA wrapper swaps the argument names for the column-major library call and checks shapes and dtypes ([bitsandbytes/backends/cuda/ops.py, L79–L122](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L79-L122)). Its native entry selects the 32-bit result variant ([csrc/pythonInterface.cpp, L231–L235](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/pythonInterface.cpp#L231-L235), [csrc/pythonInterface.cpp, L555–L559](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/pythonInterface.cpp#L555-L559)).

[csrc/ops.cu, L373–L380](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/ops.cu#L373-L380) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```cuda
    has_error |= checkBlasLtStatus(bnb_blasLtLayoutCreate(&aDesc, BNB_R_8I, m, k, lda));
    has_error |= checkBlasLtStatus(bnb_blasLtLayoutCreate(&bDesc, BNB_R_8I, m, n, ldb));
    has_error |= checkBlasLtStatus(bnb_blasLtLayoutCreate(&cDesc, outType, k, n, ldc));

    // Default layout order is col major

    has_error |= checkBlasLtStatus(bnb_blasLtMatmulDescCreate(&matmulDesc, BNB_BLASLT_COMPUTE_32I, scaleType));
    has_error |= checkBlasLtStatus(bnb_blasLtMatmulDescSetAttr(matmulDesc, BNB_BLASLT_DESC_TRANSA, &opT, sizeof(opT)));
```

The non-HIP branch calls the library with integer $\alpha=1$ and $\beta=0$ ([csrc/ops.cu, L451–L457](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/ops.cu#L451-L457)). There are limits on which shapes reach this route.

[bitsandbytes/backends/cuda/ops.py, L128–L130](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L128-L130) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    if lda % 4 != 0:
        result = torch.matmul(B.float(), A.float().t()).to(torch.int32)
        return out.copy_(result)
```

When the shared feature width is not divisible by four, the wrapper multiplies floating-point copies of the integer **codes** and casts the result to INT32. A backend status of 100 also selects a floating fallback. Other failures raise an exception ([bitsandbytes/backends/cuda/ops.py, L132–L170](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L132-L170)). An INT32 output dtype alone does not identify the arithmetic used.

The dequantization wrapper requires FP32 statistics, allocates an FP16 result and passes an FP16 bias to the native kernel when available ([bitsandbytes/backends/cuda/ops.py, L173–L218](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/cuda/ops.py#L173-L218), [csrc/pythonInterface.cpp, L576–L580](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/pythonInterface.cpp#L576-L580)). The kernel loads the activation statistic by row and the weight statistic by output column ([csrc/kernels.cu, L1412–L1420](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu#L1412-L1420)).

[csrc/kernels.cu, L1428–L1432](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu#L1428-L1432) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```cuda
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        local_output[j] = __float2half(
            fmaf(local_values[j] * local_rowStats[j] * local_colStats[j], MM_DEQUANT_CONST, local_biasValue[j])
        );
    }
```

The constant is approximately $1/127^2$ ([csrc/kernels.cu, L1385–L1385](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu#L1385-L1385)). Before the correction the output at $(i,j)$ is therefore approximately $(C_A C_B^\top)_{ij}\,a_i b_j/127^2+\mathrm{bias}_j$. This implements the outer-product rescaling in Eq. (7) without constructing a dense scale matrix.

## 5. Identify the weight values in the floating-point correction

**Main body.** The first sum of Eq. (8) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5)) uses $X_{{\rm f16},O}W_{{\rm f16},O}$ for selected features. Figure 2 ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=3)) depicts the separation of the original weights and features.

[bitsandbytes/backends/default/ops.py, L76–L85](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/default/ops.py#L76-L85) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    if outlier_cols is not None and outlier_cols.numel():
        # Extract the inputs with outliers in original precision
        subA = A[:, outlier_cols].contiguous()

        # Dequantize the corresponding weight columns
        subB = (
            torch.ops.bitsandbytes.int8_vectorwise_dequant.default(CB[:, outlier_cols].contiguous(), SCB)
            .to(A.dtype)
            .t()
        )
```

The activation slice comes from the original input `A`. The weight slice comes from **already quantized** `CB`. The dequantizer multiplies these codes by each output's stored maximum and approximately $1/127$ ([bitsandbytes/_ops.py, L117–L121](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/_ops.py#L117-L121)). It casts the result to the activation dtype and transposes it. The operator signature receives no original floating-point weight matrix ([bitsandbytes/backends/default/ops.py, L64–L73](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/default/ops.py#L64-L73)). Retaining a master weight elsewhere does not supply its original values to this mixed operator.

[bitsandbytes/backends/default/ops.py, L94–L100](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/backends/default/ops.py#L94-L100) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
    output = torch.ops.bitsandbytes.int8_scaled_mm.default(CA, CB, SCA, SCB, bias=bias, dtype=A.dtype)

    if subB is not None:
        # Add the outlier columns back to the output
        output = output.addmm(subA, subB)

    return output, subA
```

The correction restores the selected activation columns once, including small entries from rows that did not trigger the threshold. When there are no selected columns the scaled product alone is returned. The caller restores the batch and sequence dimensions ([bitsandbytes/autograd/_functions.py, L201–L206](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/autograd/_functions.py#L201-L206)).

**Independent check.** Take the first example row $(6,1,0,0)$ and a single output weight row $(1/256,1,0,0)$ without bias. Its maximum is one, so the first weight rounds to code $\mathrm{round}(127/256)=0$. The paper's original FP16 outlier product contributes $6/256=0.0234375$. The released correction contributes zero for that feature. Both routes use floating-point arithmetic for the selected product, but dequantization cannot restore a weight that rounded to zero.

## 6. Check storage, reload and what the benchmark measures

**Main body.** Sections 3 and 3.2 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5)) discuss memory savings and the extra outlier computation. Section 3.3 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/c3ba4962c05c49636d4c6206a97e9c8a-Paper-Conference.pdf#page=5)) describes the language modeling and zero-shot setups.

For the frozen-weight path the ordinary state dictionary contains the INT8 weight and optional bias. The custom save routine adds the maxima and a format tag whether the maxima still live on the parameter or have moved to the multiplication state.

[bitsandbytes/nn/modules.py, L1111–L1117](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L1111-L1117) · commit `43bbf8bdef94f0120dba1a7180fd4baa9e077f04`

```python
        if not self.state.has_fp16_weights:
            if param_from_weight is not None:
                destination[key_name] = param_from_weight if keep_vars else param_from_weight.detach()
                destination[format_name] = torch.tensor(0, dtype=torch.uint8)
            elif param_from_state is not None:
                destination[key_name] = param_from_state if keep_vars else param_from_state.detach()
                destination[format_name] = torch.tensor(0, dtype=torch.uint8)
```

Ignoring serialization, bias and working memory, an $o\times h$ matrix therefore needs $oh+4o$ bytes for codes and FP32 maxima. At $h=4,096$ this is about 50.05% of the FP16 matrix payload. The selected activations and reconstructed weight columns are temporary. Whole-model memory also includes the other modules and runtime buffers.

The load hook accepts row format ([bitsandbytes/nn/modules.py, L812–L830](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L812-L830)). For an already quantized state dictionary, the receiving module must have scale storage before `SCB` can be copied. The loader raises if it is absent ([bitsandbytes/nn/modules.py, L1138–L1157](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/bitsandbytes/nn/modules.py#L1138-L1157)). The serialization tests cover both sides of the first forward pass, loading before or after device transfer, and comparing outputs and input gradients ([tests/test_linear8bitlt.py, L69–L76](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/tests/test_linear8bitlt.py#L69-L76), [tests/test_linear8bitlt.py, L107–L121](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/tests/test_linear8bitlt.py#L107-L121), [tests/test_linear8bitlt.py, L136–L172](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/tests/test_linear8bitlt.py#L136-L172)). The threshold remains a constructor setting in this state-dictionary workflow.

The paper measures C4 perplexity and OPT zero-shot accuracy. The pinned benchmark instead repeats one prompt eight times, warms up generation and profiles a one-token call ([benchmarking/int8/int8_benchmark.py, L13–L18](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/benchmarking/int8/int8_benchmark.py#L13-L18), [benchmarking/int8/int8_benchmark.py, L33–L45](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/benchmarking/int8/int8_benchmark.py#L33-L45)). Its timed loop adds the length of only the first returned sequence for each call, including prompt tokens for this decoder-only model ([benchmarking/int8/int8_benchmark.py, L58–L68](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/benchmarking/int8/int8_benchmark.py#L58-L68)). That counter cannot be interpreted as the total number of newly generated tokens across the batch.

**Verification limits.** The CUDA dispatch, saved fields, test assertions and literal excerpts were checked against the pinned code. The two numerical examples and storage calculation are independent arithmetic. No downloaded code, model, kernel, test or generation benchmark was run. The external Transformers integration and the implementation used for the original 2022 measurements were not independently verified.
