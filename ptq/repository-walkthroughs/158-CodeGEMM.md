# 158 · CodeGEMM: A Codebook-Centric Approach to Efficient GEMM in Quantized LLMs

[NeurIPS 2025 manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf) · [naver-aics/codegemm at `8e9f34f5bec121793b3d19178470f3f036ac6702`](https://github.com/naver-aics/codegemm/tree/8e9f34f5bec121793b3d19178470f3f036ac6702)

When two output rows use the same codeword at the same input position, the dot product with the current input is identical. CodeGEMM tabulates that scalar before looking up either row. The table depends on the input, whereas the learned codebooks, packed indices and scales survive between calls. The distinction explains both the storage layout and the narrow scope of the optimized kernel in this release.

## 1. Fix the representation and calibration split

**Main body.** [§2, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=4) distinguishes bits for codes, codebooks and normalization. [§3, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=5) reorganizes the multiplication. To identify the weight layout, the following trace starts at the post-training recipe for Llama-3.1-8B-Instruct and follows its conversion command. Separate PV-Tuning examples begin later ([README.md L125–140](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/README.md#L125-L140)).

[README.md L60–66](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/README.md#L60-L66)

```bash
VAL_SIZE=256
NUM_CALIBRATION_SEQUENCES=2048
SEQLEN=8192
NUM_CODEBOOKS=2
IN_GROUP_SIZE=8
SCALE_GROUP_SIZE=128
SAVE_PATH=./quantized/$MODEL_PATH-m$NUM_CODEBOOKS-b8-v$IN_GROUP_SIZE-g$SCALE_GROUP_SIZE-$NUM_CALIBRATION_SEQUENCES-$SEQLEN
```

[README.md L70–78](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/README.md#L70-L78)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_quant.py $MODEL_PATH pajama \
    --cache_dir $CACHE_DIR \
    --nsamples=$NUM_CALIBRATION_SEQUENCES \
    --model_seqlen=$SEQLEN \
    --val_size=$VAL_SIZE \
    --num_codebooks=$NUM_CODEBOOKS \
    --nbits_per_codebook=8 \
    --in_group_size=$IN_GROUP_SIZE \
    --scale_group_size=$SCALE_GROUP_SIZE \
```

With the full requested data count the random split leaves 1,792 sequences for fitting and 256 for validation ([run_quant.py L42–60](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L42-L60)). Each sequence has length 8,192. The model has one output row per quantization group by default. The recipe indexes two tables, each with 256 vectors of length eight. One FP16 scale covers 128 consecutive input weights in one output row, spanning 16 vector positions.

[codegemm/quantization/aq.py L87–91](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq.py#L87-L91)

```python
            weight_groupwise = reference_weight.reshape(
                self.out_features // out_group_size, out_group_size, self.in_features // self.scale_group_size, self.scale_group_size
            ).swapaxes(
                1, 2
            )  # [num_out_groups, num_scale_groups, out_group_size, scale_group_size]
```

[codegemm/quantization/aq.py L98–105](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq.py#L98-L105)

```python
            # (gunho) scale_group_size
            scales = weight_groupwise.norm(dim=(2, 3), keepdim=True) + self.EPS
            # shape [num_out_groups, num_scale_groups, 1, 1]

            self.scales_are_lossless = scale_nbits == 0 or scale_nbits >= 16 or (2**scale_nbits >= scales.shape[1])
            if self.scales_are_lossless or self.straight_through_gradient:
                # ^-- this checks if scales can be preserved losslessly
                self.scales = nn.Parameter(scales, requires_grad=True)
```

The `scale_nbits` default of zero has help text that suggests one scale per row ([run_quant.py L697–720](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L697-L720)). The active calculation instead forms a norm plus epsilon per 128-weight group and keeps those scales trainable. It divides by them before initializing the codebooks ([codegemm/quantization/aq.py L111–128](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq.py#L111-L128)). The preceding alternative calculation is inside a string literal ([codegemm/quantization/aq.py L93–97](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq.py#L93-L97)). The difference is visible again in the shape of the inference buffer.

## 2. Separate what is fitted from what is looked up

Input hooks accumulate second moments for the selected projections. When using the four devices in the example, the engine merges these statistics with weights proportional to sample counts ([run_quant.py L235–268](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L235-L268), [run_quant.py L484–493](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L484-L493), [run_quant.py L524–530](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L524-L530), [codegemm/quantization/aq_engine.py L34–44](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq_engine.py#L34-L44)). The projection criterion for $M$ output rows and a weight error matrix $E$ is $\operatorname{tr}(E H E^\top)/M$.

[codegemm/quantization/aq_engine.py L133–134](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq_engine.py#L133-L134)

```python
        delta_weight = (quantized_weight - reference_weight).to(self.XTX.dtype)
        return (delta_weight @ self.XTX).flatten() @ delta_weight.flatten() / self.quantized_weight.out_features
```

The optimizer updates continuous parameters by differentiation, then the beam search revisits discrete codes using that same input statistic ([codegemm/quantization/aq_engine.py L91–107](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq_engine.py#L91-L107), [codegemm/quantization/aq_engine.py L169–189](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/quantization/aq_engine.py#L169-L189)). The driver also supplies block inputs and target outputs for groupwise fine-tuning ([run_quant.py L297–308](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L297-L308)). The command enables resumption, so an existing numbered layer file can bypass a fresh fit ([README.md L79–91](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/README.md#L79-L91), [run_quant.py L212–219](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L212-L219)). Newly fitted layers and the run arguments are written separately ([run_quant.py L313–317](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L313-L317), [run_quant.py L361–361](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_quant.py#L361-L361)).

For input position $j$ measured in eight-weight vectors and output row $m$, the decoded segment is

$$
\widehat W_{m,8j:8j+8}=\alpha_{\lfloor j/16\rfloor,m}
\big(C_{0,q_{0jm}}+C_{1,q_{1jm}}\big).
$$

The two eight-bit codes cost two bits per scalar weight. Under FP16 storage the scales add $16/128=0.125$ bits per weight. The shared codebooks contain $2\cdot256\cdot8$ FP16 values, or 8,192 bytes per such projection. Their cost per weight still depends on the projection shape. These counts exclude biases and container overhead.

## 3. Convert an ordered quartet of codes into a word

[README.md L111–114](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/README.md#L111-L114)

```bash
python run_convert.py --model $MODEL_PATH \
    --in_path quantized/$SAVE_PATH \
    --out_path packed_hf/$SAVE_PATH \
    --save_safetensors --load_model --swap_in_place --cache_dir $CACHE_DIR
```

`--swap_in_place` selects the converter that loads the base model, replaces its modules and calls `save_pretrained` ([run_convert.py L166–184](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_convert.py#L166-L184)). It reads the run metadata and stores the group width, vector length and codebook parameters in the config ([run_convert.py L83–93](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_convert.py#L83-L93), [run_convert.py L208–224](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_convert.py#L208-L224)). The swapper opens each numbered file and skips missing ones with a warning ([codegemm/utils/swap_linear.py L110–125](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/utils/swap_linear.py#L110-L125)). An incomplete conversion directory is therefore worth checking before assuming every projection was converted.

[codegemm/utils/swap_linear.py L217–223](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/utils/swap_linear.py#L217-L223)

```python
                # Load quantized parameters
                temp = pack_int8_to_int32(codes.transpose(0,-1), msb_first=False)
                new_module.codes.data = temp.contiguous()
                new_module.codebooks.data = codebooks.squeeze(-2).contiguous()
                new_module.scales.data = scales.squeeze().transpose(0,-1).contiguous()
                if bias is not None:
                    new_module.bias.data = bias
```

The training tensor has shape $[M,K/8,2]$ for $K$ input features. Transposing the outer axes gives $[2,K/8,M]$. The helper requires a multiple of four positions, reshapes them into quartets and masks each integer down to eight bits ([codegemm/utils/swap_linear.py L280–295](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/utils/swap_linear.py#L280-L295)). The caller overrides the helper's default order.

[codegemm/utils/swap_linear.py L306–315](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/utils/swap_linear.py#L306-L315)

```python
    else:
        # LSB-first: [byte0, byte1, byte2, byte3] -> byte3<<24 | byte2<<16 | byte1<<8 | byte0
        packed = (
            data_uint8[..., 3, :].to(torch.int32) << 24 |
            data_uint8[..., 2, :].to(torch.int32) << 16 |
            data_uint8[..., 1, :].to(torch.int32) << 8 |
            data_uint8[..., 0, :].to(torch.int32)
        )
    
    return packed
```

For the sequence $(1,2,128,255)$ the bit pattern is `0xff800201`. The first position occupies the least significant byte. The same 32 bits can be stored as a negative signed int32. The CUDA reader treats them as unsigned before shifting. The resulting buffers are codes $[2,K/32,M]$, codebooks $[2,256,8]$ and scales $[K/128,M]$ ([codegemm/utils/swap_linear.py L204–215](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/utils/swap_linear.py#L204-L215), [codegemm/inference/codegemm_linear.py L42–69](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/codegemm_linear.py#L42-L69)). Neighboring output rows are adjacent in both the scale and code arrays.

## 4. Determine whether a call builds the table

The evaluation script loads the packed model through `CodeGEMMForCausalLM.from_quantized`. Its tokenizer line separately names Llama-3.2-3B-Instruct ([run_eval.py L140–144](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/run_eval.py#L140-L144)). The loader reads the saved config, creates the replacement modules and dispatches the checkpoint into them ([codegemm/inference/codegemm_causallm.py L109–141](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/codegemm_causallm.py#L109-L141), [codegemm/inference/codegemm_causallm.py L187–204](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/codegemm_causallm.py#L187-L204)).

[codegemm/inference/codegemm_linear.py L103–115](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/codegemm_linear.py#L103-L115)

```python
        if x.numel() // self.in_features == 1:
            self.output.zero_()
            codegemm_gemv(
                x, self.output,
                self.codes, self.scales, self.codebooks, self.group_size
            )
            out = self.output
        else:
            out = self._gemm(x)

        if self.bias is not None:
            out += self.bias
        return out
```

For $x$ shaped $[B,T,K]$ the test is $BT=1$. Even decoding one new token per request takes the other path when $B=2$. The single-token branch clears an output tensor allocated at construction ([codegemm/inference/codegemm_linear.py L79–79](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/codegemm_linear.py#L79-L79)). It returns that same tensor, so a caller holding a previous result across another call to the same module would need a copy. Bias, when present, is added after either product.

The custom operation declares mutation of its output ([codegemm/inference/plugin.py L7–16](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/plugin.py#L7-L16)). The extension requires three-dimensional tensors, unit batch and sequence axes, contiguous inputs and matching dtypes. The launch reads half-precision pointers ([codegemm/inference/custom_kernel/gemv.cu L54–60](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/gemv.cu#L54-L60), [codegemm/inference/custom_kernel/gemv.cu L76–96](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/gemv.cu#L76-L96)). A second restriction concerns the codebook family.

[codegemm/inference/custom_kernel/gemv.cu L103–117](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/gemv.cu#L103-L117)

```cuda
    TORCH_CHECK(codebook.dim() == 3, "codebook tensor must be 3-dimensional [num_codebook, 256, len_vector].");
    TORCH_CHECK(codebook.size(1) == 256, "codebook second dimension must be 256.");
    
    int num_codebook = codebook.size(0);
    int len_vector = codebook.size(2);

    // Dispatch to appropriate template instantiation based on num_codebook and len_vector
    if (num_codebook == 1 && len_vector == 4) {
        codegemm_gemv_templated<1, 4>(input, output, q_weight, alpha, codebook, group_size, stream);
    } else if (num_codebook == 2 && len_vector == 8) {
        codegemm_gemv_templated<2, 8>(input, output, q_weight, alpha, codebook, group_size, stream);
    } else {
        TORCH_CHECK(false, "Unsupported configuration: num_codebook=", num_codebook, ", len_vector=", len_vector, 
                    ". Supported configurations: (num_codebook=1, len_vector=4) and (num_codebook=2, len_vector=8).");
    }
```

Only one table of length-four vectors or two tables of length-eight vectors are dispatched, both with 256 entries. The general dot-product identity in [Eq. 2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=5) applies more widely than these compiled cases.

## 5. Build a Psumbook for one input tile

**Paper.** [Figure 3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=6) segments the input, fills a table of partial sums and indexes it with the weight codes. The extension launches 256 threads for each tile of up to 2,048 outputs and 32 input coordinates ([codegemm/inference/custom_kernel/gemv.cu L16–19](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/gemv.cu#L16-L19), [codegemm/inference/custom_kernel/gemv.cu L47–54](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/gemv.cu#L47-L54), [codegemm/inference/custom_kernel/codegemm.cu L25–38](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L25-L38)).

[codegemm/inference/custom_kernel/codegemm.cu L40–46](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L40-L46)

```cuda
    __shared__ __half lut[K_TILE_SIZE/len_vector][num_codebook][256];
    __half base[num_codebook] = {0.0f};
    const __half* _codebook[num_codebook];
    
    for (int i = 0; i < num_codebook; i++) {
        _codebook[i] = &codebook[threadIdx.x * len_vector + 256 * len_vector * i];
    }
```

[codegemm/inference/custom_kernel/codegemm.cu L48–59](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L48-L59)

```cuda
    for (int i = threadIdx.y; i < K_TILE_SIZE / len_vector; i++) {
        const __half* _inp = &input[blockIdx.y * K_TILE_SIZE + i * len_vector];
    
        for (int k = 0; k < num_codebook; k++) {
        for (int j = 0; j < len_vector; j++) {
            base[k] += (_codebook[k][j]) * _inp[j];
        }
        lut[i][k][threadIdx.x] = base[k];
        base[k] = 0.0f; // Reset for next iteration
        }
    }
    __syncthreads();
```

Each thread owns one centroid index. With two codebooks, a 32-wide input tile contains four eight-element segments. For local segment $i$, book $b$ and index $c$, the table stores $P_{ibc}=\langle x_i,C_{bc}\rangle$. The partial accumulator resets between entries. All threads synchronize before any output lookup. The table has $4\cdot2\cdot256=2048$ half values, or 4,096 bytes per thread block. For the other supported case it has $8\cdot1\cdot256$ entries. A second output tile creates its own copy, and changing the input requires new values.

## 6. Decode the bytes and combine the tiles

[codegemm/inference/custom_kernel/codegemm.cu L62–67](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L62-L67)

```cuda
    int m_start = blockIdx.x * M_TILE_SIZE + threadIdx.x * 2;
    int m_end = min((blockIdx.x + 1) * M_TILE_SIZE, M);
    int m_step = blockDim.x * 2;
    
    const uint32_t* base_addr = &q_weight[blockIdx.y * K_TILE_SIZE / 32 * 8 / len_vector * M];
    int group_idx = (blockIdx.y * K_TILE_SIZE) / group_size;
```

Each thread processes adjacent output pairs and advances by 512 outputs. The scale index is computed once from the start of the input tile. With group size 128 exactly four successive input tiles use the same scale group. This is why the placement of the scale outside the local sum is valid here.

[codegemm/inference/custom_kernel/codegemm.cu L76–84](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L76-L84)

```cuda
        for (int i = 0; i < K_TILE_SIZE/len_vector; i++) {
          const uint32_t* temp_base_addr = base_addr + m + M * (i/len_vector);
            for (int k = 0; k < num_codebook; k++) {
                uint32_t reg = *(temp_base_addr + M * K / 32 * 8 / len_vector * k);
                reg_o0 += lut[i][k][(reg >> (8 * (i % 4))) & 255];
    
                reg = *(temp_base_addr + M * K / 32 * 8 / len_vector * k + 1);
                reg_o1 += lut[i][k][(reg >> (8 * (i % 4))) & 255];
            }
```

[codegemm/inference/custom_kernel/codegemm.cu L87–90](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L87-L90)

```cuda
        reg_o0 *= reg_a0;
        reg_o1 *= reg_a1;
    
        atomicAdd((half2*)&output[m], __halves2half2((reg_o0), (reg_o1)));
```

The byte shift undoes the converter's ordering. Each output needs eight scalar lookups per input tile, four positions times two books. For example, contributions 3 and −1 from the two books at a single position with scale 0.5 contribute one to the output. This equals taking the dot product against the sum of the decoded vectors and scaling in exact arithmetic. Half-precision accumulation and atomic addition across tiles can round differently. Clearing the output before launching is necessary because tiles add to it.

The kernel accesses output `m+1` with no separate tail check and reads a full input tile ([codegemm/inference/custom_kernel/codegemm.cu L48–55](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L48-L55), [codegemm/inference/custom_kernel/codegemm.cu L69–75](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L69-L75)). The illustrated widths assume complete pairs and tiles. Codebook shape alone cannot certify a new projection shape.

## 7. Follow a batch of two

[codegemm/inference/codegemm_linear.py L87–95](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/codegemm_linear.py#L87-L95)

```python
        B, T, _ = x.shape
        weight = codegemm_dequant(
            self.codes, self.scales, self.codebooks, self.group_size
        )

        x_flat = x.reshape(-1, self.in_features)
        y_flat = torch.matmul(x_flat, weight)

        return y_flat.reshape(B, T, self.out_features)
```

Here the extension reconstructs the dense matrix. For the two-book case it stages centroid vectors, extracts both bytes at each position and obtains the scale from that position's input coordinate ([codegemm/inference/custom_kernel/codegemm.cu L118–151](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L118-L151)).

[codegemm/inference/custom_kernel/codegemm.cu L166–174](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L166-L174)

```cuda
      } else {
        half2* a0 = reinterpret_cast<half2*>(&sh_code0[8 * code0 + lane]);
        half2* a1 = reinterpret_cast<half2*>(&sh_code1[8 * code1 + lane]);
        half2 alpha2 = __half2half2(alpha_val);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          half2 sum = __hadd2(a0[j], a1[j]);
          reinterpret_cast<half2*>(&chunk)[j] = __hmul2(sum, alpha2);
        }
```

The reconstructed chunks are written by output row and returned transposed as $[K,M]$ ([codegemm/inference/custom_kernel/codegemm.cu L177–180](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/codegemm.cu#L177-L180), [codegemm/inference/custom_kernel/gemv.cu L183–199](https://github.com/naver-aics/codegemm/blob/8e9f34f5bec121793b3d19178470f3f036ac6702/codegemm/inference/custom_kernel/gemv.cu#L183-L199)). The flattened token matrix then goes through `torch.matmul`. The same packed checkpoint therefore supports two different computations. The table-reuse argument applies to the single-token route. The larger call materializes the decoded matrix for the product.
