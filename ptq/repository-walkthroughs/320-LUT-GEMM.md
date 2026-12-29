# 320 · LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models

[ICLR 2024 manuscript](https://openreview.net/pdf?id=gLARhFLE0F) · [Local manuscript text](https://openreview.net/pdf?id=gLARhFLE0F) · [naver-aics/lut-gemm at `647d49fcf0b054b6dafee04b5ce1c8c2adb047e5`](https://github.com/naver-aics/lut-gemm/tree/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5)

## Identify the operation the example actually calls

[Section 3.1, Eq. 1, p. 4](https://openreview.net/pdf?id=gLARhFLE0F#page=4) starts with repeated sign patterns in binary weight rows. Given an activation vector $x$, several output channels can reuse a partial sum such as $x_1+x_2-x_3$. LUT-GEMM stores every signed sum for a short segment of $x$ and uses packed weights as indices. The table depends on the current input. The model stores signs and coefficients across calls.

The build command at [README.md L16–26](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/README.md#L16-L26) targets CUDA architecture 80. The test executable includes the FP16 column-wise translation unit ([tests/CMakeLists.txt L19–29](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/CMakeLists.txt#L19-L29)). The constant in that file gives the actual feature width.

[tests/opt/fp16/int3_col_wise_matmul_fp16.cu L292–297](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L292-L297)

```cuda
const int H = 7168;
TEST(int3_col_wise_matmul_fp16, layer_175b){
    double total_error = 0;
    int e_cnt = 0;

    { auto t = std::make_shared<int3_col_wise_matmul_fp16<1, H*4, H, 3, 128>>(); total_error += t->run(true, true, true); e_cnt++; }
```

The three-bit instance also appears at [tests/opt/fp16/int3_col_wise_matmul_fp16.cu L312–313](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L312-L313). Its input is one row of width $K=7{,}168$, its output has $N=28{,}672$ coordinates and each group covers 128 input features. The kernel later calls the output dimension `M`. The host's template parameter `M` is the number of input rows. Keeping the two uses separate explains why this is a matrix–vector path.

## Map a group of weights to packed signs and an offset

[Section 3.3, Eq. 3, p. 6](https://openreview.net/pdf?id=gLARhFLE0F#page=6) extends binary coding with an offset. With $g$ denoting the group of coordinate $k$ and $m$ denoting an output, the decoded weight is

$$
w_{km}=z_{gm}+\sum_{b=0}^{q-1}\alpha_{gbm}(2u_{kbm}-1),\qquad u_{kbm}\in\{0,1\}.
$$

A freely chosen coefficient per plane permits nonuniform spacing. For a uniform grid $d+s\sum_b2^bu_b$, substitution gives $\alpha_b=s2^b/2$ and $z=d+s(2^q-1)/2$. That identity is a representation choice. The example draws its own coefficients and offsets ([tests/opt/fp16/int3_col_wise_matmul_fp16.cu L191–198](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L191-L198)) and supplies a dense expansion helper at [tests/opt/fp16/int3_col_wise_matmul_fp16.cu L235–243](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L235-L243). It does not fit them to a pretrained weight.

[tests/opt/fp16/int3_col_wise_matmul_fp16.cu L32–36](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L32-L36)

```cuda
    static const int num_groups = K/A_GROUP_SIZE;
    float     qW[K   ][NUM_BITS][N]; // (-1, 1) 
    uint32_t  bW[K/32][NUM_BITS][N]; // bit packed
    float     alpha[num_groups][NUM_BITS][N];
    float    q_bias[num_groups][N];
```

[tests/opt/fp16/int3_col_wise_matmul_fp16.cu L203–211](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L203-L211)

```cuda
                for(int k=0;k<K;k+=32){  //32 단위
                    uint32_t s=0;
                    for(int t=0;t<32;t++){
                        if(rand_bool()){
                                s |= 1<<t;
                                qW[k + t][b][n] = +1;
                        } else  qW[k + t][b][n] = -1;
                    }
                    bW[k/32][b][n] = s;
```

A set bit contributes a positive sign. Consecutive output columns occupy consecutive words for a fixed input chunk and plane. The host fills 32 input positions per word. Three planes therefore need three words per output per 32 inputs. The separate integer comparison path at [tests/opt/fp16/int3_col_wise_matmul_fp16.cu L217–223](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L217-L223) uses a different buffer.

## Resolve the bias branch and the tile dimensions

The test passes the column-wise layout flag and a non-null bias pointer. The dense expansion and the numerical comparison are commented out in the default harness.

[tests/opt/fp16/int3_col_wise_matmul_fp16.cu L64–74](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L64-L74)

```cuda
        makeRandomWeight();
        makeRandomWeight_int3();
        makeRandomAlpha();
        //dequantizeFrom_qW();
        copy_cpuToCuda();

        nqW.parsing((uint32_t*)bW, (float*)alpha, K, N, NUM_BITS, false, num_groups, (float*)q_bias);
        cudaDeviceSynchronize();

        //double meanError = checkErr();
        double meanError = 0;
```

The parser maps columns to output coordinates, rounds offsets and coefficients to half precision and copies the packed words ([lutGEMM/src/nQWeight_fp16.cu L60–90](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/nQWeight_fp16.cu#L60-L90)). Its stored `group_size` is computed before assigning the incoming dimensions. The active launcher independently derives the group length from the updated dimensions ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L120–126](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L120-L126)), which matters when comparing it with another consumer of the structure.

The test forwards the input before the weight object ([tests/opt/fp16/int3_col_wise_matmul_fp16.cu L77–80](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L77-L80), [tests/opt/fp16/int3_col_wise_matmul_fp16.cu L120–130](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/tests/opt/fp16/int3_col_wise_matmul_fp16.cu#L120-L130)), selecting this overload.

[lutGEMM/src/kernels.cu L64–71](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/kernels.cu#L64-L71)

```cuda
void matmul(void* output, void* input, nQWeight_fp16 &nqW, int m, int algo){
    if(m==1){
        cudaMemset(output, 0, sizeof(__half) * nqW.mSize);
        if(nqW.q_bias == nullptr)  kernel::nqmv((__half*)output, nqW, (__half*)input, algo);
        else                       kernel::nqmv_bias((__half*)output, nqW, (__half*)input, algo);
    } 
    else     matmul_useCublas((__half*)output, (__half*)input, nqW, m);
}
```

The public entry point clears the output on each one-row call. The supplied offset selects `nqmv_bias`. The other argument order implements the same one-vector distinction ([lutGEMM/src/kernels.cu L56–63](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/kernels.cu#L56-L63)). Larger matrices go through a dense dequantization and cuBLAS call ([lutGEMM/src/kernels.cu L73–79](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/kernels.cu#L73-L79), [lutGEMM/src/nQWeight_fp16.cu L93–98](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/nQWeight_fp16.cu#L93-L98)). The GPU dequantizer calls shown at [lutGEMM/src/nQWeight_fp16.cu L29–35](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/nQWeight_fp16.cu#L29-L35) omit the bias pointer. The single-vector derivation therefore gives no guarantee of equivalent biased outputs for that fallback.

[lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L143–150](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L143-L150)

```cpp
inline void nqmv_bias(__half *output, nQWeight_fp16 &nqW, __half *input, int algo){
    int k_tile_idx   =     0;
    int m_tile_size  =  2048;
    int num_thraeds  =   256;
    void  (*func)(__half *output, nQWeight_fp16 &nqW, 
        __half *input, int num_thraeds, int m_tile_size) = _get_excute_nqmv_bias(num_thraeds, nqW.nb, k_tile_idx);
    func(output, nqW, input, num_thraeds, m_tile_size);
}
```

Index zero selects a width of 32 ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L129–140](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L129-L140)). With 2,048 outputs per block and 256 threads this gives a $14\times224$ grid for the example. [Figure 2 and §3.2, p. 5](https://openreview.net/pdf?id=gLARhFLE0F#page=5) illustrate four tables of width eight per block and discuss increasing the output dimension to 2,048 for reuse. The bias-free sibling instead selects index one, width 64 ([lutGEMM/src/cuda/kernels/mv_fp16.hpp L107–127](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16.hpp#L107-L127)). Its launch parameters should be read separately.

## Build the four shared tables

For one eight-value segment define $T[j]=\sum_{i=0}^7(2((j\mathbin{\gg}i)\mathbin{\&}1)-1)x_i$. In particular $T[0]=-\sum_i x_i$ and $T[255]=\sum_i x_i$. Every block allocates four times 256 half values, or 2,048 bytes of shared table storage.

[lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L27–33](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L27-L33)

```cpp
    __shared__ __half lut[K_TILE_SIZE/8][256];
    const int lut_x_size = blockDim.x / (K_TILE_SIZE/8);
 
    int lut_y = threadIdx.x/lut_x_size;
    int lut_x = threadIdx.x%lut_x_size;

    __half *_inp = &input[blockIdx.y * K_TILE_SIZE + lut_y * 8];
```

Each group of 64 threads owns one input segment. The low six index bits vary across the group, while the initial high two bits are zero.

[lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L35–44](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L35-L44)

```cpp
    __half base =    + __float2half((2 * ((lut_x>>0) & 1) - 1)) * _inp[0]
                     + __float2half((2 * ((lut_x>>1) & 1) - 1)) * _inp[1]
                     + __float2half((2 * ((lut_x>>2) & 1) - 1)) * _inp[2]
                     + __float2half((2 * ((lut_x>>3) & 1) - 1)) * _inp[3]
                     + __float2half((2 * ((lut_x>>4) & 1) - 1)) * _inp[4]
                     + __float2half((2 * ((lut_x>>5) & 1) - 1)) * _inp[5]
                     + __float2half((2 * ((lut_x>>6) & 1) - 1)) * _inp[6]
                     + __float2half((2 * ((lut_x>>7) & 1) - 1)) * _inp[7] ;
             
    lut[lut_y][lut_x] = base;
```

The branch table at [lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L46–53](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L46-L53) starts the recurrence at $s=6$. Toggling bit $s$ from zero to one changes $-x_s$ to $+x_s$. Adding $2x_s$ therefore fills the next range of entries.

[lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L55–61](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L55-L61)

```cpp
    for(;s<8;s++){
        __half iValue =  __float2half(2)*_inp[s];
        for (int i = (1 << s); i < (1 << (s + 1)); i += lut_x_size) {
            lut[lut_y][i + lut_x] =  lut[lut_y][i +  lut_x - (1 << s)] + iValue;
        }
    }
    __syncthreads();
```

The first pass fills indices 64 through 127. The second fills 128 through 255. Each lane reads its own earlier entries until the final block barrier allows all lanes to read the table. The signed-sum identity is exact over real numbers. Building a half value by successive additions can round differently from forming a fresh dot product.

## Apply the offset and look up each bit plane

A thread owns two adjacent outputs and advances by twice the block size. The block's starting input position determines both its word address and its group ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L63–72](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L63-L72)). Four consecutive 32-wide tiles use the same group parameters in this configuration.

[lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L75–83](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L75-L83)

```cpp
            __half   reg_a0 = q_bias[group_idx*M + m + 0];
            __half   reg_a1 = q_bias[group_idx*M + m + 1];
            __half   reg_t_o0 = 0;
            __half   reg_t_o1 = 0;
            for(int kt=0;kt < K_TILE_SIZE/32;kt++){
                reg_t_o0 +=  + lut[kt*4 + 0][255];
                reg_t_o0 +=  + lut[kt*4 + 1][255];
                reg_t_o0 +=  + lut[kt*4 + 2][255];
                reg_t_o0 +=  + lut[kt*4 + 3][255]; 
```

Index 255 supplies the all-positive sum, so the offset contributes $z_{gm}\sum_{k\in\mathrm{tile}}x_k$. This is a weight offset scaled by the activation sum. An ordinary output bias would be added once independently of $x$. The second output uses the same four entries and its own multiplier ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L85–92](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L85-L92)).

[lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L98–105](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L98-L105)

```cpp
            __half   reg_a0 = alpha[group_idx * NUM_BITS * M + b * M + m + 0];
            __half   reg_a1 = alpha[group_idx * NUM_BITS * M + b * M + m + 1];
            for(int kt=0;kt < K_TILE_SIZE/32;kt++){
                uint32_t reg_w = bW[kt * NUM_BITS * M + b * M + m]; 
                int reg_w0 = (reg_w >> 8 * 0) & 255;        reg_t_o0 +=  + lut[kt*4 + 0][reg_w0];
                int reg_w1 = (reg_w >> 8 * 1) & 255;        reg_t_o0 +=  + lut[kt*4 + 1][reg_w1];
                int reg_w2 = (reg_w >> 8 * 2) & 255;        reg_t_o0 +=  + lut[kt*4 + 2][reg_w2];
                int reg_w3 = (reg_w >> 8 * 3) & 255;        reg_t_o0 +=  + lut[kt*4 + 3][reg_w3]; 
```

The first byte selects signs for positions 0 through 7 and the last byte for 24 through 31. A word containing the low byte 5 selects $+x_0-x_1+x_2-x_3-\cdots-x_7$ in the first table. The next output reads a different word at the same plane ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L107–111](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L107-L111)). As in [Eq. 2, p. 5](https://openreview.net/pdf?id=gLARhFLE0F#page=5), table construction is shared across planes and outputs, whereas the number of lookups grows with $q$.

[lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L113–116](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L113-L116)

```cpp
            reg_o0 += reg_a0 * reg_t_o0;
            reg_o1 += reg_a1 * reg_t_o1;
        }
        atomicAdd((half2*)&output[m], __halves2half2(reg_o0, reg_o1));
```

The two half accumulators combine the offset with the scaled plane sums. Blocks at different input positions add their contributions to the same output pair. Atomic addition requires an initial value, supplied by the wrapper's zero fill. The exact order of the half additions across blocks is unspecified.

## Account for metadata and boundary assumptions

[Section 3.4, Eq. 4, p. 6](https://openreview.net/pdf?id=gLARhFLE0F#page=6) separates sign storage from the cost of group scales. For the biased branch, [lutGEMM/src/nQWeight_fp16.cu L78–90](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/nQWeight_fp16.cu#L78-L90) allocates one additional half per output and group. A group of 128 three-bit weights uses 384 sign bits, 48 coefficient bits and 16 offset bits. This gives 3.5 bits per weight before any allocation overhead. Removing the offset gives 3.375.

The grid rounds each dimension up ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L120–126](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L120-L126)). Input reads assume complete tiles ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L33–42](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L33-L42)), the group index is shared across a tile ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L68–69](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L68-L69)), and the loop checks the first member of the output pair while reading both ([lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp L63–76](https://github.com/naver-aics/lut-gemm/blob/647d49fcf0b054b6dafee04b5ce1c8c2adb047e5/lutGEMM/src/cuda/kernels/mv_fp16_bias.hpp#L63-L76)). The example satisfies all three conditions. A general caller needs compatible padding or separate tail handling if the input width, group boundaries or last output pair violate them.
