# MicroMix | How do offline channel counts determine the mixed-precision GEMM?

**Wenyuan Liu et al.** *MicroMix: Efficient Mixed-Precision Quantization with Microscaling Formats for Large Language Models*, ICLR 2026. [Conference manuscript](https://openreview.net/pdf?id=P5OKoZdwlB#page=1) · [Local manuscript text](https://openreview.net/pdf?id=P5OKoZdwlB) · [Pinned source tree](https://github.com/lwy2020/MicroMix/tree/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce). The local checkout is `ptq/codebases/git-clones/lwy2020/MicroMix/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce`.

[§2.1, Eqs. (1)–(3), p. 3](https://openreview.net/pdf?id=P5OKoZdwlB#page=3) assigns a shared power-of-two scale to 32 neighboring values. A large value in one position can increase the rounding error on its neighbors. [§3.1, Eqs. (4)–(7), p. 4](https://openreview.net/pdf?id=P5OKoZdwlB#page=4) therefore groups similar activation channels, keeps most groups at four bits and gives larger channels six or eight bits. Sorting the same input coordinates in both operands preserves the unquantized dot product. The paper assigns the **same precision** to the corresponding weight and activation channels.

The pinned README directs readers to a separate `micromix` branch for the ICLR version ([README.md, L2–L6](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/README.md#L2-L6)). This comparison follows the assigned revision. It contains both a matched-precision weight kernel and a four-bit weight kernel. The model wrapper selects the latter.

## 1. Identify the two phases and their prerequisites

The documented calibration recipe asks for 32 samples, a length cap of 2,048 and a threshold multiplier of one ([README.md, L24–L28](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/README.md#L24-L28)).

[README.md, L26–L26](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/README.md#L26-L26)

```bash
python reorder_indices.py --model /PATH/TO/YOUR/MODEL/ --samples 32 --seqlen 2048 --act_sort_metric mean --lamda 1.0
```

[reorder_indices.py, L18–L23](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L18-L23)

```python
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, help="path of the hf model")
parser.add_argument("--samples", type=int, default=128)
parser.add_argument("--seqlen", type=int, default=2048)
parser.add_argument("--lamda", type=float, default=1.0)
args = parser.parse_args()
```

At this revision the parser has no `--act_sort_metric` option. The literal command encounters an argument error. Mean-based scoring is already present in the function body. The following trace uses the recognized settings from that command and treats the later model path as conditional on the needed artifacts.

The evaluation examples call `model/main.py` with `--do_quant` from the repository root ([test.sh, L3–L15](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/test.sh#L3-L15), [test.sh, L18–L29](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/test.sh#L18-L29)). The layer wrapper imports `mixedgemm` from `./mgemm/build/` ([model/qLinearLayer.py, L1–L6](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLinearLayer.py#L1-L6)). CMake sets architecture `120a` and links the reorder, GEMM and auxiliary CUDA sources into the extension ([mgemm/CMakeLists.txt, L49–L66](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/CMakeLists.txt#L49-L66)). The CUTLASS submodule is declared at [.gitmodules, L1–L3](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/.gitmodules#L1-L3) and pinned to [a1aaf23](https://github.com/NVIDIA/cutlass/tree/a1aaf2300a8fc3a8106a05436e1a2abad0930443). The presence of other precision combinations in the build does not establish which one the model runs.

## 2. Collect two different statistics from each linear input

The calibration model disables the cache and uses the checkpoint's automatic dtype. Input hooks attach to every `nn.Linear` below `model.model` and label each observation by module name plus `.input` ([reorder_indices.py, L25–L32](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L25-L32), [reorder_indices.py, L54–L61](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L54-L61), [reorder_indices.py, L71–L78](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L71-L78)). The script shuffles WikiText-2 training examples with seed zero, tokenizes each selected entry individually with truncation and skips empty inputs ([reorder_indices.py, L79–L89](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L79-L89)). A sample can therefore be much shorter than the length cap.

[reorder_indices.py, L41–L47](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L41-L47)

```python
    def stat_tensor(name, tensor):
        hidden_dim = tensor.shape[-1]
        tensor = tensor.view(-1, hidden_dim).float().detach().cpu().abs()
        comming_scales = torch.mean(tensor, dim=0).float()
        if name in act_scales:
            total_scales[name].append(tensor)
            act_scales[name] = torch.max(act_scales[name], comming_scales)
```

The first statistic determines **order**. [Eq. (9), p. 5](https://openreview.net/pdf?id=P5OKoZdwlB#page=5) averages absolute values over the token dimension. The release computes this mean for each hook invocation, then keeps the elementwise maximum across invocations. A channel that spikes in one short sample can therefore outrank a consistently elevated channel with a larger pooled-token mean. Sorting that vector ascending places large scores at the end ([reorder_indices.py, L49–L51](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L49-L51), [reorder_indices.py, L64–L69](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L64-L69), [reorder_indices.py, L98–L101](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L98-L101)).

The second statistic determines **how many** channels each format receives. It retains all absolute input rows on CPU and concatenates them. The thresholds vary by token through that row's maximum absolute value.

[reorder_indices.py, L103–L108](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L103-L108)

```python
        p4_threshold = value.max(dim=-1, keepdim=True)[0] * 448 / 6 / math.pow(2, 10) * args.lamda
        p6_threshold = value.max(dim=-1, keepdim=True)[0] * 448 / 28 / math.pow(2, 6) * args.lamda
        
        p4_ratio = (value < p4_threshold).sum() / value.numel()
        p6_ratio = (value < p6_threshold).sum() / value.numel() - p4_ratio
        p8_ratio = 1 - p4_ratio - p6_ratio
```

For row maximum `m` and multiplier one the cutoffs are `7m/96` and `m/4`. The constants use the three representable maxima 448, 28 and 6. In [Eqs. (4)–(7), p. 4](https://openreview.net/pdf?id=P5OKoZdwlB#page=4) the reference is the INT8 error bound. The code uses fixed multiples of the row maximum and never quantizes a reference INT8 tensor to measure that row's realized error. Its strict inequalities assign an exact threshold tie to the higher precision, unlike the inclusive upper endpoints of [Eq. (8), p. 5](https://openreview.net/pdf?id=P5OKoZdwlB#page=5). A zero row counts entirely toward the eight-bit fraction because both thresholds are zero.

## 3. Convert element fractions into contiguous channel ranges

Pooling the counts over every token and channel gives fractions, so longer samples contribute more here than shorter ones. These values specify the size of each range. They do not specify which channel goes where. The sorted score from the first statistic supplies the identities.

[reorder_indices.py, L109–L112](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L109-L112)

```python
        p6_num = math.ceil(in_features * p6_ratio / 128) * 128
        p8_num = math.ceil(in_features * p8_ratio / 128) * 128
        p4_num = in_features - p8_num - p6_num
        average_bits = 4 * p4_ratio + 6 * p6_ratio + 8 * p8_ratio
```

[Eq. (10), p. 5](https://openreview.net/pdf?id=P5OKoZdwlB#page=5) describes contiguous slices of the permuted input. The code rounds both higher-precision counts up to multiples of 128, each covering an integer number of 32-value scale blocks. The four-bit prefix absorbs both roundups. For an illustrative width 4,096 with fractions 10% and 2% for six and eight bits, the actual counts are 512 and 128, leaving 3,456 four-bit channels. The nominal mean is 4.28 bits. The aligned activation payload averages 4.375 before scales and layout padding. This discretization can undo a small change to the measured proportions.

The printed per-key average uses the fractional estimate. The global total weights the aligned counts by input width ([reorder_indices.py, L112–L123](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L112-L123)). Neither expression counts the output dimension of a weight matrix. The code has no check here for two independent roundups exceeding a layer's input width.

[reorder_indices.py, L149–L151](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L149-L151)

```python
    torch.save(reorder_index, f'./saved/{model_name}_reorder_index_wikitext2.pt')
    torch.save(p8_num, f'./saved/{model_name}_p8_num_wikitext2.pt')
    torch.save(p6_num, f'./saved/{model_name}_p6_num_wikitext2.pt')
```

Those three maps are the calibration outputs. The stored values are a permutation and two channel counts per projection. No packed model or activation-scale dictionary is saved in this step ([reorder_indices.py, L133–L154](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/reorder_indices.py#L133-L154)).

## 4. Account for smoothing before the model consumes the maps

The model script recognizes Llama, Qwen and Mixtral by path. The Llama route requests BF16 ([model/main.py, L21–L38](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/main.py#L21-L38), [model/main.py, L91–L107](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/main.py#L91-L107)). Enabling quantization introduces another dependency **before** loading the three files above.

[model/main.py, L109–L115](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/main.py#L109-L115)

```python
    if args.do_quant:
        from smooth import smooth_lm
        act_scale = torch.load(f'./saved/{model_name}.pt')
        smooth_lm(model, act_scale)
        
        index_filename = f'./saved/{model_name}_reorder_index_wikitext2.pt'
        p6_num_filename = f'./saved/{model_name}_p6_num_wikitext2.pt'
```

For Llama or Qwen, `smooth_lm` reads scale entries for the query and gate inputs. It balances the shared input norms against the columns of Q/K/V and gate/up respectively ([model/smooth.py, L81–L83](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/smooth.py#L81-L83), [model/smooth.py, L133–L147](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/smooth.py#L133-L147)). With default exponent 0.5 the multiplier is the square root of activation scale divided by maximum absolute weight across the affected projections, subject to small lower bounds ([model/smooth.py, L55–L74](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/smooth.py#L55-L74)).

[model/smooth.py, L76–L78](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/smooth.py#L76-L78)

```python
    ln.weight.div_(scales)
    for fc in fcs:
        fc.weight.mul_(scales.view(1, -1))
```

This diagonal reparameterization preserves the full-precision product but can change both the magnitude ordering and range of the actual inputs to the quantizer. The offline maps were collected from an unsmoothed model. The pinned calibration script supplies no `saved/<model>.pt` for this extra operation and its map keys are relative to `model.model`. The smoothing loop uses names relative to the outer model. A separate compatible scale file is required. The following stages describe the source path after this dependency is satisfied.

## 5. Follow one projection through the weight packer

The model loads the three maps and replaces decoder layers one by one ([model/main.py, L114–L130](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/main.py#L114-L130), [model/model_utils.py, L19–L47](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/model_utils.py#L19-L47)). In the Llama example, Q, K, V and the output projection each receive the saved entry for their own input. The same holds for gate, up and down in the feed-forward block ([model/qLlamaLayer.py, L211–L235](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLlamaLayer.py#L211-L235), [model/qLlamaLayer.py, L334–L355](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLlamaLayer.py#L334-L355)).

[model/qLinearLayer.py, L40–L50](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLinearLayer.py#L40-L50)

```python
        self.p6_num = p6_num   #p4_num, p6_num, p8_num需要整除128
        self.p8_num = p8_num
        self.p4_num = self.in_features - p8_num - p6_num
       
       
        out_features, in_features = originalLayer.weight.data.shape
        
        self.reorder_index = reorder_index.to(torch.int16).cuda()

        
        self.BN, self.BS, self.BO, self.SFBN, self.SFBS, self.SFBO = mixedgemm.reorder_quantize_w4(originalLayer.weight.data, self.reorder_index, self.p4_num, self.p6_num, self.p8_num)
```

The layer stores the permutation in signed 16-bit indices, derives the prefix length by subtraction and immediately packs the current weight. The call ends in `_w4`. Its three outputs have different channel counts, but all three use half a byte per channel.

[mgemm/src/bindings.cpp, L217–L223](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/bindings.cpp#L217-L223)

```cpp
    auto options = torch::dtype(torch::kUInt8).device(W.device());
    auto WN = torch::empty({N, KN / 2}, options);
    auto WS = torch::empty({N, KS / 2}, options); 
    auto WO = torch::empty({N, KO / 2}, options); 
    auto SFWN = torch::empty({N * KN / 32}, options);
    auto SFWS = torch::empty({N * KS / 32}, options);
    auto SFWO = torch::empty({N * KO / 32}, options);
```

The weight kernel gathers columns through the permutation. Each branch uses `FP4_MAX` and the FP4 converter, even for arrays named after the six- and eight-bit activation groups ([mgemm/src/reorder.cu, L329–L344](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L329-L344), [mgemm/src/reorder.cu, L349–L383](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L349-L383), [mgemm/src/reorder.cu, L395–L415](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L395-L415)). A separate `reorder_quantize_w` binding would allocate 3/4 byte for the middle group and a full byte for the tail and launch the mixed kernel ([mgemm/src/bindings.cpp, L155–L175](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/bindings.cpp#L155-L175), [mgemm/src/reorder.cu, L472–L500](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L472-L500)). That implementation matches the precision pairing described in [§3.1, p. 4](https://openreview.net/pdf?id=P5OKoZdwlB#page=4) but is bypassed by this constructor. The comparison concerns the installed layer, independently of the extension's other capabilities.

## 6. Fuse the activation gather, scaling and packing

[§3.2 and Fig. 4(b), p. 6](https://openreview.net/pdf?id=P5OKoZdwlB#page=6) amortize weight preparation while reordering activations for every call. The Python forward reshapes batch and sequence into a matrix and passes the same permutation and three counts to the activation kernel ([model/qLinearLayer.py, L58–L68](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLinearLayer.py#L58-L68)).

[model/qLinearLayer.py, L67–L68](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLinearLayer.py#L67-L68)

```python
        AN, AS, AO, SFAN, SFAS, SFAO = mixedgemm.reorder_quantize_x(x, self.reorder_index, self.p4_num, self.p6_num, self.p8_num)
        y = mixedgemm.matmul(AN, self.BN, AS, self.BS, AO, self.BO, SFAN, self.SFBN, SFAS, self.SFBS, SFAO, self.SFBO)
```

The binding expects BF16 inputs, byte-packed outputs and unsigned E8M0 scales. It pads the activation scale layout along the row axis and dispatches only a fixed list of input widths ([mgemm/src/bindings.cpp, L112–L148](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/bindings.cpp#L112-L148)). The CUDA launcher specializes 32-element groups, with one thread block per row and one thread per group ([mgemm/src/reorder.cu, L435–L467](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L435-L467), [mgemm/src/reorder.cu, L115–L141](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L115-L141)).

[mgemm/src/reorder.cu, L155–L158](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L155-L158)

```cpp
  for(int i = 0;i < elements_per_thread;++i){
    int offset = tid * GROUP_SIZE + i;
    input_frag[i] = input_smem[reorder_index[offset]];
  }
```

After coalesced loads into shared memory, a thread gathers its 32 positions and takes the local absolute maximum ([mgemm/src/reorder.cu, L147–L170](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L147-L170)). The tail uses E4M3, the middle E3M2 and the prefix E2M1, matching [§4.1, p. 6](https://openreview.net/pdf?id=P5OKoZdwlB#page=6) for activations ([mgemm/src/reorder.cu, L17–L25](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L17-L25), [mgemm/src/reorder.cu, L175–L208](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L175-L208)).

[mgemm/src/reorder.cu, L187–L192](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L187-L192)

```cpp
  else if(tid >= bdx - GROUP_NUM(KO + KS)) {
    // fp6 quant
    lower_bound = -FP6_MAX;
    upper_bound = FP6_MAX;
    if (maxv == 0) scale = 0.5;
    else scale = converterScale(ldexpf(1.0f, static_cast<int>(ceil(log2(maxv / FP6_MAX)))));
```

For a nonzero group maximum `a` the kernel chooses `2^ceil(log₂(a/q_max))`. This is the smallest power of two bringing the maximum into the target range. A zero group gets scale 0.5. [Eq. (3), p. 3](https://openreview.net/pdf?id=P5OKoZdwlB#page=3) instead writes a floored log maximum minus a format constant. A fixed offset from the floored exponent cannot in general reproduce this ceiling when the representable maximum is not a power of two. For example, FP4 maxima 5 and 7 have the same floored log, yet the kernel uses scales 1 and 2.

The implementation multiplies by the reciprocal scale, clamps to the appropriate range and converts to the target type ([mgemm/src/reorder.cu, L211–L247](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L211-L247)). Four six-bit codes occupy three bytes.

[mgemm/src/reorder.cu, L58–L62](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L58-L62)

```cpp
    fp6_v0 &= 0x3F; fp6_v1 &= 0x3F; fp6_v2 &= 0x3F; fp6_v3 &= 0x3F;

    output_bytes[0] = (fp6_v0) | ((fp6_v1 & 0x03) << 6);
    output_bytes[1] = (fp6_v1 >> 2) | ((fp6_v2 & 0x0F) << 4);
    output_bytes[2] = (fp6_v2 >> 4) | (fp6_v3 << 2);
```

The separate stores leave 16, 24 or 32 payload bytes per 32-value activation group ([mgemm/src/reorder.cu, L249–L268](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/reorder.cu#L249-L268)). Each group also requires a scale. Permutations stay fixed between calls while the scale of a group changes with each input row.

## 7. Recover the product from the three partial GEMMs

The C++ binding infers logical widths by undoing each activation packing ratio. It initializes a BF16 result and compares the middle and tail operand byte widths to choose the GEMM family ([mgemm/src/bindings.cpp, L66–L88](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/bindings.cpp#L66-L88)).

[mgemm/src/bindings.cpp, L87–L91](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/bindings.cpp#L87-L91)

```cpp
    else { // w4a4 w4a6 w4a8
        matmul_w4_host(
            reinterpret_cast<cutlass::float_e2m1_t *>(AN.data_ptr<uint8_t>()), reinterpret_cast<cutlass::float_e2m1_t *>(BN.data_ptr<uint8_t>()),
            reinterpret_cast<cutlass::float_e3m2_t *>(AS.data_ptr<uint8_t>()), reinterpret_cast<cutlass::float_e2m1_t *>(BS.data_ptr<uint8_t>()), 
            reinterpret_cast<cutlass::float_e4m3_t *>(AO.data_ptr<uint8_t>()), reinterpret_cast<cutlass::float_e2m1_t *>(BO.data_ptr<uint8_t>()),
```

When either higher-precision activation group is nonempty, its packed width differs from that of the matching four-bit weights. This selects `matmul_w4_host`. For an all-FP4 projection both higher ranges are empty and the equality branch produces the same single FP4 product ([mgemm/src/gemm.cu, L48–L50](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/gemm.cu#L48-L50)).

[mgemm/src/gemm.cu, L75–L77](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/gemm.cu#L75-L77)

```cpp
    if(KN!=0)matmul_host_w4a4(AN, BN, M, N, KN, C, D, SFAN, SFBN);
    if(KS!=0)matmul_host_w4a6(AS, BS, M, N, KS, D, D, SFAS, SFBS);
    if(KO!=0)matmul_host_w4a8(AO, BO, M, N, KO, D, D, SFAO, SFBO);
```

This implements the sum over disjoint slices of the reduction axis. The W4A4 epilogue initializes the destination. W4A6 and W4A8 use the existing result as an addend, with both coefficients equal to one ([mgemm/src/w4a4.cu, L168–L180](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/w4a4.cu#L168-L180), [mgemm/src/w4a6.cu, L168–L182](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/w4a6.cu#L168-L182), [mgemm/src/w4a8.cu, L168–L182](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/w4a8.cu#L168-L182)). The activation and weight scales are separate operands to each CUTLASS call. The format-specific kernels use float accumulators and BF16 output ([mgemm/src/w4a4.cu, L10–L27](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/w4a4.cu#L10-L27), [mgemm/src/w4a6.cu, L10–L27](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/w4a6.cu#L10-L27), [mgemm/src/w4a8.cu, L10–L27](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/mgemm/src/w4a8.cu#L10-L27)). Thus partial sums within one GEMM can accumulate in FP32, while the value transferred between precision groups passes through BF16. This is the concrete accumulation boundary behind [Fig. 4(a), p. 6](https://openreview.net/pdf?id=P5OKoZdwlB#page=6).

The wrapper adds bias once and restores batch and sequence axes ([model/qLinearLayer.py, L70–L74](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLinearLayer.py#L70-L74)). The projected Q/K/V then enter rotary positioning and attention, while gate and up combine before down projection ([model/qLlamaLayer.py, L265–L282](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLlamaLayer.py#L265-L282), [model/qLlamaLayer.py, L297–L316](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLlamaLayer.py#L297-L316), [model/qLlamaLayer.py, L368–L387](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLlamaLayer.py#L368-L387)). The example leaves the separate integer KV option off ([model/main.py, L60–L68](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/main.py#L60-L68), [model/qLlamaLayer.py, L288–L290](https://github.com/lwy2020/MicroMix/blob/61bbfa3eaf31d87150cfc6b688e0b3f89d6d6cce/model/qLlamaLayer.py#L288-L290)). This trace verifies the static call chain at the pinned revision. The distinct conference branch, missing smoothing artifact, compilation and runtime numerical behavior remain unverified.
