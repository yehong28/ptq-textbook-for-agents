# CommVQ | How does a compressed key participate in rotary attention?

**Junyan Li et al.** *CommVQ: Commutative Vector Quantization for KV Cache Compression*, ICML 2025. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf) · [Pinned source tree](https://github.com/UMass-Embodied-AGI/CommVQ/tree/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3). The local checkout is `ptq/codebases/CommVQ`.

[§3, Eqs. (1)–(6), p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=3) separates prompt processing from autoregressive decoding. A newly generated query uses all cached keys and values. Decoding a long history of additive codes into dense vectors on every step would incur the extra cost in [Eqs. (11)–(15), p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=4). CommVQ changes the order of the products. It precomputes query–codebook products for the keys and combines attention weights with the value codes before projecting back to the head dimension.

The README's training sequence first collects projections, computes channel scales, fits key codebooks and finally trains a value compressor ([README.md, L47–L61](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/README.md#L47-L61)). These are separate optimization procedures. The released memory driver explicitly imports the local Triton implementation, while LongBench asks the checkpoint for an automatic model class ([evaluation/memory_measurement/eval_memory.py, L12–L12](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/evaluation/memory_measurement/eval_memory.py#L12-L12), [evaluation/memory_measurement/eval_memory.py, L162–L167](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/evaluation/memory_measurement/eval_memory.py#L162-L167), [evaluation/longbench/pred.py, L100–L113](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/evaluation/longbench/pred.py#L100-L113)). The inference comparison below follows the local memory driver.

## 1. Collect the unrotated keys and initialize value scales

The launcher selects Llama-3.1-8B-Instruct and FineWeb-Edu, consistent with [§5.1, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=6). It requests BF16, a maximum sequence length of 8,192 and batch size one ([training/collect_kv.sh, L29–L32](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/collect_kv.sh#L29-L32), [training/collect_kv.sh, L67–L75](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/collect_kv.sh#L67-L75), [training/collect_kv.sh, L85–L93](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/collect_kv.sh#L85-L93)). The collector imports its own Llama class and selects FlashAttention 2. The default dataset branch streams text and passes `packing=False` to the trainer despite the launcher flag ([training/collect_kv.py, L22–L22](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/collect_kv.py#L22-L22), [training/collect_kv.py, L241–L246](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/collect_kv.py#L241-L246), [training/collect_kv.py, L317–L331](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/collect_kv.py#L317-L331)).

[commvq/modeling_llama_collect_kv.py, L496–L502](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_collect_kv.py#L496-L502)

```python
        if self.counter == 1024 and self.layer_idx == 0:
            exit()
        self.counter += 1
        keyfile = f"data/key/{str(self.layer_idx).zfill(3)}_{str(self.counter).zfill(8)}.pt"
        torch.save(key_states, keyfile)
        valuefile = f"data/value/{str(self.layer_idx).zfill(3)}_{str(self.counter).zfill(8)}.pt"
        torch.save(value_states, valuefile)
```

Each layer saves the raw key and value projections before the head reshape and rotary embedding ([commvq/modeling_llama_collect_kv.py, L490–L492](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_collect_kv.py#L490-L492), [commvq/modeling_llama_collect_kv.py, L508–L521](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_collect_kv.py#L508-L521)). Layer zero stops collection at counter 1,024. Pre-RoPE storage matters because the dictionary will model content separately from the positional rotations.

The scale script loads the first batch entry of each usable file, concatenates token rows, takes a channel-wise mean absolute value and saves separate key and value dictionaries for 32 layers ([training/make_scale.py, L6–L29](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/make_scale.py#L6-L29), [training/make_scale.py, L33–L47](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/make_scale.py#L33-L47)). The downstream value trainer consumes the value dictionary. The key fitter normalizes each entire 1,024-coordinate token vector independently.

## 2. Constrain the key centers to commute with RoPE

[Property 1, Eqs. (7)–(8), p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=3) uses the matrix `[[x,y],[−y,x]]`, which commutes with every planar rotation. [§4.2, Eqs. (17)–(18), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=5) gives each rotary pair a set of such matrices. Two indices A and B select the first row of matrix A and the second row of matrix B. Their sum is `(x_A − y_B, y_A + x_B)`.

[training/quantize_key_cache.py, L33–L38](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L33-L38)

```python
for A in range(POW_2_N_BITS_HALF):
    for B in range(POW_2_N_BITS_HALF):
        T[2*(A*POW_2_N_BITS_HALF+B), 2*A] = 1
        T[2*(A*POW_2_N_BITS_HALF+B), 2*B+1] = -1
        T[2*(A*POW_2_N_BITS_HALF+B)+1, 2*B] = 1
        T[2*(A*POW_2_N_BITS_HALF+B)+1, 2*A+1] = 1
```

These four signs implement that sum as a fixed linear map `T`. The configuration uses two six-bit indices, so the dictionary has 64 choices per index and 4,096 joint centers. The centers are coupled by `T`, with only two free numbers per index and rotary pair ([training/quantize_key_cache.py, L15–L23](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L15-L23), [training/quantize_key_cache.py, L32–L40](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L32-L40)).

The shell runs the fitter separately for layers zero through 31 ([training/quantize_key_cache.sh, L1–L32](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.sh#L1-L32)). It concatenates collected tokens, takes at most `256 × 4096` rows and moves the two halves of each head beside one another. This converts Llama's split-half rotary layout into explicit two-coordinate pairs.

[training/quantize_key_cache.py, L204–L211](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L204-L211)

```python
    for index in range(0, KV_DIM//M_GROUP):
        N = min(256 * CLUSTERING_CENTER_NUM, all_tensors.shape[0])
        repeat=RESIDUAL_NUM
        jobs.append((layer_idx, index, N, repeat))
    all_tensors = all_tensors[:N].cuda()
    all_tensors = all_tensors.view(N, 8, 2, 64).transpose(2, 3).flatten(1)
    tensors_norm = all_tensors.norm(dim=1, keepdim=True)
    all_tensors = all_tensors / tensors_norm
```

Each job selects 128 scalars, or 64 rotary pairs, from the normalized token. All pairs within that head share one joint assignment per stage. The matrices themselves can still differ from pair to pair ([training/quantize_key_cache.py, L163–L171](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L163-L171)).

## 3. Alternate assignments and constrained fitting, then fit the residual

[Eq. (20), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=5) and [Algorithm 1, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=6) alternate nearest-center assignment and a least-squares codebook update. The release computes both soft and hard assignments in the same distance pass.

[training/quantize_key_cache.py, L100–L106](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L100-L106)

```python
def E_step(tensors, clustering_centers, tensors_norm, temperature=1.0):
    dist = torch.cdist(tensors, clustering_centers)
    soft_assignments = F.softmax(-dist / temperature, dim=1)
    hard_assignments = torch.argmin(dist, dim=1)
    hard_mse_loss = torch.mean((tensors * tensors_norm - clustering_centers[hard_assignments] * tensors_norm) ** 2)
    soft_mse_loss = None
    return soft_assignments, soft_mse_loss, hard_assignments, hard_mse_loss
```

Soft weights depend on Euclidean distance divided by an annealed temperature. Hard assignments score reconstruction after multiplying the vectors by the original token norms. The update uses soft counts and means of the normalized inputs. Thus tokens with large original norms can matter more to the reported selection error than to the fit itself.

[training/quantize_key_cache.py, L113–L121](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L113-L121)

```python
    N_tensors = torch.sum(soft_assignments, dim=0).unsqueeze(-1).repeat(1, 2) + 1e-8
    weighted_sums = torch.matmul(soft_assignments.T, tensors)
    m = weighted_sums / N_tensors[:, :1]
    N_tensors = N_tensors.flatten().unsqueeze(0)
    mat = (T.T * N_tensors) @ T
    A_mat = (torch.linalg.inv(mat) @ T.T) * N_tensors
    B_mat = m.view(m.shape[0], M_GROUP // 2, 2).permute(0, 2, 1).flatten(0, 1)
    theta = A_mat @ B_mat
    clustering_centers = (T @ theta).view(CLUSTERING_CENTER_NUM, 2, M_GROUP // 2).permute(0, 2, 1).flatten(1)
```

The update solves the weighted normal equations in the coordinates of the constrained codebook, then expands `Tθ` to obtain all 4,096 centers. A small count floor stabilizes empty clusters. Initialization samples existing rows, then the fitter tracks the best hard MSE during up to 100 exponentially annealed steps ([training/quantize_key_cache.py, L23–L26](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L23-L26), [training/quantize_key_cache.py, L125–L153](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L125-L153)).

The outer loop saves each fitted dictionary, takes hard nearest centers, subtracts them and passes the residual to the next stage ([training/quantize_key_cache.py, L156–L160](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L156-L160), [training/quantize_key_cache.py, L171–L187](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L171-L187)). Temperature scaling decreases after stage index zero and every fourth index thereafter.

[training/quantize_key_cache.py, L15–L22](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/quantize_key_cache.py#L15-L22)

```python
KV_DIM = 1024
N_BITS = 12
N_BITS_HALF = N_BITS // 2
POW_2_N_BITS_HALF = 2**N_BITS_HALF
M_GROUP = 128
RESIDUAL_NUM = 21
RESULT_DIR = f"codebook_{N_BITS}bits_{M_GROUP}group_{RESIDUAL_NUM}residuals"
CLUSTERING_CENTER_NUM = POW_2_N_BITS_HALF * POW_2_N_BITS_HALF
```

[Eq. (21), p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=6) gives `R log₂(N′c)/g` bits per key scalar. The main body's one-bit illustration with 11 stages implies `11 × 6/64 = 1.03125`. The pinned fitter instead uses 21 stages, or `1.96875` nominal bits. The one-bit value-training launcher does not alter this constant. The inference loader reads the actual number of stages from separate per-head artifacts, so the stage count of an external checkpoint cannot be inferred from the fitter alone.

## 4. Train the value encoder and additive decoder

The example enables stage one, mean squared error and a second loss on attention outputs, with one nominal value bit, packed training examples and a checkpoint-resume request ([training/finetune/llama3.1_8b_int1.sh, L69–L97](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/finetune/llama3.1_8b_int1.sh#L69-L97), [training/finetune.py, L347–L375](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/finetune.py#L347-L375)). It initializes the channel scale from the saved value means and freezes every parameter outside the value compressor as well as the scale itself ([training/finetune.py, L247–L271](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/training/finetune.py#L247-L271)). The training key compressor is a placeholder ([commvq/compress_training.py, L108–L111](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_training.py#L108-L111)).

[§4.1, Fig. 1 and Eqs. (9)–(10), p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=4) describe a binary code of length `N_c` and a decoder `sC`. For 1,024 input features at one bit, the implementation forms 512 four-way decisions. It divides by the fixed channel scale, records a token norm, normalizes the vector and applies LayerNorm, a linear map, GELU and a second linear map ([commvq/compress_training.py, L9–L23](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_training.py#L9-L23), [commvq/compress_training.py, L28–L41](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_training.py#L28-L41)).

[commvq/compress_training.py, L43–L49](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_training.py#L43-L49)

```python
    def quantize(self, x):
        B, S, E = x.shape
        x = x.reshape(B, S, self.n_e, self.code_range)
        x = torch.nn.functional.gumbel_softmax(x, tau=1.0, hard=True)
        x[..., :2] += x[..., 2:3]
        x = x[..., :2].flatten(2)
        return x
```

The four hard Gumbel choices become `10`, `01`, `11` or `00`. The resulting 1,024 bits select rows to sum. The decoder normalizes that sum and restores the token norm and channel scales ([commvq/compress_training.py, L51–L57](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_training.py#L51-L57)).

[commvq/modeling_llama_training.py, L554–L558](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_training.py#L554-L558)

```python
        if hasattr(self, "key_vq_model") and self.key_vq_model is not None:
            value_out = self.value_vq_model.encode(value_states)
            _value_states = self.value_vq_model.decode(*value_out)
            _key_states = key_states
            kv_info = ((key_states, value_states), (_key_states, _value_states))
```

The auxiliary attention pass uses reconstructed values while preserving the keys. The regular pass supplies the attention target ([commvq/modeling_llama_training.py, L564–L566](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_training.py#L564-L566), [commvq/modeling_llama_training.py, L824–L853](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_training.py#L824-L853)). With both flags enabled and no explicit mixing coefficient, stage one adds the layer-averaged attention MSE to the layer-averaged half-sum of key and value MSE. The key term vanishes because both key tensors coincide ([commvq/modeling_llama_training.py, L1361–L1376](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_training.py#L1361-L1376), [commvq/modeling_llama_training.py, L1377–L1393](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_training.py#L1377-L1393)). Thus the active gradients include an attention-output objective beyond the reconstruction objective on p. 4.

## 5. Split the prompt into a compressed prefix and a dense suffix

The memory recipe is explicitly limited to one-bit Llama-3.1-8B ([README.md, L97–L104](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/README.md#L97-L104)). The Triton key compressor expects a named codebook directory in the working environment. For each of eight heads it reads the stored joint centers for encoding and reconstructs the structured matrices from `theta` for scoring ([commvq/compress_triton.py, L131–L149](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L131-L149)).

[commvq/compress_triton.py, L154–L158](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L154-L158)

```python
            centers[..., 0, 0] =  theta[..., 0]
            centers[..., 1, 1] =  theta[..., 0]
            centers[..., 0, 1] =  theta[..., 1]
            centers[..., 1, 0] = -theta[..., 1]
            self.centers.append(centers.unsqueeze(0))
```

A transpose and fourfold repetition align these matrices with the grouped query heads ([commvq/compress_triton.py, L159–L162](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L159-L162)). The attention implementation treats a sequence length other than one as prefill. It compresses the longest prefix divisible by 128 and keeps the remainder dense ([commvq/modeling_llama_triton.py, L560–L582](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L560-L582), [commvq/modeling_llama_triton.py, L598–L618](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L598-L618)). The prompt's own attention still uses ordinary rotary keys and FlashAttention ([commvq/modeling_llama_triton.py, L667–L679](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L667-L679), [commvq/modeling_llama_triton.py, L709–L722](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L709-L722)).

The key encoder repeats the calibration layout and token normalization. Per stage it searches the joint centers, subtracts the chosen vector and retains its index ([commvq/compress_triton.py, L171–L196](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L171-L196)). Packing permutes the index tensor and divides the original norm by the square root of the head dimension.

[commvq/compress_triton.py, L225–L228](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L225-L228)

```python
        data = {
            "code": x.permute(2, 1, 0, 3).contiguous(),
            "prescale": (prescale.unsqueeze(1).permute(0, 1, 3, 2) / factor).contiguous(),
        }
```

The stored indices are `int16`, as verified by the unpack assertion ([commvq/compress_triton.py, L243–L250](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L243-L250)). The key payload therefore costs `16R/128` bits per scalar in this layout, versus `12R/128` in Eq. (21). For 11 stages this would be 1.375 bits before scales. The value path really packs bits, transposing to group eight consecutive token positions per byte ([commvq/compress_triton.py, L78–L96](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L78-L96)). It still uses hard Gumbel sampling in the inference encoder and caches a ratio of pre- and post-decoding norms ([commvq/compress_triton.py, L35–L61](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_triton.py#L35-L61), [commvq/modeling_llama_triton.py, L611–L618](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L611-L618)).

## 6. Compute the compressed-key scores without expanding historical keys

[Eq. (19), p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=5) moves the codebook across the historical token's rotary matrix. The decoder rotates the current query, arranges its rotary pairs and forms the query–codebook products once for each head, pair, stage and index ([commvq/modeling_llama_triton.py, L727–L740](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L727-L740), [commvq/triton_kernels.py, L24–L59](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/triton_kernels.py#L24-L59)).

[commvq/triton_kernels.py, L93–L99](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/triton_kernels.py#L93-L99)

```python
    for r_i in tl.static_range(0, R):
        c_start = hx * R * N + r_i * N + token_offset
        c = tl.load(key_code_ptr + c_start)  # FIXME: do I need mask?
        c1x = c // 64
        c2x = c % 64
        c1_offset = codebook_start[None, :] + h_i * R * C * 2 + r_i * C * 2 + c1x[:, None] * 2
        c2_offset = codebook_start[None, :] + h_i * R * C * 2 + r_i * C * 2 + c2x[:, None] * 2
```

Division and remainder by 64 recover A and B from a joint assignment. The kernel gathers the associated query products and sums across residual stages before applying the historical sine and cosine factors ([commvq/triton_kernels.py, L100–L107](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/triton_kernels.py#L100-L107)).

[commvq/triton_kernels.py, L108–L113](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/triton_kernels.py#L108-L113)

```python
    sin = tl.load(sin_ptr + sin_start)
    cos = tl.load(cos_ptr + cos_start)
    acc = tl.sum(acc_1X * cos + acc_1Y * sin + acc_2Y * cos - acc_2X * sin, axis=1)
    output_offset = (hx * H_RATIO + h_i) * N + token_offset
    acc = acc * prescale
    tl.store(output_ptr + output_offset, acc, mask=mask)
```

The stored prescale already contains the attention denominator. The dense suffix receives its own ordinary query–key product, then the two score ranges are concatenated before a **single** softmax ([commvq/modeling_llama_triton.py, L743–L754](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L743-L754)). A separate softmax per range would lose the relative mass between compressed and dense positions.

## 7. Accumulate value bits before the final projection

[Eq. (22), p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25du/li25du.pdf#page=6) associates the value product as `(softmax(A) S_V) C_V`. The wrapper first scales the prefix attention coefficients by each token's cached norm ratio. It asserts that the code width is 1,024 ([commvq/triton_kernels.py, L213–L219](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/triton_kernels.py#L213-L219)). A Triton kernel extracts bits, contracts over tokens and accumulates partial sums in a half-precision destination.

[commvq/triton_kernels.py, L202–L210](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/triton_kernels.py#L202-L210)

```python
    bit = (((code[:, None, :] & (1 << offset[None, :, None])) != 0) * 1.0).cast(tl.bfloat16)
    # attn_weight: [H_SIZE, BLOCK_SIZE * 8]
    attn_weight = tl.reshape(attn_weight, (H_SIZE, attn_weight.shape[1] * attn_weight.shape[2]))
    # bit: [BLOCK_SIZE * 8, D_SIZE]
    bit = tl.reshape(bit, (bit.shape[0] * bit.shape[1], D_SIZE))
    acc_fp16 = tl.dot(attn_weight, bit).cast(tl.float16)
    # output_start: [H_SIZE, D_SIZE]
    output_start = batch_i * H * D + hx_i[:, None] * D + dx_i[None, :]
    tl.atomic_add(SA_ptr + output_start, acc_fp16)
```

[commvq/triton_kernels.py, L239–L242](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/triton_kernels.py#L239-L242)

```python
    SA = SA.unsqueeze(2).to(torch.bfloat16)
    SA = SA * (learnable_scale + eps)
    attn_output1 = torch.matmul(SA, codebook.unsqueeze(0))
    return attn_output1
```

The placement of the channel scale merits checking. Training scales reconstructed **features** after the embedding product ([commvq/compress_training.py, L51–L57](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/compress_training.py#L51-L57)). Here it scales the accumulated **code coordinates** before projection. The cached codebook is built by reshaping and repeating the embedding ([commvq/modeling_llama_triton.py, L598–L600](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L598-L600)). Equal dimensions at one bit make both operations shape-compatible, but a general dense matrix need not commute with a diagonal scale. Numerical equivalence is unverified.

The dense value suffix contributes a separate product, added before the final attention output projection ([commvq/modeling_llama_triton.py, L756–L783](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L756-L783)). A full residual buffer triggers another encoding pass. An active debugger breakpoint sits before the concatenation of the new compressed block ([commvq/modeling_llama_triton.py, L621–L645](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/commvq/modeling_llama_triton.py#L621-L645)). The memory harness issues a prompt and one additional forward ([evaluation/memory_measurement/eval_memory.py, L246–L280](https://github.com/UMass-Embodied-AGI/CommVQ/blob/d1f0377429b30ff8933fd0debcbc9c0d4efd06a3/evaluation/memory_measurement/eval_memory.py#L246-L280)), so that route alone cannot establish uninterrupted long generation through repeated flushes. The comparison covers the pinned source and independent bit arithmetic. It does not validate checkpoint contents, training convergence or GPU memory use.
