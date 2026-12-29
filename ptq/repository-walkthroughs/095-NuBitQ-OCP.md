# NuBitQ-OCP | How does a small vector error become a block-level problem?

**Shanwen Mao, Hao Zhang, Jiasheng Li, Haoyu Qiao, Chenxin Cai, Tingting Wu and Jie Liu.** *No Outlier Channels but with Outlier Blocks*, ICLR 2026. [Published manuscript](https://openreview.net/pdf?id=qVQVVZMRVT#page=1) · [Local extracted text](https://openreview.net/pdf?id=qVQVVZMRVT) · [Pinned source tree](https://github.com/maoshanwen/NuBitQ-OCP/tree/8826dc389112c0b91aa363a31c9f3f82e46c2fd6)

[Fig. 2, p. 3](https://openreview.net/pdf?id=qVQVVZMRVT#page=3) and [§§3.1–3.2.1, pp. 4–5](https://openreview.net/pdf?id=qVQVVZMRVT#page=4) separate two objectives. NuBitQ represents each length-`d` vector of a weight matrix as a sum of selected codewords. OCP then targets errors that matter on actual inputs. Even if most of a vector is reconstructed closely, an error on a coordinate with a large activation can dominate the output. Subsequent blocks can amplify that discrepancy. [Figs. 3–4, p. 5](https://openreview.net/pdf?id=qVQVVZMRVT#page=5) motivate inspecting the Transformer block, the linear projection within it and the input sample.

**Scope of the release.** The README calls this a partial demonstration ([README.md, L69–L69](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/README.md#L69-L69)). The general LLaMA command at [README.md, L74–L99](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/README.md#L74-L99) exercises the most branches in principle. It supplies a model path and requests both codebook updates and compensation.

[README.md, L79–L88](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/README.md#L79-L88)

```bash
     --q 0 \
    --r 4 \
    --c 512 \
    --b 2 \
    --d 16 \
    --g 128 \
    --gate1 165 \
    --gate2 178 \
    --q_update \
    --q_compensate \
```

The smaller recipes differ. The four-bit command enables neither switch ([README.md, L121–L129](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/README.md#L121-L129)). The three- and two-bit commands enable compensation only ([README.md, L137–L146](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/README.md#L137-L146), [README.md, L154–L163](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/README.md#L154-L163)). Their optimizer options alone do not enable updates, and both thresholds default to zero ([quant_beta_llama.py, L1172–L1206](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L1172-L1206)). This walkthrough follows the general command in `ptq/codebases/git-clones/maoshanwen/NuBitQ-OCP/8826dc389112c0b91aa363a31c9f3f82e46c2fd6`. It describes static control flow and conditional consequences. No model or downloaded code was run.

## 1. Select the calibration data and the one projection that can change

The script seeds with 2002 ([quant_beta_llama.py, L1292–L1294](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L1292-L1294)), loads an evaluation-mode model in FP16 on CUDA ([src/model_utils.py, L27–L32](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/model_utils.py#L27-L32)), enumerates linear modules ([quant_beta_llama.py, L43–L55](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L43-L55)) and requests WikiText-2. It slices the first four sequences and calls `update_layers` ([quant_beta_llama.py, L1210–L1228](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L1210-L1228)). The intended data path joins test documents, omits special tokens, takes contiguous 2,048-token chunks and pads the final chunk ([src/data_utils.py, L82–L104](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/data_utils.py#L82-L104)).

There is a call-site conflict before the layer loop. The module initially imports the Hugging Face loader ([src/data_utils.py, L17–L17](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/data_utils.py#L17-L17)).

[src/data_utils.py, L54–L57](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/data_utils.py#L54-L57)

```python
def get_dataset_by_length(dataset_name: str, tokenizer, seq_len=2048) -> torch.Tensor:
    if dataset_name == "wikitext-2":
        dataset1 = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        all_text = "\n\n".join(dataset1["text"])
```

[src/data_utils.py, L110–L111](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/data_utils.py#L110-L111)

```python
def load_dataset(input_file='Llama-3.1-8B_dataset.pth'):
    """Load dataset from a file"""
```

Python resolves the global name at call time. The later file loader takes a single path and cannot accept the two positional arguments and `split` above. With the dependencies and model available, this call would raise a `TypeError`. The following steps describe the downstream code conditional on obtaining the intended tensors.

The layer map assigns IDs 1 through 7 to the projections, with ID 1 denoting `self_attn.q_proj`. The head is skipped ([quant_beta_llama.py, L256–L275](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L256-L275)).

[quant_beta_llama.py, L277–L280](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L277-L280)

```python
        if layer_index == 0 and layer_attribute == 1:
            print(f"Replacing layer at index {layer_index} with attribute {layer_attribute}: {name}")
        else:
            continue  # Skip if not matching condition
```

Only the query projection of block zero survives. This bounds what the example can demonstrate about block sensitivity, even when all other prerequisites are satisfied.

## 2. Form vectors, train books and assign the stored indices

[§3.1, p. 4](https://openreview.net/pdf?id=qVQVVZMRVT#page=4) divides an `n × m` weight matrix into `nm/d` vectors, distributes them among `g` groups with learnable scales `q` and fits `r` books of `c` vectors per group. The script detaches a CPU copy and reads the command options ([quant_beta_llama.py, L282–L299](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L282-L299)). It then computes a layer-dependent group count ([quant_beta_llama.py, L304–L315](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L304-L315)) and overrides it.

[quant_beta_llama.py, L317–L318](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L317-L318)

```python
        dense_matrix, e = adjust_matrix(w, d)
        g = 1  # override group count
```

`adjust_matrix` copies the flattened weights into a zero-padded multiple of `d` and reshapes to rows of length `d`. Its optional remainder contains the extra zeros ([src/quant_utils.py, L987–L1005](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L987-L1005)). The cache key uses only block and projection IDs. An existing `save/layer0_1.pt` supplies indices, books and padded shape without testing the model or rate settings ([quant_beta_llama.py, L321–L346](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L321-L346)). The pin carries `save/beta.txt` and no such tensor cache. On a miss, the compressor receives the command's `q,r,c,b,d` and effective `g=1` ([quant_beta_llama.py, L347–L354](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L347-L354)).

The compressor forms contiguous groups of up to `ceil(number of vectors / g)` vectors and pads a short group. Its validation subset consists of up to 32 training vectors ([src/quant_utils.py, L713–L757](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L713-L757)). The function accepts `q` but applies no group scale in the fit or assignment ([src/quant_utils.py, L691–L792](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L691-L792)). The command fixes `r,c,d`. A separate function that looks for parameter logs ([src/quant_utils.py, L489–L524](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L489-L524)) does not run here. Neither the grid search nor a separate group-codebook re-clustering step from §3.1 is evident in this path.

**Training and assignment use different routines.** The trainer computes `int(log₂ c)` bits per stage, sets a FAISS beam bound, converts the training and validation arrays to FP32 and trains ([src/quant_utils.py, L98–L118](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L98-L118)).

[src/quant_utils.py, L109–L110](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L109-L110)

```python
    rq = faiss.ResidualQuantizer(xt.shape[1], M, nbit)
    rq.max_beam_size = rq_beam_size
```

FAISS codes enter the trainer's reconstruction diagnostics. The returned objects are the extracted books and training MSE ([src/quant_utils.py, L120–L125](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L120-L125)). The caller computes the indices a second time.

[src/quant_utils.py, L760–L765](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L760-L765)

```python
        rq_centroids, mse = train_rq(r, c, b, xt_g, xval_g)

        rq_centroids_tensor = torch.tensor(rq_centroids, dtype=torch.float16)

        # 5. Compress data with trained quantizer
        compressed_codes = quantize_with_rq(xt_g, rq_centroids_tensor)
```

[src/quant_utils.py, L625–L628](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L625-L628)

```python
    distances = torch.cdist(current_input, current_centroids.squeeze(0))  # [batch_size, c]
    codes = torch.argmin(distances, dim=1)  # [batch_size]
    quantized = current_centroids[0, codes, :]  # Select centroids shape [batch_size, d]
    return codes, quantized
```

The second routine works in FP16, in batches of up to 65,536 vectors. At each stage it keeps the nearest centroid for the current vector, concatenates the batch assignments, then passes the residual to the next stage ([src/quant_utils.py, L631–L674](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L631-L674)).

[src/quant_utils.py, L675–L679](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L675-L679)

```python
        if i < r - 1:
            residual = current_input - quantized_cat
            assert residual.shape == current_input.shape, \
                f"Residual shape mismatch: expected {current_input.shape}, got {residual.shape}"
            current_input = residual
```

Thus the sequential residual structure agrees with §3.1. The saved path keeps a single choice at each stage. A beam width of two in the FAISS trainer does not guarantee a two-path search for the stored tuple. The indices are concatenated across stages ([src/quant_utils.py, L681–L684](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L681-L684)), stacked across groups together with the books ([src/quant_utils.py, L769–L792](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L769-L792)) and saved as tensors ([quant_beta_llama.py, L357–L365](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L357-L365)).

**Storage arithmetic.** [Eq. (1), p. 4](https://openreview.net/pdf?id=qVQVVZMRVT#page=4) divides nominal index bits per weight by 32 to express a ratio against FP32. For this command, `4 × log₂(512) / 16 = 2.25` index bits per weight. The FP16 books add `4 × 512 × 16 × 2 = 65,536` bytes at one group, versus 8 MiB at 128 groups. These counts assume ideal index packing. The actual `argmin` indices remain int64 through concatenation, stacking and the initial save. They occupy `4 × 64 / 16 = 16` bits per unpadded weight before books and file overhead. Neither figure is a measured checkpoint size.

## 3. Decode the dense projection and conditionally refit the centroids

The caller extracts the two hard-coded channel pairs `[378,491]` and `[102,104]` and passes the latter to `BitMatrixLayer` ([quant_beta_llama.py, L370–L383](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L370-L383)). The layer records the channels and `q` as attributes ([quant_beta_llama.py, L984–L999](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L984-L999)). The replacement operations are commented out. Its forward method casts the books to FP16, reconstructs the whole matrix and calls `F.linear` ([quant_beta_llama.py, L1011–L1043](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L1011-L1043)).

[quant_beta_llama.py, L1003–L1004](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L1003-L1004)

```python
        self.rq_centroids = nn.Parameter(rq_centroids_tensor.float(), requires_grad=True)  # for update use
        self.q_weight = nn.Parameter(compress_code_tensor, requires_grad=False)
```

The decoder unpacks the group axis and moves the books and codes to CUDA ([src/quant_utils.py, L1029–L1037](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L1029-L1037), [src/quant_utils.py, L860–L875](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L860-L875)). Each stage gathers a row for every index ([src/quant_utils.py, L882–L892](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L882-L892)).

[src/quant_utils.py, L895–L898](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L895-L898)

```python
        quantized_stack = torch.stack(quantized_list, dim=0).permute(1, 0, 2)  # [n, r, d]

        # Sum over r dimension to reconstruct [n, d]
        reconstructed = quantized_stack.sum(dim=1).to(dtype=torch.float16)
```

Concatenation restores group order. Flattening and cropping restore the original matrix shape ([src/quant_utils.py, L900–L910](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L900-L910), [src/quant_utils.py, L1017–L1026](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/quant_utils.py#L1017-L1026)). This is the sum-of-codewords reconstruction from [§3.1, p. 4](https://openreview.net/pdf?id=qVQVVZMRVT#page=4). The update can move shared FP32 centroids with fixed assignments. A change to one centroid therefore affects every vector that references it.

With `--q_update`, the script reloads WikiText-2, joins sequences 0–5 and 16–23 and computes the projection's index as `7 × block + attribute − 1` ([quant_beta_llama.py, L386–L406](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L386-L406)). The hooks assume 32 Transformer blocks, capture the original module's inputs and outputs and return tensors with shape `[sequence count, token count, features]` ([src/activation_utils.py, L191–L234](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/activation_utils.py#L191-L234), [src/activation_utils.py, L284–L297](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/activation_utils.py#L284-L297), [src/activation_utils.py, L324–L345](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/activation_utils.py#L324-L345), [src/activation_utils.py, L394–L407](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/activation_utils.py#L394-L407)). A random tenth of the sequences, rounded down, forms the validation subset. All sequences also go to training ([quant_beta_llama.py, L424–L442](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L424-L442)). For 14 sequences this picks one overlapping sequence, irrespective of `--val_size 256`.

[quant_beta_llama.py, L408–L410](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L408-L410)

```python
                inps, forward_args = get_inps_llama_by_linear(model, data, seq_len, device, False, sequence)
                print("inps captured:", inps.shape)
                outs, forward_args = get_outs_llama_by_linear(model, data, seq_len, device, False, sequence)
```

Both calls pass `False` for offloading. On CUDA their returned tensors are on the GPU. The command passes `--offload_activations True` ([README.md, L95–L99](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/README.md#L95-L99)), so the update requires pinned CPU tensors ([src/compensation_utils.py, L116–L128](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L116-L128)). That assertion conflicts with the capture path. A further axis mismatch would remain if offloading were disabled.

[src/compensation_utils.py, L164–L167](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L164-L167)

```python
    num_samples_per_device = train_inps.shape[1]  # Number of samples per device
    print(f"Number of samples per device: {num_samples_per_device}")
    local_batch_size = args.local_batch_size
    args.update_batch_size = local_batch_size
```

On a single GPU the iterator takes `train_inps[0]`, so the 2,048 tokens of the first sequence become samples. The requested global batch size of two is replaced by the local batch size of eight ([src/compensation_utils.py, L171–L188](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L171-L188)). The intended update uses Adam on trainable parameters ([src/compensation_utils.py, L143–L159](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L143-L159)), backpropagating output MSE ([src/compensation_utils.py, L234–L257](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L234-L257), [src/compensation_utils.py, L589–L599](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L589-L599)). This resembles the local loss of [Eq. (5), p. 6](https://openreview.net/pdf?id=qVQVVZMRVT#page=6) with compensation constrained by shared codewords. The validation loss selects the restored parameters. A separate check of training loss against epoch zero determines whether to write `layer0_1_new.pt` ([src/compensation_utils.py, L284–L309](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L284-L309), [quant_beta_llama.py, L445–L451](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L445-L451)). The original cache lookup still names `layer0_1.pt`.

## 4. Follow the outlier score into the three branches

[§3.2.2, Eqs. (2)–(3), p. 5](https://openreview.net/pdf?id=qVQVVZMRVT#page=5) describes local perturbations `ΔW = W − Q(W)` and their propagation through downstream Jacobians. [Eq. (4), p. 6](https://openreview.net/pdf?id=qVQVVZMRVT#page=6) estimates a block score `βᵢ` by summing over its seven projections. Each contribution contains the log squared Frobenius norm of the weight error, the log trace of `E[xxᵀ]` and a sum of log squared downstream weight norms. A separate helper sums population variances ([src/beta_utils.py, L301–L313](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/beta_utils.py#L301-L313)), which differs from the uncentered trace by `‖E[x]‖²`. An example of downstream log accumulation is commented out ([src/beta_utils.py, L363–L382](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/beta_utils.py#L363-L382)).

The command decodes again after the optional update ([quant_beta_llama.py, L453–L460](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L453-L460)), then forms the perturbation with the opposite sign.

[quant_beta_llama.py, L462–L464](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L462-L464)

```python
        if args.q_compensate:
            delta_W = weight1.to(w.device).to(w.dtype) - w
            fro_norm_sq = torch.sum(delta_W ** 2).item()
```

The squared norm is unchanged by this sign. It does not feed the branch decision. The script takes the last token on line `layer_index + 1` of a separate text file ([quant_beta_llama.py, L233–L252](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L233-L252)).

[quant_beta_llama.py, L476–L480](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L476-L480)

```python
            metric_value = get_metric_from_beta('beta.txt', layer_index)
            print("beta", metric_value)

            gate1 = args.gate1
            gate2 = args.gate2
```

The tracked file is under `save/`, while the lookup is relative to the working directory. Running from the repository root with only the pinned files would return `None` and fail on comparison with a numeric gate. The score's derivation for the current weights and samples remains unverified.

[§3.2.3, Eqs. (5)–(7), pp. 6–7](https://openreview.net/pdf?id=qVQVVZMRVT#page=6) proposes a pool of outlier codebooks with sliding-window selection and three objectives. They preserve local linear outputs, the block's attention scores or the model's output distribution through teacher-to-student KL divergence. The released query-projection branch has these tests.

[quant_beta_llama.py, L481–L487](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L481-L487)

```python
            if metric_value < gate1 and layer_attribute != 7:  # Less than threshold 1, process only 7th linear layer model
                print("model")

            elif metric_value > gate1 and metric_value < gate2 and (layer_attribute != 4 and layer_attribute != 7):  # transformer
                print("transformer")

            else:  # Compensation
```

For attribute 1, scores below 165 print `model` and scores strictly between 165 and 178 print `transformer`. Neither branch performs the corresponding optimization. A standalone KL function exists ([src/compensation_utils.py, L602–L625](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/compensation_utils.py#L602-L625)), but this branch never calls it. Either threshold exactly, or a score above 178, enters the local correction. If supplied at the expected location, the bundled block-zero value would choose that branch.

[save/beta.txt, L1–L1](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/save/beta.txt#L1-L1)

```text
Layer 0 179.620026
```

## 5. Distinguish the candidate that is scored from the correction that is used

The paper describes selecting outlier samples ([§3.2.3, p. 7](https://openreview.net/pdf?id=qVQVVZMRVT#page=7)). The example takes the third captured sequence and computes `XWᵀ − XQᵀ` on that input ([quant_beta_llama.py, L490–L506](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L490-L506)). Transposing the PyTorch weight accounts for its output-by-input layout in Eq. (5). The code keeps `max(1, floor(output width / 100))` channels ([quant_beta_llama.py, L107–L108](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L107-L108)).

[quant_beta_llama.py, L110–L115](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L110-L115)

```python
    if mode == 'top':
        # Sum per column
        col_sums = output_e.sum(dim=0)
        # Get indices of top_k largest sums
        topk_values, topk_indices = torch.topk(col_sums, top_k, largest=True)
        selected_cols = topk_indices
```

Signed sums allow token errors to cancel. A large negative sum can also lose to a small positive one. For each selected output channel, the corresponding weight row contributes its largest 16% of absolute errors, rounded down with at least one selected entry. The values retain their signs ([quant_beta_llama.py, L145–L169](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L145-L169)). The loop repeats this same top-based selection three times with unchanged operands, without advancing a codebook window ([quant_beta_llama.py, L511–L523](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L511-L523)).

[quant_beta_llama.py, L511–L515](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L511-L515)

```python
                for i in range(3):
                    # Ensure different candidates each time
                    candidate = sample_sparse_params_by_columns(delta_W, problem_channels, 0.16, 'top')

                    candidate = candidate.to(weight1.device)
```

The MSE routine compares `XWᵀ` with the output using the following matrix ([quant_beta_llama.py, L75–L86](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L75-L86)). The caller multiplies that score by one million before comparing candidates.

[quant_beta_llama.py, L75–L75](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L75-L75)

```python
    quantized_weight = weight1 + candidate
```

[quant_beta_llama.py, L525–L526](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L525-L526)

```python
                print(f"Selected best compensation MSE: {best_metric:.6f}")
                weight1 = weight1 - best_candidate.to(weight1.device)
```

For a selected entry, let `D = Q − W`. The candidate stores `D`. The scored value `Q + D = 2Q − W` doubles the original signed error at that entry, while the applied value `Q − D = W` restores it up to rounding. Unselected weights remain at `Q`. Interaction between coordinates under `X` means the candidate score cannot be read as the output loss of the matrix ultimately installed.

## 6. Identify the inference representation

[quant_beta_llama.py, L531–L535](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L531-L535)

```python
        weight_to_use = weight1.to(layer.weight.device).to(layer.weight.dtype)
        # weight_to_use = (weight1 + best_candidate).to(layer.weight.device).to(layer.weight.dtype)
        # Fake quantization copy
        with torch.no_grad():
            layer.weight.data.copy_(weight_to_use)
```

The script copies the dense tensor into the existing query projection, then passes the model to the evaluator ([quant_beta_llama.py, L1230–L1236](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/quant_beta_llama.py#L1230-L1236), [src/eval_utils.py, L206–L238](https://github.com/maoshanwen/NuBitQ-OCP/blob/8826dc389112c0b91aa363a31c9f3f82e46c2fd6/src/eval_utils.py#L206-L238)). The temporary codebook layer does not replace the inference module. The cache and conditional updated-book save both precede sparse compensation. Neither contains a separate record of that final correction. The example establishes a residual codebook construction and a local correction rule. A full-model block score calculation, selection across the proposed codebook pool, execution of all three objectives and a reloadable packed inference path remain unverified for this revision.
