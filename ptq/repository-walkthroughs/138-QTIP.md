# QTIP | Encode a 16 × 16 weight tile as one circular bitstream

**Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa.** *QTIP: Quantization with Trellises and Incoherence Processing*, NeurIPS 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf)

[Figure 1 and Eq. (1), p. 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=2) put two kinds of error in play. The linear layer should preserve its response to calibration inputs. A trellis can efficiently minimize the **sum** of local squared errors along a sequence, but the input second moment couples columns. [§4, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=7) separates the jobs. BlockLDLQ uses that moment to correct the target for the next set of columns. A trellis search then approximates each corrected tile with one path.

**Execution path.** [Cornell-RelaxML/qtip at `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`](https://github.com/Cornell-RelaxML/qtip/tree/e90c6688c8dfae326a3a81b5eb032db7c6680ec0) is checked out at `ptq/codebases/git-clones/Cornell-RelaxML/qtip/HEAD`. The [Llama 2 7B example](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/example.sh#L1-L30) expects paths and precomputed Hessian files. It selects the hybrid code, scales the target with an override of 0.9 and requests five epochs per local fit.

[example.sh, L23–L29](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/example.sh#L23-L29) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```bash
       --td_x 16 \
       --td_y 16 \
       --L 16 \
       --K 2 \
       --V 2 \
       --decode_mode quantlut_sym \
       --tlut_bits 9 \
```

This matches [§4.2, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=8). A tile holds 256 scalars. Each of 128 states emits a pair of weights. With `K=2` and `V=2`, a transition introduces four bits and preserves twelve of the sixteen state bits. The resulting circular stream needs 512 bits per tile before accounting for the lookup table and scale vectors. [The rest of the example](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/example.sh#L32-L40) converts the checkpoint, requests another end-to-end fit and evaluates the result.

## 1. Build the input moments and choose the teacher activations

**Main body.** [Eq. (1), pp. 2–3](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=2) measures expected squared linear output error with `H = E[xxᵀ]`. The repository generates this uncentered moment in a separate [distributed job](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/input_hessian_llama.py#L156-L170). It [concatenates RedPajama training text](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/data_utils.py#L235-L252) into windows and [replays each layer with four pre-hooks](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/input_hessian_llama.py#L72-L106). Q/K/V share an input, as do up/gate. Attention output and down each have their own input.

[lib/utils/data_utils.py, L33–L39](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/data_utils.py#L33-L39) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
    def H_hook(module, x):
        nonlocal H, ct, n
        x = x[0].reshape(-1, n).to(torch.float64)
        H.addmm_(x.T, x)
        ct += len(x)

    hook = module.register_forward_pre_hook(H_hook)
```

[The reduction](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/input_hessian_llama.py#L108-L139) merges triangular sums and token counts across workers and splits, then writes their ratio in FP32. Existing files enter the total again after multiplication by their stored counts. **Appendix detail.** [§A.3.2, p. 16](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=16) specifies 6,144 sequences of 2,048 tokens for Llama 2. [Generator defaults](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/input_hessian_llama.py#L22-L46) instead name the 70B model and request 8,192 sequences of length 4,096 per invocation of the sampler. The example only supplies a directory, so its command cannot establish which data volume was used for those files.

The quantization job [builds a new development set](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/quantize_finetune_llama.py#L132-L147) with [a sampler that retains full-length tokenized examples](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/data_utils.py#L196-L232). [Its defaults](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/quantize_finetune_llama.py#L20-L45) and [split function](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/data_utils.py#L334-L347) give 256 training and 128 validation sequences of length 4,096. [The parent process runs the original layer first](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/quantize_finetune_llama.py#L157-L199) and gives a worker its input and output tensors. Consequently each decoder reconstruction has a full-precision teacher target.

## 2. Expand a small table into the hybrid trellis code

**Main body.** [§3.1.2, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=6) and [Algorithm 3, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=7) map a state to a two-dimensional vector using the hash `x(x+1)`, an index and one sign bit. [The driver constructs the codebook](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/quantize_finetune_llama.py#L105-L130) and writes its dimensions and decoding rule into the model config.

[lib/codebook/bitshift.py, L152–L159](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L152-L159) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
                        tlut = torch.randn(2**tlut_bits, V)
                        import scipy
                        data = torch.randn(1 << 20, 2)
                        clusters = scipy.cluster.vq.kmeans(data, tlut)
                        tlut = torch.tensor(clusters[0])
                        tlut = (tlut /
                                tlut.std(unbiased=False)) * 0.9682458365518543
                        torch.save(tlut, fname)
```

[The initialization branch](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L146-L170) clusters 2²⁰ two-dimensional Gaussian draws into 512 centers and rescales them. A file in `/tmp` keyed by table bits and vector width can bypass this initialization. The compact FP16 table takes 512 × 2 × 2 bytes. Search expands it to all 65,536 state values.

[lib/codebook/bitshift.py, L74–L80](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L74-L80) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
        lut = torch.arange(1 << L, device=tlut.device)
        lut = (lut + 1) * lut
        sflp = 1 - ((lut >> 15) & 1) * 2
        lut = (lut >> (16 - nbits - 1)) & ((1 << nbits) - 1)
    lut = tlut[lut]
    lut[:, 0] = lut[:, 0] * sflp
    return lut
```

With nine index bits this selects bits 6 through 14 and uses bit 15 for the sign. The paper's prose calls the affected entry the second. Python flips coordinate zero. [The CUDA code](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/qtip-kernels/src/inference.cu#L348-L359) flips bit 15 of the packed pair, the sign bit of the low half. The word layout matters when transferring the table.

**Other paper variants.** [§3.1.1 and Algorithms 1–2, pp. 5–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=5) also describe lookup-free scalar designs. [1MAD](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L17-L26) applies the specified integer recurrence, sums bytes and normalizes. [3INST](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L43-L60) mixes bit fields into two half-precision values and adds them. [The Python branches](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L111-L122) require `V=1` and materialize values for every state for search. The example follows the distinct hybrid route.

## 3. Rotate the weights and moment before block feedback

[The worker's projection order](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/quantize_finetune_llama.py#L76-L96) is value, query, key, attention output, up, gate and down, consistent with [Appendix §A.3.5, p. 17](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=17). These are seven separate fits. [Each projection gets random signs on both axes](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L108-L128). The same lines expand the triangular input moment, add a mean outer product only if the file contains a mean and call [diagonal regularization](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/math_utils.py#L44-L49), adding 1% of the mean diagonal by default.

**Main body.** [§2.1, p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=3) transforms both axes of the weight while conjugating the input moment with the input-side transform. For the example without tensor-parallel splitting, the following two pairs of Hadamard transforms share `SU`.

[lib/algo/finetune.py, L174–L182](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L174-L182) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
            Wr = utils.matmul_hadUt(
                utils.matmul_hadUt(W.T.to(device) * SV).T * SU)
            HRr = utils.matmul_hadUt(
                utils.matmul_hadUt(HR.to(device) * SU).T * SU)
            
            Wscale = Wr.square().mean().sqrt() / (
                cb.lut.to(torch.float64).square().mean().sqrt().float() *
                args.scale_override)
            Wr /= Wscale
```

The normalization puts the target RMS at 0.9 times the expanded codebook RMS. [The factorization](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/math_utils.py#L14-L41) takes a Cholesky factor, right-normalizes its block columns by their diagonal blocks and installs identity diagonal blocks. [The caller](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L184-L188) zeros the resulting diagonal and hands the strictly lower block factor to LDLQ.

[lib/algo/ldlq.py, L48–L52](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/ldlq.py#L48-L52) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
        for i in reversed(range(buf_size)):
            WXWX = b_Wr_T[args.td_y * i : args.td_y * (i + 1)] + \
                b_L[args.td_y * (i + 1):, L_offset + args.td_y * i : L_offset + args.td_y * (i + 1)].T @ \
                (b_Wr_T[args.td_y * (i + 1):] - b_hatWr_T[args.td_y * (i + 1):]) + \
                b_prod[args.td_y * i : args.td_y * (i + 1)]
```

[The implementation](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/ldlq.py#L16-L47) traverses the transposed weight from the final input columns to the first, in buffers of 128 columns. The current 16-column target combines its own weight, errors from columns already quantized within that buffer and a cached contribution from completed buffers. [The cache update](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/ldlq.py#L74-L80) includes each completed buffer once. This implements the feedback in [Appendix Algorithm 5, p. 17](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=17).

[lib/algo/ldlq.py, L54–L61](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/ldlq.py#L54-L61) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
                WXWXshape = WXWX.shape
                thing = WXWX.T.reshape(-1, trellissz)
                if for_kernel:
                    thing = thing[..., _PERMUTE]
                q_out = cb.quantize(thing)
                if for_kernel:
                    thing = q_out[0][..., _INV_PERMUTE].reshape(
                        WXWXshape[1], WXWXshape[0])
```

[The fixed 256-position permutation](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/ldlq.py#L10-L13) orders values for the specialized kernel. Its inverse restores the reconstructed matrix for subsequent feedback while [the discrete path remains in traversal order](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/ldlq.py#L62-L67). This permutation can change which values are neighbors and therefore which paths are good approximations.


## 4. Find one closed walk for each tile

**Main body.** [§§2.3 and 3.1, pp. 3–4](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=4) impose the bitshift transition. A candidate state's high twelve bits must equal its predecessor's low twelve. The search [enumerates possible predecessor prefixes](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L174-L185). All sixteen states with the same high twelve bits therefore share the same set of eligible predecessors.

[lib/codebook/bitshift.py, L205–L212](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L205-L212) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
        state_err = (self.recons_state -
                     thing.unsqueeze(-1)).square().sum(dim=0)
        cand_cost = torch.gather(
            cost.unsqueeze(-2).expand(-1, self.state_cand.shape[1], -1), -1,
            self.state_cand.expand(len(cost), -1, 2**(self.K * self.V)))
        best = torch.min(cand_cost, dim=-1)
        cost = state_err + best.values.unsqueeze(-1).expand(
            -1, -1, 2**(self.K * self.V)).reshape(state_err.shape)
```

The local term is the squared distance from the target pair to a state's reconstructed pair. The minimum previous cost for each overlap is reused for its sixteen possible continuations. [The search stores a predecessor for each overlap at each step](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L213-L241) and [backtracks from the minimum terminal cost](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L249-L259). [A batching wrapper](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L261-L281) pads the number of independent tiles and removes the padding after the search.

[§3.2, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=6) and [Algorithm 4, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=8) address the extra twelve bits that an open path would need. They select a boundary condition with a preliminary search.

[lib/codebook/bitshift.py, L284–L290](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L284-L290) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
        X = X.T.contiguous().to(torch.float16)
        T = X.shape[0]
        roll_X = torch.roll(X, T // (2 * self.V) * self.V, 0)
        state = self.quantize_seq(roll_X, overlap=None)
        overlap = state[T // (2 * self.V)] >> self.K * self.V
        state = self.quantize_seq(X, overlap=overlap)
        hatX = self.recons(state).transpose(0, 1).reshape(X.shape)
```

For the example this rolls the 256 scalars by 128, runs an unrestricted search, takes the high twelve bits of pair-state number 64 in zero-based indexing and searches the **original** order with that overlap fixed. [The initial mask](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L225-L231) permits the prescribed high bits. [The terminal mask](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L243-L247) demands the same low bits. Viterbi is exact conditional on this overlap and the additive tile objective. Choosing that overlap with one rotated trial is the approximation.

## 5. Store the circular path and reconstruct the layer

[The packer](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L294-L315) writes the full starting state and appends four low bits for every later pair, checking adjacent overlaps. The open representation takes 16 + 127 × 4 = 524 bits. The agreed boundary enables the following truncation.

[lib/codebook/bitshift.py, L317–L321](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L317-L321) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
        bf = bf[:, :-(self.L - self.K * self.V)]
        pad_amt = math.ceil(
            T * self.K * self.V / 16) * 16 - T * self.K * self.V
        bf = torch.nn.functional.pad(bf, (0, pad_amt)).reshape(
            -1, (T * self.K * self.V + pad_amt) // 16, 16)
```

[The output words](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L323-L327) hold 32 unsigned 16-bit values per tile in this example. [The generic decoder](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L329-L353) restores the missing tail from the prefix and extracts the overlapping windows. For the supported kernel configuration [the writer also interleaves bytes across tile pairs](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L190-L203). This second reordering must be taken into account before treating the serialized words as individual tile streams.

[The diagnostic](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L221-L229) reports the Eq. (1) trace divided by the original response energy, with both expressed in rotated coordinates. [Each projection file](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L231-L257) contains the packed path, sign vectors, scale, proxy error, table and parallelism metadata.

**Main body.** [§4.2, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=8) describes tuning the table and still-unquantized weights blockwise. The example separates two kinds of fitting. [The first command](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/example.sh#L16-L30) omits [the opt-in table flag](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/quantize_finetune_llama.py#L50-L54). [The replacement module](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L263-L281) therefore chooses `train-fixW`, which [caches a dense reconstructed weight](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/linear/quantized_linear.py#L111-L132).

[lib/algo/finetune.py, L299–L305](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L299-L305) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
            q_linear.SU = nn.Parameter(q_linear.SU, requires_grad=True)
            q_linear.SV = nn.Parameter(q_linear.SV * Wscale,
                                       requires_grad=True)

        if q_linear.tlut is not None:
            q_linear.tlut.copy_(cb.tlut.data)
            q_linear.tlut.requires_grad = args.ft_train_lut
```

[The decoder fit after each replacement](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L307-L314) optimizes the decoder's trainable parameters, including the two vectors and remaining unquantized projections. [Adam minimizes hidden-state MSE](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L40-L63) and [restores the best validation state](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L65-L87). The blockwise example keeps the lookup table fixed. [Final projection writes](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L319-L343) retain the path and replace the fitted continuous data.

## 6. Convert, distill and check which parameters receive a gradient

[The converter](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/hfize_llama.py#L61-L120) restores layer norms and loads the seven projection files. [The unpack helper](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/data_utils.py#L281-L307) copies the packed path and table, and folds the scalar into the output vector for the ordinary case. [Saving and reloading](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/hfize_llama.py#L124-L131) uses [a Llama implementation selected by the `quip_params` config](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/unsafe_import.py#L13-L28).

[The end-to-end command](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/example.sh#L35-L36) asks for four epochs, 640 development examples including 128 validation examples, batches of two and updates every four batches. It **does** pass `--ft_train_lut`.

[quantize_llama/finetune_e2e_llama.py, L94–L102](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/finetune_e2e_llama.py#L94-L102) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
    for name, module in quant_model.named_modules():
        if isinstance(module, QuantizedLinear):
            module.SU = nn.Parameter(module.SU.float(), requires_grad=True)
            module.SV = nn.Parameter(module.SV.float(), requires_grad=True)
            if module.tlut is not None and args.ft_train_lut:
                module.tlut.requires_grad = True
            if args.ft_train_lut:
                module.mode = 'train-recons'
                glog.info('overriding ft_prefetch_trellis')
```

[The full-precision process](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L351-L373) supplies softmax distributions at every position except the last. [The student](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L385-L413) minimizes cross-entropy against those distributions. [The best validation state is restored](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/algo/finetune.py#L415-L436) before [the final model is saved](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/quantize_llama/finetune_e2e_llama.py#L113-L120).

**Gradient boundary.** Setting the table parameter's flag alone cannot establish that the table changes. The chosen [kernel eligibility test](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/kernel_check.py#L1-L14) succeeds for these dimensions. For many input rows [the reconstruction path calls a custom autograd function](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L450-L457). Its [forward](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L476-L489) receives the expanded lookup table last.

[lib/codebook/bitshift.py, L501–L505](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L501-L505) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
        hatW = decode_compressed(L, tlut_bits, K, int(math.log2(V)),
                                 m, n, trellis.view(-1), lut.T)
        
        grad_input = grad_output.to(hatW.dtype) @ hatW
        return grad_input, None, None, None, None, None, None, None, None
```

The backward supplies only an input gradient. Furthermore [the symmetric table expansion](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L72-L80) runs under `torch.no_grad()`. In this revision the example's reconstruction path therefore does not supply a loss gradient to the hybrid table. This limits the correspondence with the paper's table tuning claim. Gradients can still reach the channel vectors and other trainable model parameters.

## 7. Distinguish prompt processing from single-token decoding

[The forward method](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L428-L441) flattens all leading input axes, multiplies by `SU`, applies the input Hadamard transform and divides by a [fixed internal scale of 32](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L370-L376). The branch condition counts **flattened rows**.

[lib/codebook/bitshift.py, L443–L448](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L443-L448) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```python
            if bs == 1 and self.has_kernel:
                wrapper = getattr(
                    torch.ops.quip_lib,
                    f"decompress_matvec_qtip_{m}_1_{x.numel()}_{self.cb.K}")

                x = wrapper(trellis, x, self.cb.tlut)
```

For one row with the supported hybrid format, the wrapper name includes the matrix shape and bit rate. [The extension registers specific shapes](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/__init__.py#L1-L34) and [passes the packed stream and compact table to CUDA](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/__init__.py#L70-L92). [The decoder extracts overlapping state windows at the rate-specific stride](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/qtip-kernels/src/inference.cu#L339-L346).

[qtip-kernels/src/inference.cu, L348–L354](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/qtip-kernels/src/inference.cu#L348-L354) · commit `e90c6688c8dfae326a3a81b5eb032db7c6680ec0`

```cuda
                        static_assert(L==16);
                        idx = idx * (idx+1);
                        uint32_t masked_idx = ((idx & 0b0111111111000000) | (laneId << 1)); // this /2 will not be elided automatically
                        __builtin_assume(masked_idx % 2 == 0);
#define DO_LUT
#ifdef DO_LUT
                        reg_w.f16x2[j] = smem_codebook[masked_idx/2];
```

[Sign correction and tensor-core multiplication](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/qtip-kernels/src/inference.cu#L357-L373) follow directly. For multiple rows the [tensor decoder](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/utils/kernel_decompress.py#L19-L55) restores the tile layout, wraps the stream and constructs a dense matrix for multiplication. [The generic fallback and final transform](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/lib/codebook/bitshift.py#L458-L472) cover other formats and restore the output basis and scale. A one-sequence [perplexity evaluation](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/eval/eval_ppl.py#L37-L65) still processes a whole window, so it need not use the one-row kernel exercised by [single-token generation](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/eval/interactive_gen.py#L43-L50).

**Inference boundary.** [§4.3, p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=9) times fused matrices. [The README](https://github.com/Cornell-RelaxML/qtip/blob/e90c6688c8dfae326a3a81b5eb032db7c6680ec0/README.md#L40-L51) explicitly identifies the generation script as unfused. The source establishes a packed path and a dedicated single-row kernel for supported shapes. This inspection does not reproduce the fused throughput measurements, train the model or validate the external Hessian files.
