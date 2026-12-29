# DFloat11 | What survives an eleven-bit average?

**Tianyi Zhang et al.** *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf) · [Pinned source](https://github.com/LeanModels/DFloat11/tree/457733886ce6ebc6d8dda1621fad1ffa2661e028)

The reported eleven bits describe an average over encoded weights. Each multiplication still receives a reconstructed BF16 operand. The lossless mechanism concerns the weight representation. Task accuracy, equality of generated sequences and speed at a given batch size require distinct tests.

**Source boundary.** The checkout is `ptq/codebases/git-clones/LeanModels/DFloat11/457733886ce6ebc6d8dda1621fad1ffa2661e028` at commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`. The release includes a general compressor, a concrete FLUX.1 compression example and a language-model benchmark. The walkthrough follows the shared format from encoding through the README's Qwen3-8B loading path. Appendix H's INT8 experiment has a different evidence boundary.

## 1. The encoder preserves every sign and fraction bit

**Main body.** Section 2.2, Equation (2) and Figure 2 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=4)) estimate about 2.6 bits of entropy in the eight-bit exponent. The sign and seven fraction bits are close to their full capacity. The practical format uses an exponent stream plus a separate byte per weight.

The compressor matches module names against regular expressions, checks BF16 dtype, and flattens the requested weights in order. It deletes each selected weight attribute as it goes ([dfloat11/dfloat11.py, L496–L526](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L496-L526), [dfloat11/dfloat11.py, L528–L550](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L528-L550)). An embedding or single linear layer can stand alone. A composite module uses the supplied list of attribute paths. The FLUX example groups multiple projections in each transformer block ([README.md, L157–L161](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/README.md#L157-L161), [examples/compress_flux1/compress_flux.py, L42–L79](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/examples/compress_flux1/compress_flux.py#L42-L79)). Its list illustrates the format, without establishing the exact projection list of any Llama checkpoint.

[dfloat11/dfloat11_utils.py, L173–L178](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L173-L178) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
def encode_weights(weights, codec, bytes_per_thread, threads_per_block):
    split_positions = torch.cumsum(torch.LongTensor(list(map(lambda x: x.numel(), weights))), dim=0)[:-1]
    W_combined = torch.cat(weights).view(torch.int16)

    exponent_8bits = ((W_combined >> 7) & 0xFF).to(torch.uint8)
    other_8bits    = ((W_combined >> 8) & 0x80 | (W_combined & 0x7F)).to(torch.uint8)
```

The integer view preserves the underlying bits. The exponent occupies positions 7 through 14. The other byte keeps the original sign in position 7 and the fraction in positions 0 through 6. For example, the BF16 word `0xBF80` (−1) yields exponent `0x7F` and side byte `0x80`. There is no rounding scale. The split positions identify the boundaries of the original matrices in the flattened sequence.

## 2. An eight-bit table can describe a longer code

**Main body.** Section 2.3.1 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=5), [p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=6)) replaces a large direct table with a hierarchy of 256-entry rows. Each row consumes up to one byte. A final length row tells the decoder how far to advance after recognizing an exponent.

[dfloat11/dfloat11.py, L552–L558](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L552-L558) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
                _codec, _counter = get_codec(torch.cat(weights))
                codec, _, table = get_32bit_codec(_counter)
                codec.print_code_table()

                luts = get_luts(table)

                encoded, other_8bits, output_positions, gaps, split_positions = encode_weights(weights, codec, bytes_per_thread, threads_per_block[0])
```

The histogram spans the weights of each matched module ([dfloat11/dfloat11_utils.py, L24–L34](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L24-L34)). If the longest code exceeds 32 bits, the builder repeatedly assigns a count of one to a growing set of least frequent symbols and rebuilds the table until its maximum length fits ([dfloat11/dfloat11_utils.py, L37–L65](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L37-L65)). This changes the model of frequency used to choose lengths. It leaves the exponent symbols themselves intact.

[dfloat11/dfloat11_utils.py, L88–L94](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L88-L94) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
                if bin_val.startswith(p):
                    if (bits - 1) // 8 == pl:
                        dict_key = int(bin_val[(pl * 8):].ljust(8, '0'), 2)
                        dict_value = key
                    else:
                        dict_key = int(bin_val[(pl * 8):(pl * 8 + 8)], 2)
                        dict_value = 256 - prefixes.index(bin_val[:(pl * 8 + 8)])
```

A leaf stores the exponent. A continuation stores 256 minus a table index. The builder fills each row, then appends code lengths indexed by symbol ([dfloat11/dfloat11_utils.py, L68–L80](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L68-L80), [dfloat11/dfloat11_utils.py, L96–L115](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L96-L115)). The decoder interprets values 240 through 255 as continuations at intermediate levels.

[dfloat11/decode.cu, L104–L111](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L104-L111) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```cpp
    while (free_bits < 32) {
        decoded = __ldg(&luts[long_buffer >> 56]);
        if (decoded >= 240) {
            decoded = __ldg(&luts[256 * (256 - decoded) + ((long_buffer >> 48) & 0xff)]);
            if (decoded >= 240) {
                decoded = __ldg(&luts[256 * (256 - decoded) + ((long_buffer >> 40) & 0xff)]);
                if (decoded >= 240) {
                    decoded = __ldg(&luts[256 * (256 - decoded) + ((long_buffer >> 32) & 0xff)]);
```

This design depends on the observed exponent alphabet and table count. The paper reports only four to eight compact tables and reserves extreme exponents absent from its LLM weights. BF16 dtype alone does not guarantee those distributional conditions. A direct check against the original values is particularly useful when transferring the compressor to other models.

## 3. Two small arrays make independent threads possible

**Main body.** Section 2.3.2 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=6)) assigns a code to the thread owning the byte region where it starts. A 32-bit code can cross the boundary by at most 31 bits. Five bits therefore suffice to indicate how far the next thread must skip.

[dfloat11/dfloat11.py, L44–L46](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L44-L46) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
version = '0.5.0'
bytes_per_thread = 8
threads_per_block = (512, )
```

With these defaults a thread owns 64 bits of exponent stream and a block owns 4,096 bytes. The encoder checks for a newly entered thread or block **before** appending the next symbol.

[dfloat11/dfloat11_utils.py, L128–L133](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L128-L133) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
    for s in tqdm(data):
        if total_size // (8 * bytes_per_thread) + 1 > len(gaps):
            gaps.append(total_size - total_size // (8 * bytes_per_thread) * (8 * bytes_per_thread))

        if total_size // (8 * bytes_per_thread * threads_per_block) + 1 > len(output_positions):
            output_positions.append(element_count)
```

For a code starting at bit 61 and ending just before bit 69, the first thread owns the symbol and the next thread skips five bits. A block boundary also needs the number of elements already encoded. The encoder packs the gaps, pads to whole thread blocks and appends the total element count as the final position ([dfloat11/dfloat11_utils.py, L135–L170](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L135-L170)).

The checkpoint carries all six components below. The module's compression-factor printout includes the stream, side bytes, block positions and gaps. It omits the lookup tables and split positions ([dfloat11/dfloat11_utils.py, L180–L187](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11_utils.py#L180-L187)). For exact file-size accounting the remaining uncompressed model tensors and file overhead also matter.

[dfloat11/dfloat11.py, L593–L598](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L593-L598) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
                sub_module.register_buffer('luts', luts)
                sub_module.register_buffer('encoded_exponent', encoded)
                sub_module.register_buffer('sign_mantissa', other_8bits)
                sub_module.register_buffer('output_positions', output_positions.view(torch.uint8))
                sub_module.register_buffer('gaps', gaps)
                sub_module.register_buffer('split_positions', split_positions)
```

The writer records the geometry and matching patterns in its configuration ([dfloat11/dfloat11.py, L606–L636](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L606-L636)). For the optional round trip, enabled by default in the general API, it launches the GPU decoder and checks elementwise BF16 equality against the concatenation ([dfloat11/dfloat11.py, L560–L591](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L560-L591)). This check verifies numerical equality of the selected weights. It does not compare the underlying words for cases such as signed zero, where numeric equality can hide different bit patterns.

## 4. Reload installs a pre-hook, and the pre-hook launches PTX

**Main body.** Section 2.3.3 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=6)) groups projections so that a single decompression launch can supply a whole transformer block. The README's language-model example starts from a compressed checkpoint.

[README.md, L92–L96](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/README.md#L92-L96) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --model_name_or_path DFloat11/Qwen3-8B-DF11 \
  --prompt "Question: What is a binary tree and its applications? Answer:" \
  --num_tokens 512 \
  --batch_size 1
```

The driver selects FlashAttention 2 if available and calls `DFloat11Model.from_pretrained` unless the BF16 flag is set ([inference.py, L19–L38](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/inference.py#L19-L38)). The loader resolves the supplied path, creates the BF16 model from configuration under disabled weight initialization, ties weights and enters evaluation mode ([dfloat11/dfloat11.py, L385–L390](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L385-L390), [dfloat11/dfloat11.py, L409–L426](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L409-L426)). It reads the saved geometry, loads safetensors and copies ordinary parameters. For an encoded exponent stream it registers a forward pre-hook, removes the corresponding weight attributes and remembers where each reconstructed matrix belongs ([dfloat11/dfloat11.py, L200–L230](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L200-L230), [dfloat11/dfloat11.py, L253–L298](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L253-L298)).

[dfloat11/dfloat11.py, L39–L40](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L39-L40) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
ptx_path = pkg_resources.resource_filename("dfloat11", "decode.ptx")
_decode = cp.RawModule(path=ptx_path).get_function('decode')
```

The executable is the packaged PTX. Its entry accepts six addresses and three integer arguments ([dfloat11/decode.ptx, L16–L26](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.ptx#L16-L26)), matching the launch in [dfloat11/dfloat11.py, L139–L151](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L139-L151). The 240 threshold and final 16-bit global store are visible in the compiled text ([dfloat11/decode.ptx, L228–L250](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.ptx#L228-L250), [dfloat11/decode.ptx, L905–L913](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.ptx#L905-L913)). The readable CUDA file explains the algorithm. No recompilation or claim of byte-for-byte build equivalence is needed to identify the loaded artifact.

The optional CPU offload path changes the data movement described in Section 2.3.3. It can keep the exponent and sign/fraction streams in host memory and copy them into buffers when the hook runs ([dfloat11/dfloat11.py, L47–L49](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L47-L49), [dfloat11/dfloat11.py, L256–L266](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L256-L266), [dfloat11/dfloat11.py, L119–L128](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L119-L128)). The default is off ([dfloat11/dfloat11.py, L343–L355](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L343-L355)). For ordinary automatic placement the loader uses the grouping metadata to avoid splitting relevant modules across devices ([dfloat11/dfloat11.py, L452–L465](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L452-L465)).

## 5. The first pass counts, the second restores the words

The CUDA source stages eight owned bytes and up to four extra bytes for lookahead ([dfloat11/decode.cu, L35–L78](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L35-L78)). It extracts the five-bit offset, shifts the input into place and follows table references, advancing by the decoded symbol length ([dfloat11/decode.cu, L85–L101](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L85-L101), [dfloat11/decode.cu, L104–L144](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L104-L144)). During this pass each thread counts its output symbols.

[dfloat11/decode.cu, L146–L150](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L146-L150) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```cpp
    if (THREAD_ID == 0) {
        accumulators[0] = position_offsets[BLOCK_ID] + thread_counter;
    } else {
        accumulators[THREAD_ID] = thread_counter;
    }
```

The first thread incorporates the absolute block position. An upward reduction, root reset and downward sweep produce an exclusive prefix sum. The kernel restores the first and next block boundaries explicitly and bounds each thread's output by the total element count ([dfloat11/decode.cu, L154–L181](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L154-L181)). The second pass restarts the same stream at the same gap.

[dfloat11/decode.cu, L207–L210](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L207-L210) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```cpp
        buffer[8] = sign_mantissa[output_idx];
        buffer[9] = (buffer[8] & 128) | (decoded >> 1);
        buffer[8] = (decoded << 7) | (buffer[8] & 127);
        write_buffer[output_idx - write_offset] = short_buffer;
```

The top seven exponent bits join the sign in the high byte. The lowest exponent bit joins the fraction in the low byte. In the earlier −1 example these produce `0xBF` and `0x80`. The kernel performs the same reconstruction after refilling the bit buffer and writes the block out cooperatively ([dfloat11/decode.cu, L218–L252](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/decode.cu#L218-L252)).

After decoding, a single linear layer or embedding receives a reshape. A composite module receives views at its saved boundaries ([dfloat11/dfloat11.py, L154–L166](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L154-L166)).

[dfloat11/dfloat11.py, L164–L166](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L164-L166) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
            weights = torch.tensor_split(reconstructed, module.split_positions)
            for sub_module, weight in zip(module.weight_injection_modules, weights):
                sub_module.weight = weight.view(sub_module.out_features, sub_module.in_features)
```

The paper describes discarding reconstructed weights after use. The implementation retains a reusable BF16 allocation per device. A sufficiently large allocation returns a slice, while a larger request replaces the manager's entry ([dfloat11/dfloat11.py, L78–L100](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L78-L100), [dfloat11/dfloat11.py, L131–L139](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/dfloat11/dfloat11.py#L131-L139)). A later decode can overwrite the same storage. This explains how successive blocks can reuse memory and why peak device usage includes a reconstruction workspace.

## 6. What the benchmark measures

Tables 1–2 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=7)) report model sizes and task metrics. Figure 6 ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=9)) separately measures the amortization of decompression over increasing token batches. The driver warms up with a different prompt, seeds generation, repeats the requested input and resets peak memory statistics ([inference.py, L41–L63](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/inference.py#L41-L63)).

[inference.py, L66–L74](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/inference.py#L66-L74) · commit `457733886ce6ebc6d8dda1621fad1ffa2661e028`

```python
    with torch.no_grad():
        start_time = time.time()
        output = model.generate(
            **inputs,
            max_new_tokens=args.num_tokens,
            do_sample=True,  # Enables sampling; set to False for greedy
        )
        torch.cuda.synchronize()
        end_time = time.time()
```

The timed call includes prompt processing and sampled generation. The printed rate uses the requested maximum number of tokens times batch size, so early stopping can overstate realized tokens per second. The reported peak sums per-device allocation peaks ([inference.py, L77–L97](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/inference.py#L77-L97)). This one run does not isolate the ten-run component averages in Figure 6.

Appendix H, Table 6 ([p. 20](https://proceedings.neurips.cc/paper_files/paper/2025/file/8e8b4449c80879215ff2ee47b6dd01a6-Paper-Conference.pdf#page=20)), reports Llama-3.1-8B-Instruct losses of 4.00 points on MATH Hard and 1.12 on GPQA CoT under INT8. The driver offers DF11 and BF16 branches ([inference.py, L9–L17](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/inference.py#L9-L17), [inference.py, L26–L38](https://github.com/LeanModels/DFloat11/blob/457733886ce6ebc6d8dda1621fad1ffa2661e028/inference.py#L26-L38)). The release inspected here supplies no corresponding INT8 evaluation path. The unsigned bytes in the compressed checkpoint are storage for a reversible representation.

**Verification limits.** The source, PTX entry and selected compiled operations were inspected statically. The bit example is arithmetic. No model was loaded, compressed or benchmarked, and the optional GPU round trip, published accuracy results and INT8 settings remain unverified.
