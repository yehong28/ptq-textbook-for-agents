# MatGPTQ · One parent weight matrix for multiple inference widths

**MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models**  
[OpenReview Y6SR8urjb1](https://openreview.net/forum?id=Y6SR8urjb1) · [Local manuscript](https://openreview.net/pdf?id=Y6SR8urjb1) · [IST-DASLab/MatGPTQ](https://github.com/IST-DASLab/MatGPTQ/tree/68ac12be3c8740bca97a3af08fc38160e56d5fc8) · [Local checkout](https://github.com/IST-DASLab/MatGPTQ/tree/68ac12be3c8740bca97a3af08fc38160e56d5fc8)

**Input and output.** Starting with a pretrained causal model and a calibration token stream, fit one unsigned byte per selected weight. Each output row shares one scale and zero point across 128 ordered input columns and across all widths. A smaller model reads the leading bits of each byte. The fit uses the errors at 3, 4 and 8 bits together to decide how later columns should change.

| Steps | Computation | State passed on |
|---|---|---|
| [1–2](#step-01) | Joint objective and midpoint decoder | Shared interpretation of every byte |
| [3–8](#step-03) | Launch, data and forward hooks | A Gram matrix for each projection |
| [9–13](#step-09) | Repair, permutation and factorization | Ordered weights, search diagonal and upper factor |
| [14–19](#step-14) | Grid fit, byte selection and feedback | Parent codes and group parameters |
| [20–22](#step-20) | Save, install and replay | Files and next-block inputs |
| [23–29](#step-23) | Dense, Transformers and vLLM loading | A dense matrix or resident prefix |
| [30–34](#step-30) | Pack tiles, planes and metadata | CUDA operator arguments |
| [35–38](#step-35) | Select kernel and split | Reduction order |
| [39–44](#step-39) | Convert, multiply and reduce | Token-major output |
| [45–46](#step-45) | Run the two demo callers | Cache positions or chat history |

**Reading convention.** Paper line ranges count physical lines of the local text, including the manuscript’s printed line-number rows. The three numbered modifications in §3.2 are main-body prose. The detailed algorithms in Appendix A.2 are outside the paper account here. Section 4 has three unnumbered components. Code ranges are inclusive, relative to the checkout at local HEAD `68ac12be3c8740bca97a3af08fc38160e56d5fc8`. Each fence preserves one continuous source range, including indentation. Adjacent fences can follow a call into another file. The spelling `quant_utils_matgpqt.py` is the release’s own.

**Execution order.** Steps 6–8 collect activations, then steps 9–21 run per selected projection. Within a projection, steps 14–16 run once per group and steps 17–19 run per column, with the trailing update once per block. Step 22 advances the transformer block. Steps 23–28 describe alternative loaders. Only the packed paths continue through the CUDA multiply.

<a id="step-01"></a>

## 01 · Define one reconstruction problem across widths

**Main body**

§3.2, Eqs. (4)–(5), p. 5 (lines 552–581). Let $W\in\mathbb R^{M\times N}$ be a projection and $X\in\mathbb R^{N\times L}$ the corresponding calibration tokens as columns. Eq. (4) chooses a single code matrix with fixed group metadata. With the squared norm written as a sum over tokens and output rows, Eq. (5) shares the parent integers $Q$, scales $s$ and zero points $z$ across reconstructions $D_r$ and optimizes

$$
\min_{Q,s,z}\ \sum_{r\in R}\lambda_r\left\|(D_r(Q;s,z)-W)X\right\|_F^2 .
$$

§5.2 (lines 717–720, 1056–1064, 1105–1110) uses asymmetric quantization, $c=8$, $R=\{3,4,8\}$ and describes 6 bits as interpolation. The main body leaves the numerical $\lambda_r$ to Appendix D.

**Code**

The launcher pairs widths and weights by position. The entry point validates distinct widths and the maximum, builds a dictionary and selects the joint fitter. For each projection the handle takes its own maximum from the options.

`scripts/run_matgptq.sh:L9-L12` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
BITS_LIST="3 4 8"
BITS_WEIGHTS="1 2 4"  # one weight per bitwidth, in the order of BITS_LIST
MASTER_BITWIDTH=8
GROUP_SIZE=128
```

`quant.py:L124-L132` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    elif args.method == "matgptq":
        assert args.master_bitwidth, "Specify the master bitwidth for MatGPTQ."
        assert len(args.bitwidth_options) > 0, "Specify the bitwidth options for MatGPTQ."
        assert len(args.bitwidth_weights) == len(args.bitwidth_options), "Give one bitwidth weight per bitwidth option."
        assert len(set(args.bitwidth_options)) == len(args.bitwidth_options), "Bitwidth options must be unique."
        assert args.master_bitwidth == max(args.bitwidth_options), f"Master bitwidth {args.master_bitwidth} must be the maximum of bitwidth_options {args.bitwidth_options}."

        # in the order of --bitwidth_options; MatGPTQ weights the propagated residual and the scale search with them
        args.bitwidth_weights = dict(zip(args.bitwidth_options, args.bitwidth_weights))
```

`quant.py:L135-L150` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        quant_method = MatGPTQ
        quant_kwargs = dict(
            rel_damp=args.rel_damp,
            block_size=args.block_size,
            perchannel=args.perchannel,
            group_size=args.group_size,
            sym=args.sym,
            act_order=args.act_order,
            bitwidth_options=args.bitwidth_options,
            bitwidth_weights=args.bitwidth_weights,
            scale_search=args.scale_search,
            scale_search_grid=args.scale_search_grid,
            scale_search_zero_grid=args.scale_search_zero_grid,
            scale_search_maxshrink=args.scale_search_maxshrink,
            scale_search_normalize=args.scale_search_normalize,
        )
```

`src/mat_gptq.py:L40-L47` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        assert max(bitwidth_options) <= 8, "Master bitwidth cannot exceed 8 bits."
        self._validate_layer(layer)
        self.layer = layer
        self.W = self.layer.weight
        self.d_row, self.d_col = model_utils.get_number_of_rows_and_cols(layer)
        self.master_bitwidth = max(bitwidth_options)
        self.bitwidth_options = bitwidth_options
        self.bitwidth_weights = bitwidth_weights
```

**Comparison**

**Same objective and target set.** The actual weights are $\lambda_3=1,\lambda_4=2,\lambda_8=4$. The release approximates the joint problem by a grid search and sequential commitments. Widths 2 and 6 have no terms in this fit. Both can still be decoded.

<a id="step-02"></a>

## 02 · Decode a prefix in parent-code units

**Main body**

§2.2, Eq. (1) (lines 206–215) gives the earlier rounded slice. §3.1, Eq. (3) and its following paragraph (lines 536–549), together with §3.2, Eq. (5), replace that operation. For $q\in\{0,\ldots,2^c-1\}$ and $k=2^{c-r}$,

$$
S'(q,r)=k\lfloor q/k\rfloor,\qquad \delta_r=(k-1)/2,\qquad
D_r(q;s,z)=s\big(S'(q,r)+\delta_r-z\big).
$$

The prefix identifies $k$ consecutive integers. The offset selects their midpoint without a carry, clamp or extra bit.

**Code**

The right shift returns the compact prefix. The second shift restores its significance. Both fitting and dense reconstruction use the following arithmetic, including the parentheses around the adjusted zero.

`src/quant_utils_matgpqt.py:L20-L40` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def matryoshka_slice(x: Tensor, master_bitwidth: int, slice_bitwidth: int):
    """Extract the top slice_bitwidth bits."""
    return x >> (master_bitwidth - slice_bitwidth)


def slice_offset(master_bitwidth: int, slice_bitwidth: int) -> float:
    """Correct truncation bias in master-code units."""
    return (2 ** (master_bitwidth - slice_bitwidth) - 1) / 2


def slice_shift(q, master_bitwidth: int, slice_bitwidth: int):
    """Expand slice codes to master-code units."""
    q_slices = matryoshka_slice(q, master_bitwidth, slice_bitwidth)
    return q_slices << (master_bitwidth - slice_bitwidth)


def dequantize(q, scale, zero, master_bitwidth: int, slice_bitwidth: int):
    q_shifted = slice_shift(q, master_bitwidth, slice_bitwidth)
    offset = slice_offset(master_bitwidth, slice_bitwidth)
    # Fold the offset into zero, as in the kernel.
    return scale * (q_shifted - (zero - offset))
```

**Comparison**

**Same mapping.** At 8 bits the decoder gives $s(q-z)$. At 3, 4 and 6 bits the offsets are $15.5,7.5,1.5$ in parent units. A value already shifted right for the packer must not be treated as a full parent by this helper.

<a id="step-03"></a>

## 03 · Select the model, projections and active fitter options

**Main body**

§§2.1, 2.3 and 5.1–5.2 (lines 198–201, 460–464, 683–686, 715–720, 1063–1064) describe layerwise PTQ of attention and feed-forward projections in instruct models from the Llama 3.1 and Qwen3 families. §5.3 (line 1156) mentions group size 128 for kernels. The main body gives no projection regex, activation sort, computational block size or damping constant for fitting.

**Code**

The example runs one process. Its pattern selects Q, K, V, output, gate, up and down projections under `model.layers`. The embedding and rotary modules precede the blocks. The final norm and language-model head are outside the match. The parsed post-block list is not passed to the quantizer. The launcher omits `--sym` and `--scale_search_normalize`, so both are false. The MatGPTQ branch bypasses standalone GPTQ’s MSE settings.

`scripts/run_matgptq.sh:L3-L8` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"

SEQUENCE_LENGTH=2048
CALIB_DATA="fineweb_edu"

NUM_TOKENS=1048576
```

`scripts/run_matgptq.sh:L15-L45` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
SAVE_DIR=".weights"  # Modify this path to point to your local folder

# For Qwen models, the pre_block_modules should be "model.embed_tokens"
torchrun --nnodes=1 --nproc-per-node=1 --master_port 29500 quant.py \
    --model_name_or_path $MODEL_ID \
    --quantizable_modules '.*layers.*((q|k|v|o|gate|up|down)_proj)$' \
    --pre_block_modules model.embed_tokens model.rotary_emb \
    --block_modules model.layers \
    --post_block_modules model.norm lm_head \
    \
    --calibration_data $CALIB_DATA \
    --calibration_tokens $NUM_TOKENS \
    --calibration_sequence_length $SEQUENCE_LENGTH \
    \
    --method matgptq \
    --master_bitwidth $MASTER_BITWIDTH \
    --bitwidth_options $BITS_LIST \
    --bitwidth_weights $BITS_WEIGHTS \
    --group_size $GROUP_SIZE \
    --perchannel \
    --act_order \
    --scale_search \
    \
    --seed $SEED \
    \
    --verbose \
    \
    --dtype float16 \
    --attn_implementation sdpa \
    \
    --save_dir $SAVE_DIR
```

`quant.py:L36-L39` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--sym", action="store_true", help="Whether to use symmetric quantization")
    parser.add_argument("--perchannel", action="store_true", help="Fit a unique quantizer to each output dim.")
    parser.add_argument("--rel_damp", type=float, default=1e-2)
    parser.add_argument("--block_size", type=int, default=128)
```

`quant.py:L48-L49` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--scale_search_grid", type=int, default=None, help="Number of scale shrink factors tried by --scale_search. Defaults to 32 with --sym, 24 without.")
    parser.add_argument("--scale_search_zero_grid", type=int, default=4, help="Number of zero offsets tried per scale by --scale_search, spread over one step of the coarsest slice. Ignored for symmetric quantization, which has no zero to spend.")
```

`quant.py:L152-L167` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    # Override save dir name
    args.save_dir = os.path.join(args.save_dir, args.model_name_or_path.split("/")[-1])
    quantizer = Quantizer(
        model,
        calibration_data,
        quantizable_modules=args.quantizable_modules,
        pre_block_modules=args.pre_block_modules,
        block_modules=args.block_modules,
        quant_method = quant_method,
        quant_kwargs=quant_kwargs,
        save_dir=args.save_dir,
        device=device,
        cpu_offload_modules=args.cpu_offload_modules,
        cpu_offload_activations=args.cpu_offload_activations,
        verbose=args.verbose,
    )
```

`quant.py:L175` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    quantizer.quantize()
```

`quant.py:L36-L39` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--sym", action="store_true", help="Whether to use symmetric quantization")
    parser.add_argument("--perchannel", action="store_true", help="Fit a unique quantizer to each output dim.")
    parser.add_argument("--rel_damp", type=float, default=1e-2)
    parser.add_argument("--block_size", type=int, default=128)
```

`quant.py:L48-L49` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--scale_search_grid", type=int, default=None, help="Number of scale shrink factors tried by --scale_search. Defaults to 32 with --sym, 24 without.")
    parser.add_argument("--scale_search_zero_grid", type=int, default=4, help="Number of zero offsets tried per scale by --scale_search, spread over one step of the coarsest slice. Ignored for symmetric quantization, which has no zero to spend.")
```

`quant.py:L152-L167` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    # Override save dir name
    args.save_dir = os.path.join(args.save_dir, args.model_name_or_path.split("/")[-1])
    quantizer = Quantizer(
        model,
        calibration_data,
        quantizable_modules=args.quantizable_modules,
        pre_block_modules=args.pre_block_modules,
        block_modules=args.block_modules,
        quant_method = quant_method,
        quant_kwargs=quant_kwargs,
        save_dir=args.save_dir,
        device=device,
        cpu_offload_modules=args.cpu_offload_modules,
        cpu_offload_activations=args.cpu_offload_activations,
        verbose=args.verbose,
    )
```

`quant.py:L175` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    quantizer.quantize()
```

`src/mat_gptq.py:L37` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        scale_search_normalize: bool = False,
```

`src/mat_gptq.py:L48-L63` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        self.rel_damp = rel_damp
        self.block_size = block_size or self.d_col
        self.act_order = act_order
        self.group_size = group_size
        self.scale_search = scale_search
        self.scale_search_zero_grid = scale_search_zero_grid
        self.scale_search_normalize = scale_search_normalize
        # Empirical shrink defaults: symmetric search has no zero adjustment.
        self.scale_search_grid = scale_search_grid or (32 if sym else 24)
        self.scale_search_maxshrink = (
            (0.12 if sym else 0.25)
            if scale_search_maxshrink is None
            else scale_search_maxshrink
        )
        self.quantizer = MatryoshkaQuantizer()
        self.quantizer.configure(bits=self.master_bitwidth, perchannel=perchannel, sym=sym)
```

**Comparison**

**Same coverage and asymmetry, with release-specific choices.** This command fits Llama only. Its comment gives a different pre-block list for Qwen. The 128-column update block and the 128-column metadata group come from independent options that happen to coincide. The search uses 24 scales, four offsets and a minimum multiplier of 0.25.

<a id="step-04"></a>

## 04 · Load the starting weights and tokenizer

**Main body**

§5.1, “Implementation Details” (lines 703–706) identifies PyTorch and Hugging Face. §3.2, Eqs. (4)–(5) presume fixed $W$ and $X$. The main body does not specify the calibration attention backend, tokenizer flags or immutable revisions.

**Code**

With the launcher above, rank 0 uses `cuda:0`, FP16 model weights and SDPA. Both offloading flags and `low_cpu_mem_usage` are absent. No tokenizer override is supplied. The quantization code disables TF32 for matmul and cuDNN. The unconditional `wandb` import is a startup dependency even when logging is disabled. It is absent from the explicit requirements list.

`quant.py:L8` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
import wandb
```

`quant.py:L55-L60` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float16", "float32", "bfloat16"], help="dtype to load the model.")
    parser.add_argument("--seed", default=0, type=int, help="random seed.")
    parser.add_argument("--low_cpu_mem_usage", action="store_true", help="whether to load model with the use of `low_cpu_mem_usage`")
    parser.add_argument("--attn_implementation", type=str, default=None, choices=["eager", "sdpa", "flash_attention_2"], help="Attention implementation for both teacher and student models: eager, sdpa, or flash_attention_2")
    parser.add_argument("--cpu_offload_modules", action="store_true", help="whether to offload modules to CPU.")
    parser.add_argument("--cpu_offload_activations", action="store_true", help="whether to offload activations to CPU.")
```

`quant.py:L70-L78` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    # Distributed init
    if dist.is_available():
        dist.init_process_group(backend="nccl", init_method="env://")
    world_size = dist_utils.get_world_size()
    rank = dist_utils.get_rank()
    # init device
    device = f"cuda:{rank}"
    if args.dtype != "auto":
        args.dtype = getattr(torch, args.dtype)
```

`quant.py:L83-L99` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=args.dtype,
        low_cpu_mem_usage=args.low_cpu_mem_usage,
        attn_implementation=args.attn_implementation,
    )
    dist_utils.print_on_main(model)
    if not args.cpu_offload_modules:
        model = model.to(device)
    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name_or_path, use_fast=False)
    # Load calibration data
    args.calibration_sequence_length = args.calibration_sequence_length or model.config.max_position_embeddings
    calibration_data = get_data(
        args.calibration_data, args.calibration_tokens, args.calibration_sequence_length, tokenizer, train=True, seed=args.seed
    )
```

`src/mat_gptq.py:L15-L16` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

`requirements.txt:L1-L12` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```text
datasets==3.6.0
numpy==2.4.2
pandas==3.0.0
safetensors==0.7.0
tokenizers==0.21.4
torch==2.7.1
tqdm==4.67.2
transformers==4.55.0
triton==3.3.1
lm-eval==0.4.9.1
pytest==9.0.2
matplotlib==3.10.8
```

**Comparison**

**Implementation choices.** Starting from different revisions or changing tokenization or attention arithmetic can change $W$ or the hooked activations. The source pins library versions but passes no model, tokenizer or dataset revision. The seed argument here goes to data selection.

<a id="step-05"></a>

## 05 · Draw separate calibration sequences

**Main body**

§3.2, Eq. (5) (lines 552–581) requires calibration inputs. §5.1 (lines 683–686) refers hyperparameters to Appendix B. The main body does not specify this dataset draw, token budget, segmentation or special-token policy.

**Code**

Provided no local file shadows `fineweb_edu`, the loader selects the first floor-half of the training split before shuffling with seed 0. Each text is tokenized on its own without added special tokens. Truncate it first to the remaining budget, peel off 2,048-token chunks while the remainder is longer, then append the entire remainder. The last chunk may itself have length 2,048. The launcher performs one draw. The additional seeds in its comment are not executed by this command.

`scripts/run_matgptq.sh:L13` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
SEED=0  # seeds the calibration draw; the paper reports 0, 42, 1024, 2026 and 9999
```

`src/data_utils.py:L130-L139` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    # Only FineWeb-Edu uses a token budget; other loaders use fixed-length samples.
    if os.path.isfile(data_name_or_path):
        data = torch.load(data_name_or_path)[:num_tokens // sequence_length]
        data = [sample[:, :sequence_length] for sample in data]
    elif data_name_or_path == "wikitext2":
        data = get_wikitext2(num_tokens // sequence_length, sequence_length, tokenizer, train) 
    elif data_name_or_path == "c4":
        data = get_c4(num_tokens // sequence_length, sequence_length, tokenizer, train)
    elif data_name_or_path == "fineweb_edu":
        data = get_fineweb_edu(num_tokens, sequence_length, tokenizer, train, seed)
```

`src/data_utils.py:L62-L85` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def get_fineweb_edu(num_tokens: int, sequence_length: int, tokenizer: AutoTokenizer, train: bool = True, seed: int = 0):
    print_on_main("Loading FineWeb-Edu v2")
    dataset = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train")
    tokens_to_load = num_tokens
    if train:
        dataset = dataset.select(range(dataset.num_rows//2))
    else:
        dataset = dataset.select(range(dataset.num_rows//2, dataset.num_rows))
    dataset = dataset.shuffle(seed=seed)
    data_iter = iter(dataset)
    data = []
    while tokens_to_load > 0:
        sample = next(data_iter)
        tokenized_sample = tokenizer(sample["text"], return_tensors="pt", add_special_tokens=False).input_ids
        tokenized_sample = tokenized_sample[:, :min(tokenized_sample.shape[1], tokens_to_load)]
        # Split long sequences to avoid discarding tokens and biasing the dataset.
        while tokenized_sample.shape[1] > sequence_length:
            data.append(tokenized_sample[:, :sequence_length])
            tokenized_sample = tokenized_sample[:, sequence_length:]
            tokens_to_load -= sequence_length
        data.append(tokenized_sample)
        tokens_to_load -= tokenized_sample.shape[1]
    print_on_main(f"Total tokens loaded: {sum([sample.shape[1] for sample in data])}")
    return data
```

`quant.py:L100-L104` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    # Take slice (if running on multiple workers)
    if dist_utils.is_dist_available_and_initialized():
        num_seq_per_rank = len(calibration_data) // world_size
        calibration_data = calibration_data[rank * num_seq_per_rank : (rank + 1) * num_seq_per_rank]
    calibration_data = [([], {"input_ids": input_ids}) for input_ids in calibration_data]
```

**Comparison**

**Implementation choice.** The budget is 1,048,576 tokens. Each chunk or short tail becomes a separate `[1,length]` input, with no document joining, padding or explicit attention mask. The single rank retains the entire list. Treating the budget as a count of equal-length windows changes the contexts and hence $X$.

<a id="step-06"></a>

## 06 · Capture the inputs to the first transformer block

**Main body**

§2.1 (lines 198–201) and §3.2, Eqs. (4)–(5) (lines 552–581), require inputs to the layer being fitted. The main body gives no capture algorithm or cache policy.

**Code**

Under no-grad, move the pre-block modules and first block to the chosen device. Save and disable the model’s cache setting when present. Temporarily intercept the first block. Run the ordinary model once per chunk up to this boundary, retaining positional and keyword arguments, then restore the block.

`src/quantizer.py:L47-L67` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    @torch.no_grad()
    def quantize(self):
        device = self.device or next(self.model.parameters()).device
        blocks = self._get_submodule(self.block_modules)
        pre_blocks = [self._get_submodule(module_name) for module_name in self.pre_block_modules]
        blocks[0] = blocks[0].to(device)
        for module in pre_blocks:
            module.to(device)
        if hasattr(self.model.config, "use_cache"):
            use_cache = self.model.config.use_cache
            self.model.config.use_cache = False
        blocks[0] = InputCollector(blocks[0], cpu_offload=self.cpu_offload_activations)
        # TODO: Use a namedtuple.
        for inp_args, inp_kwargs in self.data_loader:
            try:
                self.model(*to(inp_args, device=device), **to(inp_kwargs, device=device))
            except ForwardInterrupt:
                pass
        input_args = blocks[0].input_args
        input_kwargs = blocks[0].input_kwargs
        blocks[0] = blocks[0].module
```

`src/model_utils.py:L89-L95` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
class InputCollector(nn.Module):
    def __init__(self, module: nn.Module, cpu_offload: bool = False):
        super().__init__()
        self.module = module
        self.cpu_offload = cpu_offload
        self.input_args = []
        self.input_kwargs = []
```

`src/model_utils.py:L103-L109` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def forward(self, *input_args, **input_kwargs):
        if self.cpu_offload:
            input_args = to(input_args, device="cpu")
            input_kwargs = to(input_kwargs, device="cpu")
        self.input_args.append(input_args)
        self.input_kwargs.append(input_kwargs)
        raise ForwardInterrupt
```

`src/common_utils.py:L16-L31` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def to(data: Any, *args, **kwargs):
    """Move tensors recursively; adapted from https://github.com/Yura52/delu/blob/main/delu/_tensor_ops.py."""

    def _to(x):
        return to(x, *args, **kwargs)

    if isinstance(data, torch.Tensor):
        return data.to(*args, **kwargs)
    elif isinstance(data, (tuple, list, set)):
        return type(data)(_to(x) for x in data)
    elif isinstance(data, dict):
        return type(data)((k, _to(v)) for k, v in data.items())
    elif dataclasses.is_dataclass(data):
        return type(data)(**{k: _to(v) for k, v in vars(data).items()})
    else:
        return data
```

**Comparison**

**Implementation choice.** The deliberate exception ends each forward before the first block computes. Later passes reuse the original auxiliary arguments, including whatever positional information the base model supplied.

<a id="step-07"></a>

## 07 · Collect every projection’s statistics before replacing any projection in the block

**Main body**

§2.1 (lines 198–201) describes linear layers processed in order. §3.2, Eq. (5), defines $X$ per layer. The main body leaves the timing of intra-block collection unspecified.

**Code**

Visit blocks in order. Intersect the current dotted prefix, class filter and regex. Create one MatGPTQ handle and forward hook per match. Each hook observes the first positional input. Run the entire block for all captured sequences and remove every hook before quantizing the group.

`src/quantizer.py:L76-L94` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        for block_id, block in enumerate(blocks):
            # TODO: Use logging.
            if self.verbose:
                dist_utils.print_on_main(f"Processing {self.block_modules} {block_id}/{len(blocks)}.")
            block = block.to(device)
            layer_prefix = f"{self.block_modules}.{block_id}."
            layers = select_layers(self.model, layer_prefix, self.quantizable_modules, LINEAR_LAYERS)
            handles, hooks = self._prepare_hooks_and_handles(layers)

            for inp_args, inp_kwargs in zip(input_args, input_kwargs):
                out = block(*to(inp_args, device=device), **to(inp_kwargs, device=device))

            for _, h in hooks.items():
                h.remove()

            if dist_utils.is_dist_available_and_initialized():
                dist.barrier()

            self._quant_group(handles)
```

`src/model_utils.py:L82` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
LINEAR_LAYERS = (nn.Linear, _ConvNd)
```

`src/model_utils.py:L117-L125` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    layers = {}
    for layer_name, layer in model.named_modules():
        if (
            isinstance(layer, layer_classes)
            and re.search(layer_regex, layer_name)
            and layer_name.startswith(layer_prefix)
        ):
            layers[layer_name] = layer
    return layers
```

`src/quantizer.py:L122-L139` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def _prepare_hooks_and_handles(self, layers: Dict[str, nn.Module]):
        handles = {}
        hooks = {}
        for layer_name, layer in layers.items():

            def update_handle_hook(name):
                def _hook(_, inp, out):
                    handles[name].update(inp[0])

                return _hook

            handles[layer_name] = self._create_handle(layer)
            hooks[layer_name] = layer.register_forward_hook(update_handle_hook(layer_name))
        return handles, hooks

    def _create_handle(self, layer):
        QUANT_METHOD = self.quant_method
        return QUANT_METHOD(layer, **self.quant_kwargs)
```

**Comparison**

**Implements layerwise calibration with a specific dependency order.** For example, the output projection observes the current block’s original attention computation. The down projection observes its original gate and up projections. Recollecting after replacing Q/K/V or gate/up would change the inputs to those fits.

<a id="step-08"></a>

## 08 · Accumulate a separate FP32 Gram matrix

**Main body**

§3.2 between Eqs. (4) and (5) (lines 563–567) gives $H=2XX^\top$. The same curvature serves all fitted widths.

**Code**

The handle starts with a null matrix and count zero. For a linear input of shape $[B,L,N]$, record $B$ first, flatten tokens to $A$ of shape $[BL,N]$, then cast. With $n$ the previous count, `addmm_` computes $H\gets nH/(n+B)+2A^\top A/(n+B)$.

`src/mat_gptq.py:L67-L69` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        self.H = None
        self.hessian_diag = None
        self.num_samples = 0
```

`src/mat_gptq.py:L78-L87` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    @torch.no_grad()
    def update(self, input: Tensor) -> None:
        """Update the Hessian estimate from layer inputs."""
        batch_size = input.shape[0]
        if self.H is None:
            self.H = torch.zeros(
                (self.d_col, self.d_col), device=input.device, dtype=torch.float32
            )
        if isinstance(self.layer, nn.Linear):
            input = input.reshape(-1, input.shape[-1])
```

`src/mat_gptq.py:L97-L101` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        input = input.float()
        beta = self.num_samples / (self.num_samples + batch_size)
        alpha = 2.0 / (self.num_samples + batch_size)
        self.H.addmm_(input.T, input, beta=beta, alpha=alpha)
        self.num_samples += batch_size
```

`src/mat_gptq.py:L116-L117` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        if dist_utils.is_dist_available_and_initialized():
            dist.all_reduce(self.H, op=dist.ReduceOp.AVG)
```

**Comparison**

**Different normalization.** After $n$ sequences the result is $2XX^\top/n$ up to rounding. Every token enters the numerator once, including tokens in short sequences. There is no separate division by each sequence length. A common factor cancels in ideal relative damping and triangular update ratios, but the fixed repair value in the next step and finite precision can break that invariance. The distributed average is an identity here.

<a id="step-09"></a>

## 09 · Repair inactive channels and keep two curvature objects

**Main body**

§3.2, Eqs. (4)–(5) and modification 1 (lines 563–587), describe Hessian-based compensation and grid fitting. The main body specifies neither the singular-channel policy nor a separate weighting diagonal.

**Code**

Test the diagonal for exact zero. Put 1 on those diagonal entries, clone the diagonal for search and restore the masked search entries to 0. Compute the damping from the repaired diagonal, add it to every diagonal entry, clone the weights into FP32 and zero the corresponding input columns.

`src/mat_gptq.py:L227-L229` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def quantize(self) -> Tensor:
        self.quantization_pre_step()
        return self.step()
```

`src/mat_gptq.py:L118-L129` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        pruned_ids = torch.diag(self.H) == 0
        self.H[pruned_ids, pruned_ids] = 1
        # Score search candidates with the undamped diagonal; pruned channels weigh zero.
        self.hessian_diag = torch.diag(self.H).clone()
        self.hessian_diag[pruned_ids] = 0
        damp = self.rel_damp * torch.diag(self.H).mean()
        self.H[range(self.d_col), range(self.d_col)] += damp
        self.W = self.W.clone().float()
        if isinstance(self.layer, _ConvNd):
            self.W = self.W.flatten(1, -1)
        self.W[:, pruned_ids] = 0
        self.pre_step_completed = True
```

**Comparison**

**Implementation choice.** The full matrix receives $0.01\,\mathrm{mean}(\operatorname{diag}H_{\rm repaired})I$. The vector $h$ used to score grids contains neither that shift nor the sentinel ones. Inactive columns contribute no direct grid cost but their zeroed weights can enter the group extrema. The code applies no final mask to their decoded values.

<a id="step-10"></a>

## 10 · Allocate the checkpoint tensors and order columns

**Main body**

§3.2 (lines 552–567) specifies a fixed order and shared group metadata. The main body leaves the order, dtypes and location of group boundaries open.

**Code**

Set $G=N/128$ for the aligned projections here. Allocate $Q[M,N]$ in uint8 and $s,z[M,G]$ in the layer’s original dtype. Let $P_j$ denote the original index of sorted column $j$. Sort the repaired, damped diagonal descending, then gather the weights on axis 1, both axes of $H$, and the search weights $h$. Rank 0 runs the fit. In the example it is the only rank.

`src/model_utils.py:L128-L129` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def get_number_of_rows_and_cols(layer):
    return layer.weight.shape[0], np.prod(layer.weight.shape[1:])
```

`src/mat_gptq.py:L64-L66` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        self.W_device = self.W.device
        self.W_dtype = self.W.dtype
        self.W_shape = self.W.shape
```

`src/mat_gptq.py:L132-L156` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def step(self) -> Tuple[dict, dict, dict, Optional[Tensor]]:
        d_row, d_col, block_size, device, dtype = (
            self.d_row,
            self.d_col,
            self.block_size,
            self.W_device,
            self.W_dtype,
        )
        group_size = self.group_size or d_col
        num_groups = d_col // group_size

        qweight = torch.empty(d_row, d_col, device=device, dtype=torch.uint8)
        scale = torch.empty(d_row, num_groups, device=device, dtype=dtype)
        zero = torch.empty(d_row, num_groups, device=device, dtype=dtype)

        perm = None
        if self.act_order:
            perm = torch.argsort(torch.diag(self.H), descending=True)
            self.W.data = self.W[:, perm]
            self.H.data = self.H[perm, :][:, perm]
            # Match search weights to the permuted columns.
            self.hessian_diag = self.hessian_diag[perm]

        if dist_utils.is_main():
            w, H_inv_cho = self._prepare()
```

`src/dist_utils.py:L23-L36` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def get_world_size():
    if is_dist_available_and_initialized():
        return dist.get_world_size()
    return 1


def get_rank():
    if is_dist_available_and_initialized():
        return dist.get_rank()
    return 0


def is_main():
    return get_rank() == 0
```

**Comparison**

**Implementation choice.** Groups are contiguous in activation order. The code requests no stable tie order, so equal diagonal entries need the returned permutation for exact replay. The floor division allocates no extra metadata slot for an incomplete group. The released shapes require exact divisibility.

<a id="step-11"></a>

## 11 · Isolate all-zero weight columns and factor the inverse

**Main body**

§3.2 (lines 563–567, 601–605) invokes the shared Hessian and the optimal brain surgeon (OBS) update for the remaining weights. The main body does not give this additional mask or a factorization routine.

**Code**

After sorting, test the entire FP32 column across output rows. Remove both its row and its column from curvature coupling and set its diagonal to exactly 1. Form a Cholesky inverse and factor that inverse again, now with the upper-triangular convention.

`src/mat_gptq.py:L231-L241` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    @torch.no_grad()
    def _prepare(self):
        w = self.W
        zero_cols = torch.nonzero(w.eq(0).all(dim=0))
        H = self.H
        H[zero_cols, :] = 0
        H[:, zero_cols] = 0
        H[zero_cols, zero_cols] = 1
        H = linalg_utils.inv_sym(H)
        H_inv_cho = torch.linalg.cholesky(H, upper=True)
        return w, H_inv_cho
```

`src/linalg_utils.py:L8-L10` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def inv_sym(X: Tensor):
    """Invert a symmetric positive definite matrix via Cholesky."""
    return torch.cholesky_inverse(torch.linalg.cholesky(X))
```

**Comparison**

**Implementation choice.** If $H_{\rm eff}$ denotes the matrix after both masks, $U^\top U=H_{\rm eff}^{-1}$ with $U$ upper triangular. An originally all-zero weight column with nonzero activations keeps its old search weight $h_j$. This second test changes neither $h$ nor $P$. A failed Cholesky has no fallback in this path.

<a id="step-12"></a>

## 12 · Initialize the quantizer before grouped fitting

**Main body**

§3.2, modification 1 (lines 585–587), calls for fitting a shared pair per group. The main body does not mention a preliminary whole-row fit.

**Code**

With no reserved bins the maximum unsigned code is 255. The scale buffer starts at zero. The initial readiness check therefore runs the ordinary per-output-row range fit once. Its active asymmetric branch uses row minima and maxima, substitutes $[-1,1]$ for a constant row and rounds the zero point.

`src/quant_utils_matgpqt.py:L69-L73` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def __init__(self, shape=1):
        super(MatryoshkaQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))
```

`src/quant_utils_matgpqt.py:L83-L88` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        reserved_bins: int = 0,
    ):
        self.bits = bits
        self.maxq = torch.tensor(2**bits - 1 - reserved_bins)
        self.perchannel = perchannel
        self.sym = sym
```

`src/quant_utils_matgpqt.py:L230-L231` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def ready(self):
        return torch.all(self.scale != 0)
```

`src/mat_gptq.py:L158-L166` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
            quantizer = self.quantizer
            if not quantizer.ready():
                # Grouped quantization refits before the first column.
                quantizer.find_params(w, weight=True)

            if not self.group_size:
                self._find_params(w, slice(0, d_col))
                scale[:, 0] = quantizer.scale.flatten()
                zero[:, 0] = quantizer.zero.flatten()
```

`src/quant_utils_matgpqt.py:L93-L100` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def find_params(self, x, weight=False):
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel:
            if weight:
                x = x.flatten(1)
```

`src/quant_utils_matgpqt.py:L112-L127` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        xmin = x.min(1).values
        xmax = x.max(1).values

        if self.sym:
            # Center every channel, including all-positive groups, on zero.
            xmax = torch.maximum(torch.abs(xmin), xmax)
            xmin = -xmax
        tmp = xmin == xmax
        xmin[tmp] = -1
        xmax[tmp] = +1

        self.scale = (xmax - xmin) / self.maxq
        if self.sym:
            self.zero = torch.full_like(self.scale, (self.maxq + 1) / 2)
        else:
            self.zero = torch.round(-xmin / self.scale)
```

`src/quant_utils_matgpqt.py:L137-L141` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        if weight:
            shape = [-1] + [1] * (len(shape) - 1)
            self.scale = self.scale.reshape(shape)
            self.zero = self.zero.reshape(shape)
            return
```

**Comparison**

**Extra initialization.** With group size 128 the ungrouped branch is skipped. The first group replaces these parameters before any byte is chosen. The ordinary fit is not the grid ultimately written for that group.

<a id="step-13"></a>

## 13 · Open a column block and fit its group at the boundary

**Main body**

§3.2, modifications 1–3 (lines 585–605), put the group fit before code choice and error propagation. The main body does not specify which copy of a partially compensated matrix supplies group statistics.

**Code**

For each block $[c_1,c_2)$, clone the current working matrix slice into `w_blk`, allocate a same-shaped error buffer and take the diagonal block of $U$. Index $j=c_1+i$ globally. At a group boundary, call the sliced search with columns of the global `w` and aligned $h$. Copy the winning metadata into the saved arrays.

`src/mat_gptq.py:L168-L182` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
            for c1 in range(0, d_col, block_size):
                c2 = min(c1 + block_size, d_col)
                ncols = c2 - c1
                w_blk = w[:, c1:c2].clone()
                errs = torch.zeros_like(w_blk)
                H_inv_cho_blk = H_inv_cho[c1:c2, c1:c2]
                for i in range(ncols):
                    w_ci = w_blk[:, i]
                    d = H_inv_cho_blk[i, i]

                    if self.group_size and (c1 + i) % group_size == 0:
                        cols = slice(c1 + i, c1 + i + group_size)
                        self._find_params(w[:, cols], cols)
                        scale[:, (c1 + i) // group_size] = quantizer.scale.flatten()
                        zero[:, (c1 + i) // group_size] = quantizer.zero.flatten()
```

`src/mat_gptq.py:L210-L225` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    @torch.no_grad()
    def _find_params(self, w_cols: Tensor, cols: slice) -> None:
        """Fit shared scale and zero for one column group."""
        if not self.scale_search:
            self.quantizer.find_params(w_cols, weight=True)
            return
        self.quantizer.find_params_sliced(
            w_cols,
            self.bitwidth_options,
            self.bitwidth_weights,
            self.hessian_diag[cols],
            grid=self.scale_search_grid,
            zero_grid=self.scale_search_zero_grid,
            normalize=self.scale_search_normalize,
            maxshrink=self.scale_search_maxshrink,
        )
```

**Comparison**

**Same sequence, with precise timing.** Each 128-column group begins at $i=0$ and has already received previous blocks’ corrections. Current column decisions read `w_blk`. The metadata fit reads `w[:, cols]`. If a group started midway through an update block those sources could differ inside a block. The saved FP16 assignments leave the quantizer’s FP32 parameters intact for the decisions below.

<a id="step-14"></a>

## 14 · Enumerate the shared asymmetric grids

**Main body**

§3.2, modification 1 (lines 585–587), says to search candidate $(s,z)$ pairs against every width. The main body refers the algorithm to Appendix A.2 and supplies no endpoint, shrink formula or zero-offset schedule.

**Code**

Compute extrema independently along axis 1 of the compensated $[M,128]$ group. A constant row, even a nonzero one, uses $[-1,1]$. Otherwise keep the actual extrema, including one-sided ranges. The active branch uses `sym=False`.

`src/quant_utils_matgpqt.py:L164-L200` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def find_params_sliced(self, x, bit_options, bit_weights=None, hessian_diag=None,
                           grid=24, zero_grid=4, normalize=False, maxshrink=None):
        """Search shared scale and zero using rounded codes; normalize by default-fit errors."""
        dev = x.device
        self.maxq = self.maxq.to(dev)
        maxq = float(self.maxq)
        master = max(bit_options)
        bw = {b: float((bit_weights or {}).get(b, 1.0)) for b in bit_options}
        h = None if hessian_diag is None else hessian_diag.to(dev).float().view(1, -1)

        xmin, xmax = x.min(1).values, x.max(1).values
        if self.sym:
            # Center all-positive groups on zero too.
            xmax = torch.maximum(xmin.abs(), xmax)
            xmin = -xmax
        flat = xmin == xmax
        xmin = torch.where(flat, -torch.ones_like(xmin), xmin)
        xmax = torch.where(flat, torch.ones_like(xmax), xmax)

        # Search zero over one coarse step; symmetric quantization fixes zero.
        drop = master - min(bit_options)
        step = float(2 ** drop)
        n_zero = zero_grid if (drop > 0 and not self.sym) else 1

        best = torch.full_like(xmin, float("inf"))
        best_scale, best_zero = torch.empty_like(xmin), torch.empty_like(xmin)
        norms = None
        shrink = self.maxshrink if maxshrink is None else maxshrink
        for i in range(grid):
            p = 1.0 - i * (1.0 - shrink) / max(grid - 1, 1)
            scale = (p * (xmax - xmin)) / maxq
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            base = (torch.full_like(scale, (maxq + 1) / 2) if self.sym
                    else torch.round(-p * xmin / scale))
            for k in range(n_zero):
                zero = base + k * step / n_zero
                errs = self._sliced_errors(x, scale, zero, bit_options, h, master, maxq)
```

**Comparison**

**Implementation choice.** For $i=0,\dots,23$ in order, $p=1-i(1-0.25)/23$ and $s=p(x_{\max}-x_{\min})/255$, with fallback 1 if the scale fails the positive test. For each $p$, try $z=\operatorname{round}(-p\,x_{\min}/s)+a$ for $a=0,8,16,24$, in order. The coarsest step is 32. The factor $p$ appears in the numerator too. It cancels algebraically for a valid scale, but cancelling it before floating-point evaluation can change a rounded base. Neither the base nor the shifted zero is clamped.

<a id="step-15"></a>

## 15 · Score provisional codes for every candidate pair

**Main body**

§3.2, Eq. (5) and modification 1 (lines 563–587), give the output-space objective and the multi-width grid search. The main body leaves the provisional encoding and diagonal approximation unspecified.

**Code**

Broadcast each candidate pair as $[M,1]$. Round the entire expression `x / s + z` to nearest with ties to even, clamp to $[0,255]$ and cast to unsigned bytes. Reuse those provisional bytes for 8, 4 and 3 bits in that order. Multiply squared residuals elementwise by $h[1,128]$ before summing columns.

`src/quant_utils_matgpqt.py:L152-L162` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def _sliced_errors(self, x, scale, zero, bit_options, h, master, maxq):
        """Return per-row errors by bitwidth for candidate scale and zero."""
        s, z = scale.view(-1, 1), zero.view(-1, 1)
        q = torch.clamp(torch.round(x / s + z), 0, maxq).to(torch.uint8)
        out = {}
        for b in sorted(bit_options, reverse=True):
            d = (x - dequantize(q, s, z, master, b)) ** 2
            if h is not None:
                d = d * h
            out[b] = d.sum(1)
        return out
```

`src/quant_utils_matgpqt.py:L200-L206` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
                errs = self._sliced_errors(x, scale, zero, bit_options, h, master, maxq)
                if norms is None:
                    # First candidate matches find_params; use its errors for normalization.
                    norms = ({b: e.clamp_min(torch.finfo(torch.float32).tiny)
                              for b, e in errs.items()} if normalize
                             else {b: torch.ones_like(e) for b, e in errs.items()})
                err = sum(bw[b] * errs[b] / norms[b] for b in errs)
```

**Comparison**

**Same widths, approximate objective.** The score per row is $\sum_r\lambda_r\sum_{j\in g} h_j(w_j-D_r(q_j;s,z))^2$. Off-diagonal correlations from Eq. (5) enter later compensation. With normalization disabled each divisor is one, despite the helper’s docstring. This search takes no square root and does not average errors across rows.

<a id="step-16"></a>

## 16 · Retain one pair per row, resolving ties in loop order

**Main body**

§3.2, modification 1 (lines 585–587), asks for approximately MSE-optimal shared metadata. The main body gives no tie rule.

**Code**

Start at positive infinity, update both parameters only on a strict improvement and reshape the winners to $[M,1]$. The quantizer subsequently broadcasts these FP32 tensors over the parent candidates.

`src/quant_utils_matgpqt.py:L188-L190` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        best = torch.full_like(xmin, float("inf"))
        best_scale, best_zero = torch.empty_like(xmin), torch.empty_like(xmin)
        norms = None
```

`src/quant_utils_matgpqt.py:L206-L213` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
                err = sum(bw[b] * errs[b] / norms[b] for b in errs)
                take = err < best
                best = torch.where(take, err, best)
                best_scale = torch.where(take, scale, best_scale)
                best_zero = torch.where(take, zero, best_zero)

        self.scale = best_scale.view(-1, 1)
        self.zero = best_zero.view(-1, 1)
```

`src/quant_utils_matgpqt.py:L215-L225` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def quantize(self, x, bitwidth_options, bitwidth_weights=None):
        if self.ready():
            return quantize(
                x, self.scale, self.zero, self.maxq, bitwidth_options, bitwidth_weights
            )
        return x

    def dequantize(self, x, master_bitwidth, slice_bitwidth):
        if self.ready():
            return dequantize(x, self.scale, self.zero, master_bitwidth, slice_bitwidth)
        return x
```

**Comparison**

**Implementation choice.** The first minimizer wins independently in each output row. For finite candidate errors and an all-zero $h$ the winner is the first scale with zero offset index 0. A later tied candidate can have different metadata and change subsequent byte selection. For example, with a constant row and zero search weights the FP32 evaluation of the first base can return 127. The rounded FP32 scale for the substituted range makes the quotient slightly less than 127.5.

<a id="step-17"></a>

## 17 · Choose the final byte for the current compensated column

**Main body**

§3.2, modification 2, Eq. (6) (lines 588–600), selects each scalar code by

$$
q^*=\arg\min_{q\in\{0,\ldots,2^c-1\}}\sum_{r\in R}\lambda_r\big(D_r(q;s,z)-w\big)^2.
$$

**Code**

The current $w$ is a column of `w_blk`, already updated by earlier commitments. Pass it as $[M,1]$, expand the ascending byte vector to $[256,M,1]$ and accumulate the weighted losses and signed residuals over widths in descending order. Reduce only the leading candidate axis.

`src/mat_gptq.py:L174-L176` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
                for i in range(ncols):
                    w_ci = w_blk[:, i]
                    d = H_inv_cho_blk[i, i]
```

`src/mat_gptq.py:L184-L187` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
                    q, residual = quantizer.quantize(
                        w_ci.unsqueeze(1), self.bitwidth_options, self.bitwidth_weights
                    )
                    qweight[:, c1 + i] = q.flatten()
```

`src/quant_utils_matgpqt.py:L43-L63` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def quantize(x, scale, zero, maxq, bit_options, bit_weights):
    """Choose codes by weighted slice error; return the weighted mean residual."""
    master_bitwidth = max(bit_options)
    weights = {b: float((bit_weights or {}).get(b, 1.0)) for b in bit_options}
    weight_norm = sum(weights.values())

    i = torch.arange(maxq + 1, device=x.device, dtype=torch.uint8)
    shape = [maxq + 1] + [1] * x.dim()
    q = i.view(shape).expand(-1, *x.shape)

    x = x.unsqueeze(0)  # Broadcast over candidate codes.

    total_err = 0
    total_residual = 0
    # Preserve descending order for reproducible floating-point sums.
    for b in sorted(bit_options, reverse=True):
        residual = x - dequantize(q, scale, zero, master_bitwidth, b)
        total_residual = total_residual + weights[b] * residual
        total_err = total_err + weights[b] * (residual ** 2)

    qweight = torch.argmin(total_err, dim=0)
```

**Comparison**

**Same minimization.** The residual has the opposite sign to the expression inside Eq. (6)’s square, leaving the score unchanged. The first minimum chooses the smallest byte. The provisional rounded group codes are discarded. Each row chooses anew with its compensated value and its still-unrounded grid.

**Consequence of Eqs. (3) and (6).** For fixed $s>0,z$, put $v=w/s+z$. Adjacent width-$r$ reconstruction midpoints in code units have their decision boundary at $k(a+1)-1/2$, also the transition between adjacent parent integers on opposite sides of that bucket boundary. Thus any clipped nearest parent minimizes every width’s scalar loss in exact arithmetic, including at ties. With positive parent weight the common optimum is unique away from parent ties. The motivation in modification 2 suggests a poor nearest-parent prefix. Under this midpoint decoder any discrepancy at fixed grid needs a tie or numerical effect. Weighting still changes the grid and the next columns.

<a id="step-18"></a>

## 18 · Gather the signed mean error of the winning byte

**Main body**

§3.2, modification 3 (lines 601–605), propagates the weighted average of the errors across all targets. The normalized weights give the shared OBS correction.

**Code**

For each row, gather the signed sum at its chosen byte and divide by the sum of the original weights. Only then divide by the diagonal of the upper factor. The selected code is cast to uint8 for storage.

`src/quant_utils_matgpqt.py:L58-L65` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    for b in sorted(bit_options, reverse=True):
        residual = x - dequantize(q, scale, zero, master_bitwidth, b)
        total_residual = total_residual + weights[b] * residual
        total_err = total_err + weights[b] * (residual ** 2)

    qweight = torch.argmin(total_err, dim=0)
    residual = total_residual.gather(0, qweight.unsqueeze(0)).squeeze(0) / weight_norm
    return qweight.to(torch.uint8), residual
```

`src/mat_gptq.py:L184-L189` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
                    q, residual = quantizer.quantize(
                        w_ci.unsqueeze(1), self.bitwidth_options, self.bitwidth_weights
                    )
                    qweight[:, c1 + i] = q.flatten()
                    # quantize already averages residuals over bitwidths.
                    err = residual.flatten() / d
```

**Comparison**

**Same weighted mean.** The propagated residual uses $w-D_r$, so $\bar e=((w-D_3)+2(w-D_4)+4(w-D_8))/7$. The loss selects the byte. Only the signed mean drives the update.

**Arithmetic check.** With $s=1,z=128,w=0$, byte 128 decodes to $(15.5,7.5,0)$ at $(3,4,8)$ bits and $\bar e=-61/14$ despite zero parent error. At $w=-0.5$, the provisional round gives 128, but the final equal-cost search takes 127, which decodes to $(-16.5,-8.5,-1)$. Its $\bar e=34/7$ has the opposite sign from the $-34/7$ obtained with 128. Replacing the search with nearest-even rounding can therefore change later bytes.

<a id="step-19"></a>

## 19 · Apply the in-block update and defer the trailing matrix update

**Main body**

§3.2, modification 3 (lines 601–605), specifies a shared OBS correction to remaining weights. It leaves the factor indexing, scratch buffers and blocking to the implementation.

**Code**

Define $e_j=\bar e_j/U_{jj}$ as an $M$-vector. Write the full-width reconstruction to the global working column. Subtract an outer product from the local block beginning at the current column, and record the normalized error. After the inner loop, subtract all those errors times the corresponding upper-right factor slice from the trailing columns.

`src/mat_gptq.py:L187-L196` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
                    qweight[:, c1 + i] = q.flatten()
                    # quantize already averages residuals over bitwidths.
                    err = residual.flatten() / d

                    w[:, c1 + i] = quantizer.dequantize(
                        q, self.master_bitwidth, self.master_bitwidth
                    ).flatten()
                    w_blk[:, i:].addr_(err, H_inv_cho_blk[i, i:], alpha=-1)
                    errs[:, i] = err
                w[:, c2:].addmm_(errs, H_inv_cho[c1:c2, c2:], alpha=-1)
```

`src/mat_gptq.py:L202-L208` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        if dist_utils.is_dist_available_and_initialized():
            dist.barrier()
            dist.broadcast(qweight, src=0)
            dist.broadcast(scale, src=0)
            dist.broadcast(zero, src=0)

        return qweight, scale, zero, perm
```

**Comparison**

**Same correction on future columns.** Each later $t$ receives $w_{:,t}\gets w_{:,t}-\bar e_j U_{jt}/U_{jj}$. The local write also touches $j$ itself, leaving the weighted mean reconstruction there in exact arithmetic. The separate global write uses the 8-bit reconstruction. The checkpoint uses the selected bytes and copied metadata, independent of those two scratch values. Only the bytes, scales and zeros are broadcast. Each rank has already computed its permutation.

<a id="step-20"></a>

## 20 · Write one checkpoint per projection and install its parent

**Main body**

§§2.3, 3.2 Eq. (5) and 4 (lines 552–581, 663–672) describe a single nested representation. The main body gives no file schema or per-block replacement rule.

**Code**

The driver creates a fake linear module at the master width, preserving the source bias in memory. Each matched projection gets its own `data.pt` under `.weights/Llama-3.1-8B-Instruct/<dotted module name>/`. The four CPU fields are `qweight` (uint8, $[M,N]$), `scale` and `zero` (FP16, $[M,G]$), and `perm` (int64, $[N]$ here, otherwise possibly null). The driver replaces the named child and resets the handle.

`quant.py:L153` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    args.save_dir = os.path.join(args.save_dir, args.model_name_or_path.split("/")[-1])
```

`src/quantizer.py:L163-L185` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def _quant_group_mat_gptq(self, handle_name: str, handle: MatGPTQ):
        qweight, scales, zeros, perm = handle.quantize()
        qlayer = FakeMatryoshkaLinear(
            qweight,
            scales,
            zeros,
            bias=handle.layer.bias,
            perm=perm,
            master_bitwidth=handle.master_bitwidth,
            slice_bitwidth=handle.master_bitwidth,
        )

        os.makedirs(os.path.join(self.save_dir, handle_name), exist_ok=True)

        torch.save(
            {
                "qweight": qweight.cpu(),
                "scale": scales.cpu(),
                "zero": zeros.cpu(),
                "perm": perm.cpu() if perm is not None else None,
            },
            os.path.join(self.save_dir, handle_name, "data.pt"),
        )
```

`src/quantizer.py:L191-L201` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        return qlayer

    def _quant_group(self, handles: Dict[str, Union[MatGPTQ, GPTQ]]):
        for handle_name, handle in handles.items():
            if self.verbose:
                dist_utils.print_on_main(f"Quantizing {handle_name}")
            if isinstance(handle, GPTQ):
                qlayer = self._quant_group_gptq(handle_name, handle)
            elif isinstance(handle, MatGPTQ):
                qlayer = self._quant_group_mat_gptq(handle_name, handle)
            else:
```

`src/quantizer.py:L205-L208` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
            parent_name, child_name = handle_name.rsplit(".", 1)
            parent_module = self.model.get_submodule(parent_name)
            setattr(parent_module, child_name, qlayer)
            handle.reset()
```

`src/mat_gptq.py:L103-L108` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def reset(self) -> None:
        self.W = self.layer.weight
        self.H = None
        self.hessian_diag = None
        self.num_samples = 0
        torch.cuda.empty_cache()
```

**Comparison**

**Same shared representation.** The files hold one byte per coefficient in sorted order. They omit the original bias, the base model’s other parameters, $H$, $\lambda$, the parent width and the group size as explicit fields. Reload needs the corresponding base model and width convention. No separately fitted child weights are written.

<a id="step-21"></a>

## 21 · Reconstruct a dense parent inside the calibration block

**Main body**

§3.1, Eq. (3), and §3.2, Eq. (5), define $D_r$. The main body does not specify the replay width, the casts on this path or which operand is permuted.

**Code**

Set both bitwidth arguments to 8 as in the preceding step. Reshape codes to $[M,G,128]$ and metadata to $[M,G,1]$, decode with the checkpoint-precision parameters and flatten the result. At every call gather the input on its last axis with the forward permutation, then execute the ordinary affine operation.

`src/quant_utils_matgpqt.py:L243-L260` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        self.master_bitwidth = master_bitwidth
        self.slice_bitwidth = slice_bitwidth
        self.in_features = qweight.shape[1]
        self.out_features = qweight.shape[0]
        self.perm = perm
        if perm is not None:
            self.invperm = perm.argsort()
        else:
            self.invperm = None

        self.register_buffer("qweight", qweight)
        self.scale = nn.Parameter(scale)
        self.register_buffer("zero", zero)

        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter("bias", None)
```

`src/quant_utils_matgpqt.py:L262-L283` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def get_weight(self):
        qweight = self.qweight

        scale = self.scale.view(qweight.shape[0], -1, 1)
        zero = self.zero.view(qweight.shape[0], -1, 1)

        num_groups = scale.shape[1]
        weight = dequantize(
            qweight.view(qweight.shape[0], num_groups, -1),
            scale,
            zero,
            self.master_bitwidth,
            self.slice_bitwidth,
        ).view_as(qweight)
        return weight

    def forward(self, input: torch.Tensor):
        if self.perm is not None:
            input = input[..., self.perm]
        weight = self.get_weight()
        out = F.linear(input, weight, self.bias)
        return out
```

**Comparison**

**Same formula at the chosen width.** For token rows $A$, the operation is $A_{:,P}D_8(Q)^\top+\mathrm{bias}$. The stored scale has already rounded to FP16. Replaying the FP32 working reconstruction or feeding unpermuted activations to sorted columns can change later fits.

<a id="step-22"></a>

## 22 · Propagate hidden states to the next block

**Main body**

§2.1 (lines 198–201) and §3.2, Eqs. (4)–(5), describe one-shot, data-aware quantization layer by layer. The main body does not give a per-width replay schedule.

**Code**

After all replacements in a block, run each captured input through that block again without the hooks. Extract the first element for a sequence return. Update the first positional tensor’s data, or the `hidden_states` keyword when no positional argument is present. Preserve the rest of the call. Repeat the collection and fitting loop for the next block and restore the previous cache flag at the end.

`src/quantizer.py:L94-L107` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
            self._quant_group(handles)

            for inp_args, inp_kwargs in zip(input_args, input_kwargs):
                out = block(*to(inp_args, device=device), **to(inp_kwargs, device=device))
                out = maybe_first_element(out)
                if self.cpu_offload_activations:
                    out = out.cpu()
                # Replace hidden states, preserving other inputs.
                if len(inp_args) > 0:
                    inp_args[0].data = out
                elif "hidden_states" in inp_kwargs:
                    inp_kwargs["hidden_states"] = out
                else:
                    raise ValueError("Unsupported block input format.")
```

`src/common_utils.py:L34-L37` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def maybe_first_element(x):
    if isinstance(x, Sequence):
        x = x[0]
    return x
```

`src/quantizer.py:L116-L117` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = use_cache
```

**Comparison**

**Implementation choice.** Every block has a collection pass and a propagation pass over the same draw. Later Hessians see preceding 8-bit blocks. Deployed 3- and 4-bit prefixes do not supply independent calibration trajectories.

<a id="step-23"></a>

## 23 · Reload a slice into ordinary dense layers

**Main body**

§3.2, Eq. (5), defines the decoded weights. §5.2 (lines 1061–1064) mentions per-layer precision choices. The main body gives no dense loader or casting order.

**Code**

The Llama shell path requests a BF16 base and uniform 4-bit slice. The separate Qwen command uses a different checkpoint and defaults to an FP16 base. Both override model construction to decode local files. Without a configuration file the loader scans layer directories. With one, it parses `layer:bitwidth` records and replaces only listed weights.

`scripts/run_lmeval.sh:L3-L7` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
QUANT_PATH=".weights/Llama-3.1-8B-Instruct"  # Modify this path to point to your local folder
METHOD="matgptq"  # matgptq or gptq
MASTER_BITWIDTH=8
UNIFORM_BITWIDTH=4
```

`scripts/run_lmeval.sh:L12-L18` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
python lmeval.py \
    --model hf \
    --model_args pretrained=$MODEL_ID,dtype=bfloat16 \
    --method "$METHOD" \
    --quant_master_bitwidth $MASTER_BITWIDTH \
    --quant_uniform_bitwidth $UNIFORM_BITWIDTH \
    --quant_weights_path $QUANT_PATH \
```

`lmeval.py:L96-L110` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    elif args.method == "matgptq" and args.quant_weights_path:
        assert args.quant_uniform_bitwidth <= args.quant_master_bitwidth <= 8, f"Slice bitwidth needs to be <= {args.quant_master_bitwidth} <= 8"
        quant_weights_path = args.quant_weights_path
        quant_master_bitwidth = args.quant_master_bitwidth
        quant_uniform_bitwidth = args.quant_uniform_bitwidth
        quant_non_uniform_config_path = args.quant_non_uniform_config_path

        # Define new init
        def from_pretrained_overriden(*args, **kwargs):
            model = from_pretrained_orig(*args, **kwargs)
            model = load_mat_gptq_weights(model, quant_weights_path, quant_non_uniform_config_path, quant_master_bitwidth, quant_uniform_bitwidth)
            return model

    # Override init
    AutoModelForCausalLM.from_pretrained = staticmethod(from_pretrained_overriden)
```

`scripts/run_ppl.sh:L3-L9` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
MODEL_ID="Qwen/Qwen3-8B"
QUANT_PATH=".weights/Qwen3-8B"  # Modify this path to point to your local folder
MASTER_BITWIDTH=8
UNIFORM_BITWIDTH=4

python eval_ppl.py \
    --model_name_or_path $MODEL_ID \
```

`scripts/run_ppl.sh:L12-L15` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
    --method "matgptq" \
    --quant_weights_path $QUANT_PATH \
    --quant_master_bitwidth $MASTER_BITWIDTH \
    --quant_uniform_bitwidth $UNIFORM_BITWIDTH
```

`eval_ppl.py:L37` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--dtype", type=str, default="float16", choices=["auto", "float16", "float32", "bfloat16"], help="dtype to load the model.")
```

`eval_ppl.py:L74-L85` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    elif args.method == "matgptq" and args.quant_weights_path:
        assert args.quant_uniform_bitwidth <= args.quant_master_bitwidth <= 8, f"Slice bitwidth needs to be <= {args.quant_master_bitwidth} <= 8"
        quant_weights_path = args.quant_weights_path
        quant_master_bitwidth = args.quant_master_bitwidth
        quant_uniform_bitwidth = args.quant_uniform_bitwidth
        quant_non_uniform_config_path = args.quant_non_uniform_config_path

        # Define new init
        def from_pretrained_overriden(*args, **kwargs):
            model = from_pretrained_orig(*args, **kwargs)
            model = load_mat_gptq_weights(model, quant_weights_path, quant_non_uniform_config_path, quant_master_bitwidth, quant_uniform_bitwidth)
            return model
```

`src/model_utils.py:L168-L190` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    if quantized_config_path:
        with open(os.path.join(quantized_config_path), "r") as f:
            for line in f:
                layer_name, bitwidth = line.split(":")
                layer = model.get_submodule(layer_name.strip(" "))
                orig_dtype, orig_device = layer.weight.dtype, layer.weight.device
                
                layer_data = torch.load(os.path.join(quantized_weights_path, layer_name, f"data.pt"),)

                qweight = layer_data["qweight"]
                scale = layer_data["scale"]
                zero = layer_data["zero"]
                perm = layer_data.get("perm", None).argsort() if layer_data.get("perm", None) is not None else torch.arange(qweight.shape[1])

                weight = dequantize(
                    layer_data["qweight"].view(qweight.shape[0], scale.shape[1], -1),
                    scale.view(qweight.shape[0], -1, 1),
                    zero.view(qweight.shape[0], -1, 1),
                    master_bitwidth,
                    int(bitwidth),
                ).view_as(qweight)[:, perm]

                layer.weight.data = weight.to(dtype=orig_dtype, device=orig_device)
```

`src/model_utils.py:L191-L214` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    else:
        for layer_name in sorted(os.listdir(quantized_weights_path)):
            if not os.path.isdir(os.path.join(quantized_weights_path, layer_name)):
                continue
            layer = model.get_submodule(layer_name.strip(" "))
            orig_dtype, orig_device = layer.weight.dtype, layer.weight.device
                
            layer_data = torch.load(os.path.join(quantized_weights_path, layer_name, f"data.pt"),)

            qweight = layer_data["qweight"]
            scale = layer_data["scale"]
            zero = layer_data["zero"]
            perm = layer_data.get("perm", None).argsort() if layer_data.get("perm", None) is not None else torch.arange(qweight.shape[1])

            weight = dequantize(
                layer_data["qweight"].view(qweight.shape[0], scale.shape[1], -1),
                scale.view(qweight.shape[0], -1, 1),
                zero.view(qweight.shape[0], -1, 1),
                master_bitwidth,
                slice_bitwidth,
            ).view_as(qweight)[:, perm]

            layer.weight.data = weight.to(dtype=orig_dtype, device=orig_device)
    return model
```

**Comparison**

**Same decoded linear map, different placement of the permutation.** Decode on the saved CPU tensors, restore the original column order with $P^{-1}=\operatorname{argsort}(P)$, then cast and transfer to the base layer. Only its weight changes. Thus the Llama path decodes in FP16 before casting the reconstructed matrix to BF16. The dense multiplication may also sum products in a different order from an input gather. No packed kernel is used here.

<a id="step-24"></a>

## 24 · Load a fixed-width Transformers CUDA layer

**Main body**

§4, second component (lines 663–672), allows loading only a requested prefix. §§5.1 and 5.4 (lines 703–706, 1231–1235) mention the Transformers integration. The main body gives no mode selector or wrapper contract.

**Code**

Run from `inference_lib`, the demo launcher selects mode 2 and an 8-to-4-bit conversion. The default model dtype is FP16. For each selected module, shift the saved parent to a compact prefix, move it and its metadata to CUDA, construct a packed linear and wrap it with an input gather when `perm` exists. A file of layer-specific widths overrides the uniform loop. Mode 1 uses the preceding dense loader.

`inference_lib/scripts/run_inference_transformers.sh:L3-L14` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
QUANT_PATH="../.weights/Llama-3.1-8B-Instruct"  # Modify this path to point to your local folder
MASTER_BITWIDTH=8
UNIFORM_BITWIDTH=4
EXECUTION_MODE=2 # 0: Dense, 1: Fake-Quantized, 2: Kernel-Quantized

python inference_demo_transformers.py \
    --pretrained_model_path $MODEL_ID \
    --execution_mode $EXECUTION_MODE \
    --quant_weights_path $QUANT_PATH \
    --quant_master_level $MASTER_BITWIDTH \
    --quant_uniform_bitwidth $UNIFORM_BITWIDTH
```

`inference_lib/inference_demo_transformers.py:L85-L88` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
class Mode(IntEnum):
    DENSE = 0
    FAKE_QUANTIZED = 1
    KERNEL_QUANTIZED = 2
```

`inference_lib/inference_demo_transformers.py:L101-L104` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        quant_master_level: int = 8,
        quant_uniform_bitwidth: int = 8,
        group_size: int = 128,
        dtype: torch.dtype = torch.float16,
```

`inference_lib/inference_demo_transformers.py:L115-L135` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        if flag == Mode.KERNEL_QUANTIZED:
            def from_pretrained_overriden(*args, **kwargs):
                model = from_pretrained_orig(*args, **kwargs)
                model = replace_with_matgptq_linear(model, quant_weights_path, quantized_config_path, quant_master_level,quant_uniform_bitwidth, group_size)                
                return model
        elif flag == Mode.FAKE_QUANTIZED:
            def from_pretrained_overriden(*args, **kwargs):
                model = from_pretrained_orig(*args, **kwargs)
                model = load_mat_gptq_weights(model, quant_weights_path, quantized_config_path, quant_master_level, quant_uniform_bitwidth)
                return model
    
        AutoModelForCausalLM.from_pretrained = staticmethod(from_pretrained_overriden)

        self.config = AutoConfig.from_pretrained(pretrained_model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_path,
            trust_remote_code=True,
            torch_dtype=self.dtype,
            config=self.config,
        )
        self.model = self.model.to(device=self.device)
```

`inference_lib/inference_demo_transformers.py:L36-L68` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def _replace(layer_name: str, bitwidth: int):
        layer_data = torch.load(
            os.path.join(quantized_weights_path, layer_name, "data.pt"),
            weights_only=True,
        )
        m_layer = MatGPTQLinear(
            matryoshka_slice(
                layer_data["qweight"],
                master_bitwidth=master_bitwidth,
                slice_bitwidth=bitwidth,
            ).cuda(),
            layer_data["scale"].cuda(),
            bitwidth,
            group_size,
            None if layer_data.get("zero") is None else layer_data["zero"].cuda(),
        )
        if layer_data.get("perm") is not None:
            m_layer = PermutedInput(m_layer, layer_data["perm"].long().cuda())
        # Derive parent module and attribute name from the dotted layer path
        *parent_path, attr = layer_name.split(".")
        parent = model.get_submodule(".".join(parent_path)) if parent_path else model
        setattr(parent, attr, m_layer)

    if quantized_config_path:
        with open(quantized_config_path, "r") as f:
            for line in f:
                layer_name, bitwidth = line.strip().split(":")
                _replace(layer_name.strip(), int(bitwidth.strip()))
    else:
        for layer_name in sorted(os.listdir(quantized_weights_path)):
            if not os.path.isdir(os.path.join(quantized_weights_path, layer_name)):
                continue
            _replace(layer_name, slice_bitwidth)
```

`inference_lib/inference_demo_transformers.py:L24-L25` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def forward(self, x):
        return self.linear(x[..., self.perm])
```

**Comparison**

**Same fixed-width mode.** The demo reads the full parent file before retaining just the requested planes. It passes saved zeros even if all equal 128. This replacement has no bias transfer and no explicit flatten/restore around the kernel. It is written for the single-sequence demo. The general wrapper below handles bias and multiple leading dimensions.

<a id="step-25"></a>

## 25 · Export a vLLM checkpoint with unsliced parent bytes

**Main body**

§4 (lines 663–672) distinguishes keeping a parent from loading only a slice. §§5.1 and 5.4 (lines 703–706, 1231–1235) describe vLLM integration. The main body does not specify an interchange format.

**Code**

The README example uses a default slice of 4 while the exporter’s own default is 8. Resolve a local base or obtain its model snapshot. Use the model-level directory from step 20 for the quantized input. Match each quantized directory to a base `.weight` name in the safetensors shards. Replace that tensor by contiguous parent bytes, FP16 `q_coeff` and `zero`, and an int32 permutation, synthesizing identity when absent. Copy unrelated tensors, build a new shard map, reject unmatched quantized names, replace the quantization config and carry over generation settings and tokenizer when available.

`README.md:L120-L126` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
python inference_lib/pack_matgptq_for_vllm.py \
  --base /path/to/model \
  --quantized /path/to/quantized/weights \
  --out /output/path \
  --default_slice 4 \
  --master_bitwidth 8 \
  --group_size 128
```

`inference_lib/pack_matgptq_for_vllm.py:L26-L31` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def base_snapshot(model_id: str) -> str:
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
```

`inference_lib/pack_matgptq_for_vllm.py:L40-L43` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    ap.add_argument("--group_size", type=int, default=128)
    ap.add_argument("--master_bitwidth", type=int, default=8)
    ap.add_argument("--default_slice", type=int, default=8,
                    help="bitwidth recorded in the config; SLICE_LEVEL overrides at load")
```

`inference_lib/pack_matgptq_for_vllm.py:L49-L55` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    quantized = {}
    for name in sorted(os.listdir(args.quantized)):
        f = os.path.join(args.quantized, name, "data.pt")
        if os.path.isfile(f):
            quantized[name] = f
    if not quantized:
        raise SystemExit(f"no data.pt found under {args.quantized}")
```

`inference_lib/pack_matgptq_for_vllm.py:L58-L66` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    index_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        shards = sorted({v for v in json.load(open(index_path))["weight_map"].values()})
    else:
        shards = ["model.safetensors"]

    weight_map, used = {}, set()
    for shard in shards:
        tensors = load_file(os.path.join(src, shard))
```

`inference_lib/pack_matgptq_for_vllm.py:L69-L86` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        for key, val in tensors.items():
            layer = key[: -len(".weight")] if key.endswith(".weight") else None
            if layer is not None and layer in quantized:
                d = torch.load(quantized[layer], map_location="cpu")
                perm = d.get("perm")
                if perm is None:
                    perm = torch.arange(d["qweight"].shape[1])
                out[f"{layer}.qweight"] = d["qweight"].to(torch.uint8).contiguous()
                out[f"{layer}.q_coeff"] = d["scale"].to(torch.float16).contiguous()
                out[f"{layer}.zero"] = d["zero"].to(torch.float16).contiguous()
                out[f"{layer}.perm"] = perm.to(torch.int32).contiguous()
                used.add(layer)
                n += 1
                continue
            out[key] = val
        for k in out:
            weight_map[k] = shard
        save_file(out, os.path.join(args.out, shard), metadata={"format": "pt"})
```

`inference_lib/pack_matgptq_for_vllm.py:L90-L116` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    missing = set(quantized) - used
    if missing:
        raise SystemExit(f"{len(missing)} quantized layers never matched a base tensor, "
                         f"e.g. {sorted(missing)[:3]}")

    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)

    cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    cfg.quantization_config = {
        "quant_method": "matgptq_quant",
        "group_size": args.group_size,
        "master_bitwidth": args.master_bitwidth,
        "inference_uniform_bitwidth": args.default_slice,
        "modules_to_not_convert": ["lm_head", "norm"],
    }
    cfg.save_pretrained(args.out)
    for extra in ("generation_config.json",):
        p = os.path.join(src, extra)
        if os.path.isfile(p):
            shutil.copy(p, os.path.join(args.out, extra))
    try:
        AutoTokenizer.from_pretrained(args.base, trust_remote_code=True).save_pretrained(args.out)
    except Exception as e:
        print(f"  tokenizer not saved: {e}")
```

**Comparison**

**Same single parent, with a distinct disk format.** This export preserves all eight bits regardless of the configured default. The exporter does not create the GPU’s packed plane layout. The configuration identifies the plugin and excludes the head and norm. The source checks that supplied directories matched, without establishing that every intended linear had a directory.

<a id="step-26"></a>

## 26 · Resolve the vLLM width and eligible modules

**Main body**

§4 (lines 621–626, 663–672) allows a selected width from $\{2,3,4,6,8\}$. §5.4 names vLLM. Neither specifies how a request overrides an exported default.

**Code**

The chat launcher uses a published model ID and slice 4. The demo writes `SLICE_LEVEL` before registering the plugin. The plugin requires an 8-bit parent, takes the environment value over the config, and requests compile-cache disabling if it changes width and the environment has no existing setting. Only eligible `LinearBase` modules use this method.

`inference_lib/scripts/run_inference_vllm.sh:L5-L10` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
MODEL_ID="ISTA-DASLab/Llama-3.1-8B-Instruct-MatGPTQ"
SLICE=4

python inference_demo_vllm.py \
    --model $MODEL_ID \
    --slice $SLICE \
```

`inference_lib/inference_demo_vllm.py:L13-L16` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--slice", type=int, default=None,
                        help="served bitwidth: 2, 3, 4, 6 or 8 (default: SLICE_LEVEL, then the config)")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--max-model-len", type=int, default=8192)
```

`inference_lib/inference_demo_vllm.py:L25-L33` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    if args.slice is not None:
        os.environ["SLICE_LEVEL"] = str(args.slice)  # the plugin reads it when the model loads
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vllm_matgptq  # noqa: F401  registers "matgptq_quant", served by the kernel

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_util)
```

`inference_lib/vllm_matgptq.py:L15-L25` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
@register_quantization_config("matgptq_quant")
class MatGPTQConfig(QuantizationConfig):
    """An 8-bit MatGPTQ master checkpoint, sliced at load time and served by the kernel."""

    def __init__(self, bitwidth: int, group_size: int = 128, modules_to_not_convert: list[str] | None = None):
        super().__init__()
        if bitwidth not in SERVABLE_BITWIDTHS:
            raise ValueError(f"the kernel serves bitwidths {SERVABLE_BITWIDTHS}, not {bitwidth}")
        self.bitwidth = bitwidth
        self.group_size = group_size
        self.modules_to_not_convert = modules_to_not_convert or ["lm_head", "norm"]
```

`inference_lib/vllm_matgptq.py:L41-L62` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    @classmethod
    def from_config(cls, config: dict) -> "MatGPTQConfig":
        if int(config.get("master_bitwidth", 8)) != 8:
            raise ValueError("the kernel serves 8-bit masters only")
        if "inference_uniform_bitwidth" not in config:
            raise ValueError("this checkpoint predates pack_matgptq_for_vllm.py (lookahead slices, .scales); "
                             "re-quantize and pack it")
        packed = int(config["inference_uniform_bitwidth"])
        bitwidth = int(os.environ.get("SLICE_LEVEL", packed))
        if bitwidth != packed:
            # the weight sizes depend on the bitwidth, but vLLM's torch.compile cache key does
            # not see SLICE_LEVEL: a graph cached at another bitwidth would be reused and fail
            os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
        print(f"[matgptq] serving {bitwidth}-bit slices of the 8-bit master")
        return cls(bitwidth, int(config.get("group_size", 128)), config.get("modules_to_not_convert"))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        if any(prefix.endswith(m) or f".{m}." in prefix for m in self.modules_to_not_convert):
            return UnquantizedLinearMethod()
        return MatGPTQLinearMethod(self)
```

**Comparison**

**Same supported widths.** This is a load-time choice. The chat launcher names an external artifact. Its relationship to a particular locally fitted seed or set of bytes is unverified.

<a id="step-27"></a>

## 27 · Allocate, slice and release vLLM staging tensors

**Main body**

§4, second component (lines 663–672), specifies exact prefix loading and a runtime choice of width. The main body does not specify local partition shapes, dtype conversion, zero elision, permutation handling or bias placement.

**Code**

Allocate one output axis of length `sum(output_partition_sizes)` and a local input axis of length `input_size_per_partition`. At load, cast scales to the layer dtype, test the entire FP16 zero tensor for equality to 128, shift each parent right by $8-r$ and pack. Convert indices to long, reject nonlocal indices caught by the maximum test and elide identity. Delete the staging parameters. For each forward flatten leading axes, gather columns, run the kernel, restore shape and add any bias.

`inference_lib/vllm_matgptq.py:L71-L106` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        rows, cols = sum(output_partition_sizes), input_size_per_partition
        groups = 1 if self.config.group_size == -1 else cols // self.config.group_size
        layer.register_parameter("qweight", ModelWeightParameter(
            data=torch.empty(rows, cols, dtype=torch.uint8), input_dim=1, output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader")))
        for name in ("q_coeff", "zero"):
            p = Parameter(torch.empty(rows, groups, dtype=torch.float16), requires_grad=False)
            set_weight_attrs(p, {"input_dim": 1, "output_dim": 0, "packed_dim": 1, "pack_factor": 1}
                             | extra_weight_attrs)
            layer.register_parameter(name, p)
        perm = Parameter(torch.empty(cols, dtype=torch.int32), requires_grad=False)
        set_weight_attrs(perm, {"input_dim": 0} | extra_weight_attrs)
        layer.register_parameter("perm", perm)

    def process_weights_after_loading(self, layer) -> None:
        bits, dtype = self.config.bitwidth, layer.params_dtype
        scale, zero, perm = layer.q_coeff.data.to(dtype), layer.zero.data, layer.perm.data.long()
        zeros = None if bool((zero == 128).all()) else zero
        layer.matgptq = MatGPTQLinear(layer.qweight.data >> (8 - bits), scale, bits, self.config.group_size, zeros)
        if perm.max() >= len(perm):  # a tensor-parallel shard holds global indices no local gather can use
            raise ValueError("the MatGPTQ kernel plugin supports tensor_parallel_size=1 only")
        identity = torch.equal(perm, torch.arange(len(perm), device=perm.device))
        layer.matgptq_perm = None if identity else Parameter(perm, requires_grad=False)
        for name in ("qweight", "q_coeff", "zero", "perm"):
            delattr(layer, name)

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if layer.matgptq_perm is not None:
            x2 = x2[:, layer.matgptq_perm]
        y = layer.matgptq(x2).view(*x.shape[:-1], -1)
        if bias is not None:
            y += bias
        return y
```

**Comparison**

**Same steady-state prefix.** The load temporarily needs the full byte tensor. The plugin expects a single tensor-parallel partition. A BF16 layer receives metadata converted before the packed multiply, unlike the dense loader’s final matrix cast. External vLLM code controls how individual projection tensors are combined into fused layers. A single stored permutation per plugin layer requires compatible input orders across any fused projections.

<a id="step-28"></a>

## 28 · Keep all planes resident for runtime switching

**Main body**

§4, second component (lines 666–672), also allows the complete model to remain resident and the execution width to vary dynamically.

**Code**

A separate Transformers wrapper builds each kernel from all eight parent bits. It supplies the original bias, drops an identity permutation and omits the zero array only when every entry is 128. Its default is BF16. The wrapper flattens and restores token axes. Its setter changes every layer before requests at that width.

`inference_lib/bench_e2e_transformers.py:L33-L52` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def __init__(self, data, dtype, group_size, bias):
        super().__init__()
        scale = data["scale"].to(dtype).cuda()
        zero, perm = data.get("zero"), data.get("perm")
        if zero is not None and bool((zero == 128).all()):
            zero = None  # symmetric: the kernel's own path
        # all 8 bit planes of the master; setting .bitwidth serves any narrower slice
        self.kernel = MatGPTQLinear(data["qweight"].to(torch.uint8), scale, 8, group_size,
                                    None if zero is None else zero.cuda())
        self.perm = None
        if perm is not None and not torch.equal(perm.cpu(), torch.arange(len(perm))):
            self.perm = perm.long().cuda()
        self.bias = bias

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1])
        if self.perm is not None:
            x2 = x2[:, self.perm]
        y = self.kernel(x2).view(*x.shape[:-1], -1)
        return y if self.bias is None else y + self.bias
```

`inference_lib/bench_e2e_transformers.py:L76-L89` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    layers = []
    for name in sorted(os.listdir(args.matgptq_weights)):
        *parent, attr = name.split(".")
        parent = model.get_submodule(".".join(parent))
        data = torch.load(os.path.join(args.matgptq_weights, name, "data.pt"), weights_only=True)
        layer = MatGPTQLayer(data, dtype, args.group_size, getattr(parent, attr).bias)
        setattr(parent, attr, layer)  # frees the dense weight
        layers.append(layer)
    torch.cuda.empty_cache()

    def set_bitwidth(bits):
        for layer in layers:
            layer.kernel.bitwidth = bits
    return model, tokenizer, dtype, set_bitwidth
```

`inference_lib/bench_e2e_transformers.py:L191-L194` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    p.add_argument("--bitwidths", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16",
                   help="the dense model and MatGPTQ; AnyBCQ always runs fp16")
```

`inference_lib/bench_e2e_transformers.py:L205-L208` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    for backend in args.backends:
        model, tokenizer, dtype, set_bitwidth = build(backend, args, getattr(torch, args.dtype))
        for bits in [None] if backend == "fp16" else args.bitwidths:
            set_bitwidth(bits)
```

**Comparison**

**Same resident mode.** This path actually retains the low planes and changes width without refitting. The fixed-width demos omit the low bits during packing. No automatic policy for choosing a new width on each generated token is specified by these calls.

<a id="step-29"></a>

## 29 · Construct the packed operator and control plane lifetime

**Main body**

§4 (lines 621–638, 663–672) describes FP16 or BF16 inputs, five served widths and a prefix that can shrink while the parent remains available.

**Code**

Let $R_p$ denote the resident bit count and $r$ the active count. Begin with both equal to the constructor width. The scale dtype selects the converter and output type. Pack the compact codes, reorder the metadata and cast any supplied zeros to the scale dtype. Validate width changes against the resident count. Explicit truncation clones a shorter prefix and reduces that count. The release builds three compiled sources with fast math. Its default build validation requires compute capability 8.6 or higher on visible devices unless an explicit architecture list is supplied. The plugin advertises a minimum of 8.0.

`setup.py:L27` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
MINIMUM_CUDA_CAPABILITY = (8, 6)
```

`setup.py:L48-L60` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    flags = [
        "--expt-relaxed-constexpr",
        "--use_fast_math",
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "-Xcompiler",
        "-funroll-loops",
        "-Xcompiler",
        "-ffast-math",
        "-Xcompiler",
        "-finline-functions",
    ]
```

`setup.py:L64-L68` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def validate_cuda_targets():
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if arch_list:
        print(f"CUDA architecture targets: {arch_list} (TORCH_CUDA_ARCH_LIST)")
        return
```

`setup.py:L82-L93` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    unsupported = [
        capability
        for capability in capabilities
        if capability < MINIMUM_CUDA_CAPABILITY
    ]
    if unsupported:
        formatted = ", ".join(f"{major}.{minor}" for major, minor in unsupported)
        raise RuntimeError(
            "CUDA capability must be >= "
            f"{MINIMUM_CUDA_CAPABILITY[0]}.{MINIMUM_CUDA_CAPABILITY[1]}; "
            f"found {formatted}"
        )
```

`setup.py:L121-L127` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
            CUDAExtension(
                name="matgptq_cuda._CUDA",
                sources=[
                    "inference_lib/matgptq_cuda/csrc/bindings.cpp",
                    "inference_lib/matgptq_cuda/csrc/utils.cpp",
                    "inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu",
                ],
```

`inference_lib/vllm_matgptq.py:L30-L35` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def get_supported_act_dtypes(self) -> list:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80
```

`inference_lib/matgptq_cuda/matgptq_linear.py:L6-L11` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
class MatGTPQ_FeatureFlags(IntEnum):
    SYNC = 0
    ASYNC = 1
    IS_BF16 = 2

SERVABLE_BITWIDTHS = (2, 3, 4, 6, 8)
```

`inference_lib/matgptq_cuda/matgptq_linear.py:L27-L61` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        self.n_out_features: int = qweight.shape[0]
        self.n_in_features: int = qweight.shape[1]
        # Bit planes held. The packing is MSB-first, so they serve every width up to
        # this one: set `bitwidth` to switch at run time, `truncate_` to free planes.
        self.packed_bitwidth: int = bitwidth
        self._bitwidth: int = bitwidth
        self.group_size: int = group_size

        self.flag: int = (
            MatGTPQ_FeatureFlags.ASYNC
            + MatGTPQ_FeatureFlags.IS_BF16 * (scales.dtype == torch.bfloat16)
        )

        self.matgptq_qweight: torch.Tensor = torch.nn.Parameter(
            torch.ops.matgptq_cuda.pack_matgptq_qweights(
                qweight, 
                self.n_out_features, 
                self.n_in_features, 
                self.bitwidth, 
                self.group_size, 
                self.flag), 
            requires_grad=False)
        self.matgptq_scales: torch.Tensor = torch.nn.Parameter(
            torch.ops.matgptq_cuda.reorder_matgptq_scales(
                scales, 
                self.n_out_features, 
                self.n_in_features, 
                self.group_size
            ), 
            requires_grad=False
        )
        self.matgptq_zeros: torch.Tensor | None = None if zeros is None else torch.nn.Parameter(
            torch.ops.matgptq_cuda.reorder_matgptq_scales(
                zeros.to(scales.dtype).reshape(scales.shape), self.n_out_features, self.n_in_features, self.group_size),
            requires_grad=False)
```

`inference_lib/matgptq_cuda/matgptq_linear.py:L63-L85` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    @property
    def bitwidth(self) -> int:
        return self._bitwidth

    @bitwidth.setter
    def bitwidth(self, bitwidth: int) -> None:
        if bitwidth not in SERVABLE_BITWIDTHS:
            raise ValueError(f"bitwidth must be one of {SERVABLE_BITWIDTHS}, got {bitwidth}")
        if bitwidth > self.packed_bitwidth:
            raise ValueError(f"only {self.packed_bitwidth} bit planes are held, cannot serve {bitwidth} bits")
        self._bitwidth = bitwidth

    @torch.no_grad()
    def truncate_(self, bitwidth: int) -> "MatGPTQLinear":
        """Keep only the top `bitwidth` bit planes (a prefix of the packing)."""
        self.bitwidth = min(self._bitwidth, bitwidth)  # validates the width
        if bitwidth not in SERVABLE_BITWIDTHS or bitwidth > self.packed_bitwidth:
            raise ValueError(f"cannot truncate {self.packed_bitwidth} planes to {bitwidth}")
        plane_words = self.n_out_features * self.n_in_features // 32
        self.matgptq_qweight = torch.nn.Parameter(
            self.matgptq_qweight[: bitwidth * plane_words].clone(), requires_grad=False)
        self.packed_bitwidth = bitwidth
        return self
```

**Comparison**

**Same prefix semantics.** Setting `bitwidth` changes only what is read and can be reversed up to $R_p$. Calling `truncate_` frees the dropped portion of this parameter and constrains future choices. A 4-bit resident layer can serve 2, 3 or 4 bits. Serving 6 then requires access to a larger packing. The build check is stricter than the plugin minimum. Support for every Ampere configuration cannot be inferred from the plugin alone.

<a id="step-30"></a>

## 30 · Validate and allocate the packed coefficient payload

**Main body**

§4, second component (lines 663–672), specifies five buffers of widths $2+1+1+2+2$ and an exact $r$-bit coefficient read. The main body does not give the packer’s input contract.

**Code**

The packer expects a contiguous unsigned matrix of compact $R_p$-bit values. Group sizes are 128 here, with 32 and whole-row (`-1`) also admitted. It swizzles the CPU copy, splits fields and builds one contiguous array of 32-bit words with plane stride $F=MN/32$. The resulting tensor returns to CUDA.

`inference_lib/matgptq_cuda/csrc/bindings.cpp:L50-L65` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  TORCH_CHECK(qweights.dtype() == torch::kUInt8, "qweights must be uint8");
  TORCH_CHECK(qweights.is_contiguous(), "qweights must be contiguous");
  TORCH_CHECK(qweights.dim() == 2, "qweights must be 2D (n_out_features, n_in_features)");
  TORCH_CHECK(qweights.size(0) == n_out_features, "n_out_features does not match qweights.size(0)");
  TORCH_CHECK(qweights.size(1) == n_in_features, "n_in_features does not match qweights.size(1)");
  TORCH_CHECK(bitwidth == 2 || bitwidth == 3 || bitwidth == 4 || bitwidth == 6 || bitwidth == 8, "bitwidth must be one of {2, 3, 4, 6, 8}");
  TORCH_CHECK(group_size == -1 || group_size == 32 || group_size == 128, "group_size must be one of {-1, 32, 128}");
  if (group_size != -1) {
    TORCH_CHECK(n_in_features % group_size == 0, "group_size must divide n_in_features. Got group_size=", group_size,", n_in_features=", n_in_features);
  }
  
  if (bitwidth < 8) {
    TORCH_CHECK(qweights.numel() == 0 || qweights.max().item<uint8_t>() < (1 << bitwidth),
                "qweights must be ", bitwidth, "-bit codes (values < ", 1 << bitwidth,
                "); to keep only the top bits of a master, shift it right first");
  }
```

`inference_lib/matgptq_cuda/csrc/bindings.cpp:L69-L85` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  auto buffer0 = torch::zeros({n_out_features * n_in_features / 32}, torch::dtype(torch::kUInt64).device(torch::kCPU));
  auto buffer1 = torch::zeros({n_out_features * n_in_features / 32}, torch::dtype(torch::kUInt32).device(torch::kCPU));
  auto buffer2 = torch::zeros(n_out_features * n_in_features / 32, torch::dtype(torch::kUInt32).device(torch::kCPU));
  auto buffer3 = torch::zeros(n_out_features * n_in_features / 32, torch::dtype(torch::kUInt64).device(torch::kCPU));
  auto buffer4 = torch::zeros(n_out_features * n_in_features / 32, torch::dtype(torch::kUInt64).device(torch::kCPU));
  auto matgptq_weights = torch::zeros({bitwidth * n_out_features * n_in_features / 32}, torch::dtype(torch::kUInt32).device(torch::kCPU));

  u8 *w_swizzled = new u8[n_out_features * n_in_features];
  swizzle_weights(bitwidth, n_out_features, n_in_features, (u8 *)qweights.to(torch::kCPU).contiguous().data_ptr(), w_swizzled, features.flags.is_bf16);
  split_up_n_bits(bitwidth, n_out_features, n_in_features, w_swizzled, (u64 *)buffer0.data_ptr(), (u32 *)buffer1.data_ptr(), (u32 *)buffer2.data_ptr(), (u64 *)buffer3.data_ptr(),
                  (u64 *)buffer4.data_ptr());

  int offset = (n_out_features * n_in_features) / 32;
  u32 *v_base = (u32 *)matgptq_weights.data_ptr();

  swizzle_matgptq(bitwidth, offset, (u64 *)buffer0.data_ptr(), (u32 *)buffer1.data_ptr(), (u32 *)buffer2.data_ptr(), (u64 *)buffer3.data_ptr(), (u64 *)buffer4.data_ptr(), v_base, v_base + offset,
                  v_base + 2 * offset, v_base + 3 * offset, v_base + 4 * offset, v_base + 5 * offset, v_base + 6 * offset, v_base + 7 * offset);
```

`inference_lib/matgptq_cuda/csrc/bindings.cpp:L87-L89` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  delete[] w_swizzled;

  return matgptq_weights.to(torch::kCUDA, dev);
```

**Comparison**

**Same coefficient count.** The final payload occupies $R_p F$ words plus separate metadata and optional permutation. CPU scratch buffers are temporary. The loops below assume full $16$-row tiles, four consecutive $16$-column tiles and, for the staged path here, $128\mid N$. The initial checks alone do not guarantee safe arbitrary tail shapes.

<a id="step-31"></a>

## 31 · Permute coefficients into tensor-core lane order

**Main body**

§4, first and second components (lines 633–638, 663–669), put weights in the 16-row operand and specify offline register-layout permutation. The main body gives no lane map.

**Code**

Traverse $16\times16$ tiles in order of increasing output-row tile, input tiles innermost. Lane $\ell=4j+k$ receives adjacent column pairs starting at $(j,2k),(j+8,2k),(j,2k+8),(j+8,2k+8)$ relative to the tile. Then reorder those eight values for the chosen converter.

`inference_lib/matgptq_cuda/csrc/utils.cpp:L30-L48` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  for (int _i = 0; _i < m; _i += 16) {
    for (int _j = 0; _j < n; _j += 16) {
      for (u64 j = 0; j < 8; j++) {
        for (u64 k = 0; k < 4; k++) {
          *(output++) = input[n * (_i + j) + _j + 2 * k + 0];
          *(output++) = input[n * (_i + j) + _j + 2 * k + 1];

          *(output++) = input[n * (_i + j + 8) + _j + 2 * k + 0];
          *(output++) = input[n * (_i + j + 8) + _j + 2 * k + 1];

          *(output++) = input[n * (_i + j) + 8 + _j + 2 * k + 0];
          *(output++) = input[n * (_i + j) + 8 + _j + 2 * k + 1];

          *(output++) = input[n * (_i + j + 8) + 8 + _j + 2 * k + 0];
          *(output++) = input[n * (_i + j + 8) + 8 + _j + 2 * k + 1];
        }
      }
    }
  }
```

`inference_lib/matgptq_cuda/csrc/utils.cpp:L50` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  if (!is_bf16) {
```

`inference_lib/matgptq_cuda/csrc/utils.cpp:L52-L65` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
    for (int i = 0; i < m * n; i += 8) {
      u8 base[8] = {output_host_updated_base[0], output_host_updated_base[1], output_host_updated_base[2], output_host_updated_base[3],
                    output_host_updated_base[4], output_host_updated_base[5], output_host_updated_base[6], output_host_updated_base[7]};

      output_host_updated_base[0] = base[0];
      output_host_updated_base[4] = base[1];
      output_host_updated_base[1] = base[2];
      output_host_updated_base[5] = base[3];
      output_host_updated_base[2] = base[4];
      output_host_updated_base[6] = base[5];
      output_host_updated_base[3] = base[6];
      output_host_updated_base[7] = base[7];

      output_host_updated_base += 8;
```

`inference_lib/matgptq_cuda/csrc/utils.cpp:L75-L91` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
    for (int i = 0; i < m * n; i += 8) {
      auto w = output_host_updated_base;
      std::swap(w[2 * 2], w[2 * 2 + 1]);

      const u8 base[8] = {output_host_updated_base[0], output_host_updated_base[1], output_host_updated_base[2], output_host_updated_base[3],
                          output_host_updated_base[4], output_host_updated_base[5], output_host_updated_base[6], output_host_updated_base[7]};

      output_host_updated_base[0] = base[6];
      output_host_updated_base[1] = base[0];
      output_host_updated_base[2] = base[2];
      output_host_updated_base[3] = base[5];
      output_host_updated_base[4] = base[7];
      output_host_updated_base[5] = base[1];
      output_host_updated_base[6] = base[3];
      output_host_updated_base[7] = base[4];

      output_host_updated_base += 8;
```

**Comparison**

**Implementation of the stated permutation.** Read in destination order, the source indices are $[0,2,4,6,1,3,5,7]$ for FP16 and $[6,0,2,4,7,1,3,5]$ for BF16, including the initial swap of indices 4 and 5. This lane layout is independent of the earlier activation-order permutation.

<a id="step-32"></a>

## 32 · Split four tiles into high-to-low bit fields

**Main body**

§4, second component (lines 663–669), counts the most significant bit as position 1 and groups positions $(1,2),(3),(4),(5,6),(7,8)$.

**Code**

For each 64-column span and lane, concatenate the corresponding eight swizzled values from each of four tiles. Left-align the compact prefix in an 8-bit byte. In zero-based bit numbering from the low end, extract $7{:}6$, $5$, $4$, $3{:}2$, $1{:}0$. Write each field at slot $8t+j$ in its temporary buffer.

`inference_lib/matgptq_cuda/csrc/utils.cpp:L172-L174` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  // Assumes buffers are zero'd before calling.
  int cnt = 0;
  for (u32 i = 0; i < (m * n) / (4 * 16 * 16); i++) {
```

`inference_lib/matgptq_cuda/csrc/utils.cpp:L177-L180` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
    const u8 *__w = input + i * 16 * 16 * 4;
    for (int lane_id = 0; lane_id < 32; lane_id++) {
      // Each warp is responsible locally for 8 values in a tile.
      const u8 *_w = __w + lane_id * 8;
```

`inference_lib/matgptq_cuda/csrc/utils.cpp:L183-L185` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
      for (u64 t = 0; t < 4; t++) {
        const u8 *w = _w + t * 16 * 16;
        for (u64 j = 0; j < 8; j++) {
```

`inference_lib/matgptq_cuda/csrc/utils.cpp:L190-L218` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
          const u32 q = static_cast<u32>(*(w++)) << (8 - bitwidth);
          const u64 top = (q >> 6u) & 0b11u; // bits 7-6 -> v0
          const u32 bit5 = (q >> 5u) & 0b1u; // bit 5    -> v1
          const u32 bit4 = (q >> 4u) & 0b1u; // bit 4    -> v2
          const u64 mid = (q >> 2u) & 0b11u; // bits 3-2 -> v3
          const u64 low = q & 0b11u;         // bits 1-0 -> v4
          (*buffer0) |= (top << ((t * 8ull + j) * 2ull));
          (*buffer1) |= (static_cast<u32>(bit5) << (t * 8ull + j));
          if (bitwidth >= 4) {
            (*buffer2) |= (static_cast<u32>(bit4) << (t * 8ull + j));
            if (bitwidth >= 6) {
              (*buffer3) |= (mid << ((t * 8ull + j) * 2ull));
              if (bitwidth >= 8) {
                (*buffer4) |= (low << ((t * 8ull + j) * 2ull));
              }
            }
          }
        }
      }
      cnt++;
      buffer0++;
      buffer1++;
      if (bitwidth >= 4)
        buffer2++;
      if (bitwidth >= 6)
        buffer3++;
      if (bitwidth >= 8)
        buffer4++;
    }
```

**Comparison**

**Same five groups.** Dropped low bits are already zero. At 2 bits the temporary bit-5 buffer can still be touched, but the final packing emits only the two top slabs. Changing the resident width preserves every earlier slab.

<a id="step-33"></a>

## 33 · Interleave the fields and reorder group metadata

**Main body**

§4 (lines 663–672) specifies four-bit conversion units and a prefix layout. The main body does not define bit positions inside words or where each scale and zero resides.

**Code**

The two-bit reducer interleaves fields from pairs of tiles. The one-bit reducer places four tiles in reverse bit significance within each nibble. The two routines below are applied in the order of the field buffers. Scales and zeros use the same row-tile-major traversal in both dtypes.

`inference_lib/matgptq_cuda/csrc/utils.cpp:L109-L159` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  auto reduce = [](u32 b) -> u32 {
    u32 res = ((b) & 0b11u) | (((b >> 2u) & 0b11u) << 4u) | (((b >> 4u) & 0b11u) << 8u) | (((b >> 6u) & 0b11u) << 12u) | (((b >> 8u) & 0b11u) << 16u) | (((b >> 10u) & 0b11u) << 20u) |
              (((b >> 12u) & 0b11u) << 24u) | (((b >> 14u) & 0b11u) << 28u);

    b >>= 16u;

    res |= (((b) & 0b11u) | (((b >> 2u) & 0b11u) << 4u) | (((b >> 4u) & 0b11u) << 8u) | (((b >> 6u) & 0b11u) << 12u) | (((b >> 8u) & 0b11u) << 16u) | (((b >> 10u) & 0b11u) << 20u) |
            (((b >> 12u) & 0b11u) << 24u) | (((b >> 14u) & 0b11u) << 28u))
           << 2u;

    return res;
  };

  auto reduce_1_0 = [](u32 b) {
    u32 res = 0;

    for (int j = 0; j < 2; j++) {
      for (int i = 0; i < 2; i++) {
        res |= (((b >> (8 * i + 0u)) & 0b1) << (0u + (3 - (2 * j + i)))) | (((b >> (8 * i + 1u)) & 0b1) << (4u + (3 - (2 * j + i)))) | (((b >> (8 * i + 2u)) & 0b1) << (8u + (3 - (2 * j + i)))) |
               (((b >> (8 * i + 3u)) & 0b1) << (12u + (3 - (2 * j + i)))) | (((b >> (8 * i + 4u)) & 0b1) << (16u + (3 - (2 * j + i)))) | (((b >> (8 * i + 5u)) & 0b1) << (20u + (3 - (2 * j + i)))) |
               (((b >> (8 * i + 6u)) & 0b1) << (24u + (3 - (2 * j + i)))) | (((b >> (8 * i + 7u)) & 0b1) << (28u + (3 - (2 * j + i))));
      }
      b >>= 16u;
    }
    return res;
  };

  for (u32 i = 0; i < buffer_size; i++) {
    u64 b = buffer0[i];
    v0_lower[i] = reduce(b);
    v0_higher[i] = reduce(static_cast<u32>(b >> 32ull));

    if (bitwidth >= 3) {
      v1[i] = reduce_1_0(buffer1[i]);
      if (bitwidth >= 4) {
        v2[i] = reduce_1_0(buffer2[i]);

        if (bitwidth >= 6) {
          u64 b = buffer3[i];
          v3_lower[i] = reduce(b);
          v3_higher[i] = reduce(static_cast<u32>(b >> 32ull));

          if (bitwidth >= 8) {
            u64 b = buffer4[i];
            v4_lower[i] = reduce(b);
            v4_higher[i] = reduce(static_cast<u32>(b >> 32ull));
          }
        }
      }
    }
  }
```

`inference_lib/matgptq_cuda/csrc/bindings.cpp:L109-L125` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  if (scales_cpu.dtype() == torch::kFloat16) {
    auto* scales_ptr = scales_cpu.data_ptr<at::Half>();
    auto* matgptq_scale_ptr = matgptq_scales.data_ptr<at::Half>();

    if (group_size == -1) {
      std::memcpy(matgptq_scale_ptr, scales_ptr, scales_cpu.nbytes());
    } else {
      int64_t groups = n_in_features / group_size;
      int64_t out_idx = 0;

      for (int64_t i = 0; i < n_out_features; i += 16) {
        for (int64_t j = 0; j < groups; j++) {
          for (int64_t k = 0; k < 16; k++) {
            matgptq_scale_ptr[out_idx++] = scales_ptr[(i + k) * groups + j];
          }
        }
      }
```

`inference_lib/matgptq_cuda/csrc/bindings.cpp:L127-L145` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  } else {
    auto* scales_ptr = scales_cpu.data_ptr<at::BFloat16>();
    auto* matgptq_scale_ptr = matgptq_scales.data_ptr<at::BFloat16>();

    if (group_size == -1) {
      std::memcpy(matgptq_scale_ptr, scales_ptr, scales_cpu.nbytes());
    } else {
      int64_t groups = n_in_features / group_size;
      int64_t out_idx = 0;

      for (int64_t i = 0; i < n_out_features; i += 16) {
        for (int64_t j = 0; j < groups; j++) {
          for (int64_t k = 0; k < 16; k++) {
            matgptq_scale_ptr[out_idx++] = scales_ptr[(i + k) * groups + j];
          }
        }
      }
    }
  }
```

**Comparison**

**Implementation choice.** In each slab the word index is $32a+\ell$ for four-tile group $a$ and lane $\ell$. For tile $t=0,\ldots,3$ and swizzled value $j=0,\ldots,7$, each two-bit field uses slab $\lfloor t/2\rfloor$ within its pair and bit offset $4j+2(t\bmod 2)$. A singleton uses offset $4j+3-t$. The five groups start at slab numbers $0,2,3,4,6$. Group metadata is physically ordered $[M/16,G,16]$, with group index inside the row tile. Whole-row metadata is copied directly.

<a id="step-34"></a>

## 34 · Enter the CUDA multiply with token rows

**Main body**

§4, first component (lines 621–638), gives $Y=X_{\rm row}W_D$ with the decoded matrix oriented as input by output. In the fitting notation $W_D=D_r(Q)^\top$ after accounting for $P$.

**Code**

The Python operator forwards its arguments to the compiled extension. The binding checks plane availability, uses the second-to-last input dimension as the row count $b$, allocates a two-dimensional $[b,M]$ output and passes raw pointers and the current CUDA stream. The scale-derived feature flag determines the output dtype. The compile-time shape function also returns two dimensions. An empty row count triggers no launch.

`inference_lib/matgptq_cuda/matgptq_linear.py:L87-L100` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.ops.matgptq_cuda.matmul_matgptq(
            x,
            self.matgptq_qweight,
            self.matgptq_scales,
            self.n_out_features,
            self.n_in_features,
            self.bitwidth,
            self.group_size,
            self.flag,
            self.matgptq_zeros,
        )
        return out
```

`inference_lib/matgptq_cuda/__init__.py:L39-L49` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    return matgptq_cuda._CUDA.matmul_matgptq(
        input,
        matgptq_weights,
        matgptq_scales,
        n_out_features,
        n_in_features,
        bitwidth,
        group_size,
        feature_flag,
        matgptq_zeros,
    )
```

`inference_lib/matgptq_cuda/__init__.py:L63-L66` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    return input.new_empty(
        (input.shape[-2], n_out_features), 
        dtype=torch.bfloat16 if feature_flag & 2 else torch.float16
    )
```

`inference_lib/matgptq_cuda/csrc/bindings.cpp:L165-L180` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  if (matgptq_zeros.has_value()) {
    TORCH_CHECK(matgptq_zeros->device() == matgptq_scales.device(), "matgptq_zeros must be on the scales' device");
    TORCH_CHECK(matgptq_zeros->dtype() == matgptq_scales.dtype(), "matgptq_zeros must have the scales' dtype");
    TORCH_CHECK(matgptq_zeros->numel() == matgptq_scales.numel(), "matgptq_zeros must have one value per scale");
    TORCH_CHECK(matgptq_zeros->is_contiguous(), "matgptq_zeros must be contiguous");
  }
  torch::checkAllSameGPU("matmul_matgptq", {{input, "input", 0}, {matgptq_weights, "matgptq_weights", 1}, {matgptq_scales, "matgptq_scales", 2}});
  TORCH_CHECK(matgptq_weights.dtype() == torch::kUInt32, "matgptq_weights must be uint32");
  TORCH_CHECK(matgptq_weights.is_contiguous(), "matgptq_weights must be contiguous");
  TORCH_CHECK(matgptq_weights.dim() == 1, "qweights must be 1D");
  // A packing of R bit planes serves every bitwidth <= R: the planes are MSB-first, so a
  // narrower slice reads a prefix of them.
  const int64_t plane_words = n_out_features * n_in_features / 32;
  TORCH_CHECK(matgptq_weights.size(0) % plane_words == 0, "matgptq_weights is not a whole number of bit planes");
  TORCH_CHECK(matgptq_weights.size(0) / plane_words >= bitwidth, "matgptq_weights holds ",
              matgptq_weights.size(0) / plane_words, " bit planes, too few for bitwidth ", bitwidth);
```

`inference_lib/matgptq_cuda/csrc/bindings.cpp:L188-L213` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cpp
  Features features = Features{._ = static_cast<u32>(feature_flag)};
  int dev = matgptq_weights.get_device();
  // The kernels cache per-device launch configuration and query the current device.
  const c10::cuda::CUDAGuard device_guard(dev);

  auto k = input.size(-2);

  auto output_dev = (features.flags.is_bf16) ? torch::kBFloat16 : torch::kFloat16;
  auto output = torch::empty({k, n_out_features}, torch::dtype(output_dev).device(torch::kCUDA, dev));

  matmul_matgptq_host(
    bitwidth, 
    group_size, 
    n_out_features, 
    n_in_features, 
    k, 
    matgptq_weights.data_ptr(), 
    matgptq_scales.data_ptr(), 
    matgptq_zeros.has_value() ? matgptq_zeros->data_ptr() : nullptr,
    input.data_ptr(), 
    output.data_ptr(),
    at::cuda::getCurrentCUDAStream(dev), 
    features
  );

  return output;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L1046-L1051` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  // An empty batch has nothing to compute, and a grid with no blocks is an invalid launch.
  if (k == 0) {
    return 0;
  }
  const auto *packed = reinterpret_cast<const u32 *>(matgptq_weights);
  const int64_t offset = (m * n) / 32;
```

**Comparison**

**Same matrix operation for a contiguous $[b,N]$ input of matching dtype.** A token row here may come from a flattened batch and sequence. This binding does not multiply all leading dimensions together or restore them. Calling it directly with a multi-sequence tensor leaves leading rows outside its count. The full-resident and vLLM wrappers explicitly handle that shape.

<a id="step-35"></a>

## 35 · Choose the direct or staged kernel

**Main body**

§4, third component (lines 673–678), assigns a direct load to $b\le4$ and staged reuse to larger batches.

**Code**

The dispatcher caches the environment override. The template type also depends on BF16 versus FP16 and whether an explicit zero pointer is present. The default policy considers shape and precision before choosing a small-batch implementation.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L925-L934` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
SmallBatchKernel small_batch_kernel() {
  static const auto backend = [] {
    const char *value = std::getenv("MATGPTQ_SMALL_BATCH_KERNEL");
    if (value == nullptr || std::strcmp(value, "auto") == 0) return SmallBatchKernel::Auto;
    if (std::strcmp(value, "direct") == 0) return SmallBatchKernel::Direct;
    if (std::strcmp(value, "tensorcore") == 0) return SmallBatchKernel::Tensorcore;
    throw std::invalid_argument("MATGPTQ_SMALL_BATCH_KERNEL must be auto, direct, or tensorcore");
  }();
  return backend;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L991-L1000` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  if constexpr (GROUP_SIZE == -1 && BITS >= 6) {
    if (p.batch_size >= 3 && p.m > 32 * device_sm_count() && p.n > 8192) return false;
  }
  // FP16's 4-bit decoder has a different register/occupancy crossover from
  // BF16 on long reductions; retain staged MMA at batches 3/4 there.
  if constexpr (std::is_same_v<typename Weight_t::Scalar_t, half> && BITS == 4 && GROUP_SIZE == 128) {
    if (p.batch_size >= 3 && p.m > 32 * device_sm_count() && p.n > 8192) return false;
  }
  return true;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L1002-L1031` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS, class Weight_t, class Launch>
void dispatch_group_size(int group_size, Launch &launch) {
  if (group_size == -1) {
    launch.template operator()<BITS, -1, Weight_t>();
  } else if (group_size == 32) {
    launch.template operator()<BITS, 32, Weight_t>();
  } else {
    launch.template operator()<BITS, 128, Weight_t>();
  }
}

template <class Weight_t, class Launch>
void dispatch_kernel(int bitwidth, int group_size, Launch &launch) {
  switch (bitwidth) {
  case 2:
    dispatch_group_size<2, Weight_t>(group_size, launch);
    break;
  case 3:
    dispatch_group_size<3, Weight_t>(group_size, launch);
    break;
  case 4:
    dispatch_group_size<4, Weight_t>(group_size, launch);
    break;
  case 6:
    dispatch_group_size<6, Weight_t>(group_size, launch);
    break;
  default:
    dispatch_group_size<8, Weight_t>(group_size, launch);
  }
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L1078-L1104` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  const auto small_backend = small_batch_kernel();
  auto launch = [&]<int BITS, int GROUP_SIZE, class Weight_t>() {
    const bool use_direct = problem.batch_size <= 4 &&
        small_backend != SmallBatchKernel::Tensorcore &&
        (small_backend == SmallBatchKernel::Direct || prefer_direct_mma<BITS, GROUP_SIZE, Weight_t>(problem));
    if (use_direct) {
      launch_small_direct_batch<BITS, GROUP_SIZE, Weight_t>(problem);
    } else {
      launch_batched_tile<BITS, GROUP_SIZE, Weight_t>(problem);
    }
  };

  if (features.flags.is_bf16) {
    if (matgptq_zeros != nullptr) {
      dispatch_kernel<WithZeros<Bfloat16Weight>>(bitwidth, group_size, launch);
    } else {
      dispatch_kernel<Bfloat16Weight>(bitwidth, group_size, launch);
    }
  } else if (matgptq_zeros != nullptr) {
    dispatch_kernel<WithZeros<Float16Weight>>(bitwidth, group_size, launch);
  } else {
    dispatch_kernel<Float16Weight>(bitwidth, group_size, launch);
  }

  if (!features.flags.is_async) {
    CHECK_CUDA(cudaDeviceSynchronize());
  }
```

**Comparison**

**Different cutoff in specific cases.** Under `auto`, for $b=3,4$, $M>32S$ and $N>8192$ with $S$ streaming multiprocessors, the staged kernel handles FP16 4-bit groups of 128 and whole-row groups at 6 or 8 bits. All other positive $b\le4$ use direct loading. `direct` forces the small-batch direct path and `tensorcore` forces staging. Above four rows the staged path always runs. Both paths use tensor cores, with different reduction trees.

<a id="step-36"></a>

## 36 · Select the direct reduction split

**Main body**

§4, third component (lines 673–675), describes direct streaming without specifying how warps divide the input dimension.

**Code**

Launch one block per 16 output rows. Choose $K$ reduction warps in the stated order based on $N$, $M$, device size, batch size, group size and bits.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L687-L695` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
static u32 device_sm_count() {
  static const u32 count = [] {
    int device = 0, sms = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return static_cast<u32>(sms);
  }();
  return count;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L940-L973` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  auto launch = [&]<int WARPS_K>() {
    gptq_matryoshka_direct<BITS, GROUP_SIZE, BATCH, WARPS_K, Weight_t>
        <<<p.m / 16, 32 * WARPS_K, 0, p.stream>>>(
            p.m, p.n, p.weights, reinterpret_cast<const Scalar_t *>(p.scales),
            reinterpret_cast<const Scalar_t *>(p.zeros),
            reinterpret_cast<const Group_t *>(p.input), reinterpret_cast<Scalar_t *>(p.output), p.code_zero);
  };
  const u32 m = p.m, n = p.n;
  // A narrow matrix has at most one block per SM; use more warps to shorten its
  // serial reduction. Short reductions need fewer warps, including partial tiles.
  if (n <= 128) launch.template operator()<2>();
  else if (n <= 256) launch.template operator()<4>();
  else if (n <= 512) launch.template operator()<8>();
  else {
    // Direct MMA has no activation-stage barriers. More K warps shorten the
    // dependency chain on narrow layers; wide layers need fewer warps per CTA
    // to avoid extra occupancy waves. Long reductions favor eight over sixteen.
    if (n > 1024 && m <= 16 * device_sm_count()) launch.template operator()<32>();
    else if (m <= 32 * device_sm_count()) launch.template operator()<16>();
    else if (m <= 64 * device_sm_count()) {
      if constexpr (BITS <= 3 && BATCH <= 2) {
        if (n <= 8192) launch.template operator()<16>();
        else launch.template operator()<8>();
      } else launch.template operator()<8>();
    } else {
      // Fine-group, high-bitwidth weights raise the live register count. On
      // tall layers two-warp blocks avoid the tail-wave penalty of four.
      if constexpr (GROUP_SIZE == 32 && BITS >= 6) {
        if (m >= 128 * device_sm_count()) launch.template operator()<2>();
        else launch.template operator()<4>();
      } else launch.template operator()<4>();
    }
  }
}
```

**Comparison**

**Implementation choice.** The first matching condition wins. For the active group size, the last branch uses four warps. Each warp starts at a different 64-column tile and advances by $K$ tiles, so changing the split changes the FP32 summation order.

<a id="step-37"></a>

## 37 · Select the staged token tile and handle shape exceptions

**Main body**

§4, third component (lines 673–678), gives $T\in\{8,16,32,64\}$ and selection by shape, batch, width and occupancy. The main body gives no exception table.

**Code**

In the template calls below, the three numeric arguments following `GROUP_SIZE` denote $(T,W_M,K)$, the token tile, number of output-row warps and reduction split. A split is admissible when $64K$ divides $N$. Test the special cases first with `row_blocks` equal to $\lceil M/64\rceil$. If none fires, choose a tile by batch size, then halve it for $M<8192$ and $b\ge32$.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L682-L685` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
static constexpr int BATCHED_WARPS_M = 4;
static constexpr int BATCHED_WIDE_WARPS_M = 8;
static constexpr int BATCHED_NARROW_WARPS_M = 2;
static constexpr int BATCHED_WARPS_K = 2;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L742-L745` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int WARPS_K>
constexpr bool batched_stage_divides(u32 n) {
  return n % (64u * WARPS_K) == 0;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L848-L884` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
bool launch_batched_exception(const Problem &p) {
  const u32 sms = device_sm_count();
  const u32 row_blocks = updiv(p.m, 16 * BATCHED_WARPS_M);
  const u32 batch_size = p.batch_size;
  if (2 * row_blocks < sms && batch_size >= 9 && batch_size <= 64) {
    if (batch_size <= 16 && batched_stage_divides<8>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 8, BATCHED_NARROW_WARPS_M, 8, Weight_t>(p);
      return true;
    }
    if (batch_size > 16 && batch_size <= 32 && batched_stage_divides<8>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 16, BATCHED_WARPS_M, 8, Weight_t>(p);
      return true;
    }
    if (batch_size > 32 && batched_stage_divides<4>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 32, BATCHED_WARPS_M, 4, Weight_t>(p);
      return true;
    }
    return false;
  }
  const bool half_filled = 2 * row_blocks >= sms && row_blocks < sms;
  if constexpr (BITS <= 4) {
    if (half_filled && batch_size >= 17 && batch_size <= 32 && batched_stage_divides<4>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 16, BATCHED_WARPS_M, 4, Weight_t>(p);
      return true;
    }
    if ((batch_size >= 48 && p.m >= 8192 && p.m < 16384) || (batch_size >= 128 && half_filled)) {
      launch_batched_k<BITS, GROUP_SIZE, 32, BATCHED_WIDE_WARPS_M, 2, Weight_t>(p);
      return true;
    }
  }
  if (batch_size >= 5 && batch_size <= 8 && row_blocks >= sms && 2 * row_blocks < 3 * sms &&
      batched_stage_divides<4>(p.n)) {
    launch_batched_k<BITS, GROUP_SIZE, 8, BATCHED_NARROW_WARPS_M, 4, Weight_t>(p);
    return true;
  }
  return false;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L887-L890` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
void launch_batched_tile(const Problem &p) {
  if (launch_batched_exception<BITS, GROUP_SIZE, Weight_t>(p)) {
    return;
  }
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L896` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  int tile = p.batch_size <= 8 ? 8 : p.batch_size <= 16 ? 16 : p.batch_size <= 32 ? 32 : 64;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L902-L919` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  if (p.m < 8192 && p.batch_size >= 32) {
    tile /= 2;
  }
  switch (tile) {
    case 8:
      launch_batched_rows<BITS, GROUP_SIZE, 8, Weight_t>(p);
      break;
    case 16:
      launch_batched_rows<BITS, GROUP_SIZE, 16, Weight_t>(p);
      break;
    case 32:
      launch_batched_rows<BITS, GROUP_SIZE, 32, Weight_t>(p);
      break;
    default:
      launch_batched_rows<BITS, GROUP_SIZE, 64, Weight_t>(p);
      break;
  }
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L816-L819` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
void launch_batched_rows(const Problem &p) {
  if constexpr (BATCH_TILE == 8) {
    launch_batched_small<BITS, GROUP_SIZE, Weight_t>(p);
  } else {
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L823-L830` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    if constexpr (BATCH_TILE >= 32) {
      if (p.m >= 16384) {
        return launch_batched<BITS, GROUP_SIZE, BATCH_TILE, BATCHED_WIDE_WARPS_M, Weight_t>(p);
      }
    }
    launch_batched<BITS, GROUP_SIZE, BATCH_TILE, BATCHED_WARPS_M, Weight_t>(p);
  }
}
```

**Comparison**

**Same tile family, additional rules.** An exception chooses all three parameters at once. Otherwise $T=8$ uses its own joint selection below. For the other tiles $W_M=8$ only at $T\ge32$ and $M\ge16384$, and 4 elsewhere.

<a id="step-38"></a>

## 38 · Choose staged reduction warps by occupancy

**Main body**

§4, third component (lines 675–678), invokes the CUDA occupancy API for the reduction split. The main body does not supply the test for fitting in one wave or its fallbacks.

**Code**

Query active blocks per multiprocessor for the actual template instantiation and cache the result. The SM count in step 36 is also cached statically on first use. A single wave means $\lceil M/16\rceil K$ fits the resident warp count. For $T=8$ try splits $8,4,2$ in that order, each with four output warps when enough row blocks exist, then two. For the other tiles the extra split tests run only through batch 16. The launch grid covers row and token tiles independently.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L716-L728` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, int WARPS_K, class Weight_t>
u32 batched_resident_warps() {
  static const u32 warps = [] {
    int blocks_per_sm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        gptq_matryoshka_batched<
            BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, WARPS_K, Converter_t<BITS, Weight_t>, Weight_t>,
        32 * WARPS_M * WARPS_K, 0));
    return static_cast<u32>(blocks_per_sm) * WARPS_M * WARPS_K * device_sm_count();
  }();
  return warps;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L732-L736` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, int WARPS_K, class Weight_t>
bool batched_one_wave(u32 m) {
  return updiv(m, 16) * WARPS_K <=
         batched_resident_warps<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, WARPS_K, Weight_t>();
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L786-L813` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
void launch_batched_small(const Problem &p) {
  constexpr int T = 8;
  constexpr int WIDE = BATCHED_WARPS_M, NARROW = BATCHED_NARROW_WARPS_M;
  const bool blocks_short = updiv(p.m, 16 * WIDE) < device_sm_count();
  // Deepest split first; at each depth the four-warp grouping before the two-warp one.
  auto one_wave_split = [&]<int WARPS_K>() {
    if (!batched_stage_divides<WARPS_K>(p.n)) {
      return false;
    }
    if (!blocks_short && batched_one_wave<BITS, GROUP_SIZE, T, WIDE, WARPS_K, Weight_t>(p.m)) {
      launch_batched_k<BITS, GROUP_SIZE, T, WIDE, WARPS_K, Weight_t>(p);
      return true;
    }
    if (batched_one_wave<BITS, GROUP_SIZE, T, NARROW, WARPS_K, Weight_t>(p.m)) {
      launch_batched_k<BITS, GROUP_SIZE, T, NARROW, WARPS_K, Weight_t>(p);
      return true;
    }
    return false;
  };
  if (one_wave_split.template operator()<8>() || one_wave_split.template operator()<4>() ||
      one_wave_split.template operator()<2>()) {
    return;
  }
  if (batched_stage_divides<4>(p.n)) {
    return launch_batched_k<BITS, GROUP_SIZE, T, WIDE, 4, Weight_t>(p);
  }
  launch_batched_k<BITS, GROUP_SIZE, T, WIDE, 2, Weight_t>(p);
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L758-L777` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
void launch_batched(const Problem &p) {
  if (p.batch_size <= 16) {
    if constexpr (WARPS_M * 8 <= 32 && WARPS_M * BATCH_TILE <= 64) {
      if (batched_stage_divides<8>(p.n) &&
          batched_one_wave<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 8, Weight_t>(p.m)) {
        return launch_batched_k<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 8, Weight_t>(p);
      }
    }
    if constexpr (WARPS_M * 4 <= 32 && WARPS_M * BATCH_TILE <= 128) {
      const bool multi_wave =
          !batched_one_wave<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 2, Weight_t>(p.m) &&
          (BATCH_TILE <= 8 || BITS >= 4);
      if (batched_stage_divides<4>(p.n) &&
          (batched_one_wave<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 4, Weight_t>(p.m) || multi_wave)) {
        return launch_batched_k<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 4, Weight_t>(p);
      }
    }
  }
  launch_batched_k<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, BATCHED_WARPS_K, Weight_t>(p);
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L697-L709` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, int WARPS_K, class Weight_t>
void launch_batched_k(const Problem &p) {
  using Scalar_t = typename Weight_t::Scalar_t;
  const PackedWeights &w = p.weights;
  gptq_matryoshka_batched<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, WARPS_K, Converter_t<BITS, Weight_t>, Weight_t>
      <<<dim3(updiv(p.m, 16 * WARPS_M), updiv(p.batch_size, BATCH_TILE), 1), 32 * WARPS_M * WARPS_K, 0, p.stream>>>(
          p.m, p.n, p.batch_size,
          w.v0_lower, w.v0_higher, w.v1, w.v2, w.v3_lower, w.v3_higher, w.v4_lower, w.v4_higher,
          reinterpret_cast<const Scalar_t *>(p.scales),
          reinterpret_cast<const Scalar_t *>(p.zeros),
          reinterpret_cast<const Scalar_t *>(p.input),
          reinterpret_cast<Scalar_t *>(p.output), p.code_zero);
}
```

**Comparison**

**Same occupancy principle.** The $T=8$ fallback chooses four output warps and split 4 if divisible, else 2. Other tiles fall back to split 2 after the quoted tests. The actual split depends on the compiled kernel and GPU. Since there is no partial final stage, preserving the divisibility tests is necessary for complete sums.

<a id="step-39"></a>

## 39 · Reassemble the requested prefix and convert unsigned nibbles

**Main body**

§4, second component (lines 663–669), converts groups of four bits to FP16 or BF16 while reading exactly the active prefix.

**Code**

Use the plane stride from step 30. Plane pointers are $F$ words apart. Load two words unconditionally per lane and add fields only when the active width requires them. For each of the four fragments, reverse the interleaving of the packing step. The mask cases below extract all four fragments. Convert the eight high nibbles to 16-bit numbers. The FP16 converter interleaves them with the bit pattern for 1024 and removes the bias by subtraction or scaled FMA. BF16 inserts them into the pattern for 16 and subtracts 16. At 6 and 8 bits combine them with the low nibbles as $16\,\mathrm{high}+\mathrm{low}$.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L1060-L1069` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
      PackedWeights{
          packed,
          packed + offset,
          packed + 2 * offset,
          packed + 3 * offset,
          packed + 4 * offset,
          packed + 5 * offset,
          packed + 6 * offset,
          packed + 7 * offset,
      },
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L57-L70` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  for (u32 tile = warp; tile < n / 64; tile += WARPS_K) {
    const u32 index = row_tile * (n / 2) + tile * 32 + lane;
    const u32 v0_lo = weights.v0_lower[index], v0_hi = weights.v0_higher[index];
    u32 v1 = 0, v2 = 0, v3_lo = 0, v3_hi = 0, v4_lo = 0, v4_hi = 0;
    if constexpr (BITS >= 3) v1 = weights.v1[index];
    if constexpr (BITS >= 4) v2 = weights.v2[index];
    if constexpr (BITS >= 6) {
      v3_lo = weights.v3_lower[index];
      v3_hi = weights.v3_higher[index];
    }
    if constexpr (BITS >= 8) {
      v4_lo = weights.v4_lower[index];
      v4_hi = weights.v4_higher[index];
    }
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L186-L189` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
static constexpr u32 NIBBLE_LOW_TWO = 0x33333333u;  // bits 1-0
static constexpr u32 NIBBLE_HIGH_TWO = 0xccccccccu; // bits 3-2
static constexpr u32 NIBBLE_BIT1 = 0x22222222u;
static constexpr u32 NIBBLE_BIT0 = 0x11111111u;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L193-L237` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS>
DEVICE_INLINE u32 high_nibbles(const u32 j, const u32 v0_lower, const u32 v0_higher, const u32 v1, const u32 v2) {
  u32 bits;
  switch (j) {
  case 0:
    bits = (v0_lower << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= (v1 >> 2u) & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= (v2 >> 3u) & NIBBLE_BIT0;
    }
    break;
  case 1:
    bits = v0_lower & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= (v1 >> 1u) & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= (v2 >> 2u) & NIBBLE_BIT0;
    }
    break;
  case 2:
    bits = (v0_higher << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= v1 & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= (v2 >> 1u) & NIBBLE_BIT0;
    }
    break;
  case 3:
    bits = v0_higher & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= (v1 << 1u) & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= v2 & NIBBLE_BIT0;
    }
    break;
  default:
    bits = 0;
  }
  return bits;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L240-L272` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS>
DEVICE_INLINE u32 low_nibbles(const u32 j, const u32 v3_lower, const u32 v3_higher, const u32 v4_lower, const u32 v4_higher) {
  u32 bits2;
  switch (j) {
  case 0:
    bits2 = (v3_lower << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= v4_lower & NIBBLE_LOW_TWO;
    }
    break;
  case 1:
    bits2 = v3_lower & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= (v4_lower >> 2u) & NIBBLE_LOW_TWO;
    }
    break;
  case 2:
    bits2 = (v3_higher << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= v4_higher & NIBBLE_LOW_TWO;
    }
    break;
  case 3:
    bits2 = v3_higher & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= (v4_higher >> 2u) & NIBBLE_LOW_TWO;
    }
    break;
  default:
    bits2 = 0;
  }
  return bits2;
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L674-L678` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS, class Weight_t>
using Converter_t = std::conditional_t<
    std::is_same_v<typename Weight_t::Scalar_t, half>,
    FastInterleavedAndUnbiasedNumericArrayConverter<BITS>,
    FastInterleavedAndUnbiasedNumericArrayConverterBF16<BITS>>;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L74-L86` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    constexpr u32 MAGIC_MASK = 0b00000000011110000000000001111000u;
    h[0] = ((source >> 1u) & MAGIC_MASK) | 0x41804180u;
    h[1] = ((source >> 5u) & MAGIC_MASK) | 0x41804180u; //
    h[2] = ((source >> 9u) & MAGIC_MASK) | 0x41804180u;
    h[3] = ((source << 3u) & MAGIC_MASK) | 0x41804180u; //
    u32 DIFF_U32 = 0b01000001100000000100000110000000u;
    const auto DIFF = *reinterpret_cast<__nv_bfloat162 *>(&DIFF_U32);

    result.elems[0] -= DIFF;
    result.elems[1] -= DIFF;
    result.elems[2] -= DIFF;
    result.elems[3] -= DIFF;
    return result;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L106-L109` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    static constexpr uint32_t immLut = (0xf0 & 0xcc) | 0xaa;
    static constexpr uint32_t BOTTOM_MASK = 0x000f000f;
    static constexpr uint32_t TOP_MASK = 0x00f000f0;
    static constexpr uint32_t I4s_TO_F16s_MAGIC_NUM = 0x64006400;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L120-L128` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    const uint32_t top_i4s = i4s >> 8;
    // Extract elt_01 - (i4s & 0x000f000f) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[0]) : "r"(i4s), "n"(BOTTOM_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
    // Extract elt_23 (i4s & 0x00f000f0) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[1]) : "r"(i4s), "n"(TOP_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
    // Extract elt_45 (top_i4s & 0x000f000f) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[2]) : "r"(top_i4s), "n"(BOTTOM_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
    // Extract elt_67 (top_i4s & 0x00f000f0) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[3]) : "r"(top_i4s), "n"(TOP_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L136-L140` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    static constexpr uint32_t FP16_TOP_MAGIC_NUM = 0x64006400;
    // This is the half2 {1 / 16, 1 / 16} represented as an integer.
    static constexpr uint32_t ONE_SIXTEENTH = 0x2c002c00;
    // Haotian: Let's use {-64, -64}.
    static constexpr uint32_t NEG_64 = 0xd400d400;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L144-L150` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(h[0]) : "r"(h[0]), "r"(FP16_TOP_MAGIC_NUM));
    // Convert elt_23
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h[1]) : "r"(h[1]), "r"(ONE_SIXTEENTH), "r"(NEG_64));
    // Convert elt_45
    asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(h[2]) : "r"(h[2]), "r"(FP16_TOP_MAGIC_NUM));
    // Convert elt_67
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h[3]) : "r"(h[3]), "r"(ONE_SIXTEENTH), "r"(NEG_64));
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L279-L299` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  auto frag_a = Conv()(high_nibbles<BITS>(j, v0_lower, v0_higher, v1, v2));

  if constexpr (BITS >= 6) {
    const auto low_nibble = Conv()(low_nibbles<BITS>(j, v3_lower, v3_higher, v4_lower, v4_higher));

    // 16 * high + low in one instruction; every value is an integer <= 255, exact in
    // fp16 and bf16.
#pragma unroll
    for (int i = 0; i < 4; i++) {
      frag_a.elems[i] = __hfma2(frag_a.elems[i], sixteen, low_nibble.elems[i]);
    }
  }

  if constexpr (CENTER) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      frag_a.elems[i] = __hsub2(frag_a.elems[i], minus);
    }
  }

  return frag_a;
```

**Comparison**

**Same conversion.** Before any centering the fragment value is $a=S'(q,r)/u$, where $u=16$ through 4 bits and $u=1$ at 6 or 8 bits. The absent low two bits at 6 bits contribute zeros. All integer values through 255 are representable exactly in both operand types.

<a id="step-40"></a>

## 40 · Fold the midpoint and zero point into the scaled fragment

**Main body**

§3.1, Eq. (3) and lines 545–549, fold the offset into the zero point. §3.2, Eq. (5), gives $s(S'+\delta_r-z)$. §4 requires on-the-fly dequantization without specifying intermediate rounding.

**Code**

Write $T_f$ for the 16-bit operand dtype, $k=2^{8-r}$ and $u$ for the preceding conversion unit. The host computes `code_zero` $=(128-\delta_r)/u$. With explicit zero points, form $b_z=\operatorname{round}_{T_f}(-((z-128)/u+\mathrm{code\_zero})s)$ using FP32 arithmetic inside the cast. Both kernels then form $\operatorname{fma}_{T_f}(a,s,b_z)$ per weight. The factor $u$ returns after accumulation.

`inference_lib/matgptq_cuda/csrc/include/common.cuh:L76-L79` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
[[nodiscard]] __host__ __device__ constexpr float slice_code_zero(int bits) {
  const int dropped = 8 - bits;
  return static_cast<float>(1 << (bits - 1)) - 0.5f + 0.5f / static_cast<float>(1 << dropped);
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L172` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS> constexpr float slice_unit() { return BITS <= 4 ? 16.0f : 1.0f; }
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L178-L181` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <int BITS, class Scalar_t> DEVICE_INLINE auto folded_zero(Scalar_t z, Scalar_t scale, float code_zero) {
  const float zero = (fp16_to_float(z) - 128.0f) / slice_unit<BITS>() + code_zero;
  return fp16_to_fp162(fp32_to_fp16<Scalar_t>(-zero * fp16_to_float(scale)));
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L1054-L1055` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  const float code_zero = slice_code_zero(static_cast<int>(bitwidth)) *
                          static_cast<float>(1 << (8 - bitwidth)) / (bitwidth <= 4 ? 16.0f : 1.0f);
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L49-L55` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <class T> DEVICE_INLINE T fp32_to_fp16(float x) {
  if constexpr (std::is_same_v<T, half>) {
    return __float2half_rn(x);
  } else {
    return __float2bfloat16_rn(x);
  }
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L165` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
static constexpr int FOLD_CENTRE_MAX_BITS = 4;
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L476-L477` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  static constexpr bool FOLD_CENTRE =
      HAS_ZERO || ((BITS <= FOLD_CENTRE_MAX_BITS) && (GROUP_SIZE != -1) && (BATCH_TILE <= 16));
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L506-L523` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    if constexpr (GROUP_SIZE != -1) {
      const u32 scale_base =
          row_tile16 * (n / GROUP_SIZE) * 16 + (reduction_tile * REDUCTION_TILE / GROUP_SIZE) * 16 + lane_id / 4;
#pragma unroll
      for (u32 group = 0; group < GROUPS_PER_TILE; group++) {
        tile.scale_lower[group] = fp16_to_fp162(scales[scale_base + group * 16]);
        tile.scale_higher[group] = fp16_to_fp162(scales[scale_base + group * 16 + 8]);
        if constexpr (HAS_ZERO) {
          tile.negz_lower[group] = folded_zero<BITS>(zeros[scale_base + group * 16],
                                                     scales[scale_base + group * 16], code_zero);
          tile.negz_higher[group] = folded_zero<BITS>(zeros[scale_base + group * 16 + 8],
                                                      scales[scale_base + group * 16 + 8], code_zero);
        } else if constexpr (FOLD_CENTRE) {
          const auto minus_neg = fp16_to_fp162<Scalar_t>(fp32_to_fp16<Scalar_t>(-code_zero));
          tile.negz_lower[group] = __hmul2(minus_neg, tile.scale_lower[group]);
          tile.negz_higher[group] = __hmul2(minus_neg, tile.scale_higher[group]);
        }
      }
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L549-L554` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    for (u32 mma_tile = 0; mma_tile < 4; mma_tile++) {
      const auto sixteen = fp16_to_fp162<Scalar_t>(fp32_to_fp16<Scalar_t>(16.0f));
      const auto minus = fp16_to_fp162<Scalar_t>(fp32_to_fp16<Scalar_t>(code_zero));
      auto frag_a = convert<Conv_t, BITS, typename Weight_t::Group_t, typename Weight_t::Group_t, !FOLD_CENTRE>(
          mma_tile, tile.v0_lower, tile.v0_higher, tile.v1, tile.v2, tile.v3_lower, tile.v3_higher, tile.v4_lower,
          tile.v4_higher, sixteen, minus);
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L561-L574` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
      } else if constexpr (GROUP_SIZE != -1) {
        const u32 group = (mma_tile * MMA_K) / GROUP_SIZE;
        if constexpr (FOLD_CENTRE) {
          frag_a.elems[0] = __hfma2(frag_a.elems[0], tile.scale_lower[group], tile.negz_lower[group]);
          frag_a.elems[2] = __hfma2(frag_a.elems[2], tile.scale_lower[group], tile.negz_lower[group]);
          frag_a.elems[1] = __hfma2(frag_a.elems[1], tile.scale_higher[group], tile.negz_higher[group]);
          frag_a.elems[3] = __hfma2(frag_a.elems[3], tile.scale_higher[group], tile.negz_higher[group]);
        } else {
          frag_a.elems[0] = __hmul2(frag_a.elems[0], tile.scale_lower[group]);
          frag_a.elems[2] = __hmul2(frag_a.elems[2], tile.scale_lower[group]);
          frag_a.elems[1] = __hmul2(frag_a.elems[1], tile.scale_higher[group]);
          frag_a.elems[3] = __hmul2(frag_a.elems[3], tile.scale_higher[group]);
        }
      }
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L36-L37` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  constexpr bool FOLD_CENTRE = HAS_ZERO || (BITS <= FOLD_CENTRE_MAX_BITS && GROUP_SIZE != -1);
  constexpr int GROUPS = GROUP_SIZE == 32 ? 2 : 1;
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L71-L85` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    Group_t scale_lo[GROUPS], scale_hi[GROUPS], negz_lo[GROUPS], negz_hi[GROUPS];
    if constexpr (GROUP_SIZE != -1) {
      const u32 base = row_tile * (n / GROUP_SIZE) * 16 + (tile * 64 / GROUP_SIZE) * 16 + lane / 4;
#pragma unroll
      for (int g = 0; g < GROUPS; ++g) {
        scale_lo[g] = fp16_to_fp162(scales[base + g * 16]);
        scale_hi[g] = fp16_to_fp162(scales[base + g * 16 + 8]);
        if constexpr (HAS_ZERO) {
          negz_lo[g] = folded_zero<BITS>(zeros[base + g * 16], scales[base + g * 16], code_zero);
          negz_hi[g] = folded_zero<BITS>(zeros[base + g * 16 + 8], scales[base + g * 16 + 8], code_zero);
        } else if constexpr (FOLD_CENTRE) {
          negz_lo[g] = __hmul2(negative_zero, scale_lo[g]);
          negz_hi[g] = __hmul2(negative_zero, scale_hi[g]);
        }
      }
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L88-L108` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    for (int j = 0; j < 4; ++j) {
      auto w = convert<Conv_t, BITS, Group_t, Group_t, !FOLD_CENTRE>(
          j, v0_lo, v0_hi, v1, v2, v3_lo, v3_hi, v4_lo, v4_hi, sixteen, zero);
      if constexpr (HAS_ZERO && GROUP_SIZE == -1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          w[i] = __hfma2(w[i], i % 2 == 0 ? row_scale_lo : row_scale_hi, i % 2 == 0 ? row_negz_lo : row_negz_hi);
        }
      } else if constexpr (GROUP_SIZE != -1) {
        constexpr int DIVISOR = GROUP_SIZE == 32 ? 2 : 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const auto s = i % 2 == 0 ? scale_lo[j / DIVISOR] : scale_hi[j / DIVISOR];
          if constexpr (FOLD_CENTRE) {
            const auto z = i % 2 == 0 ? negz_lo[j / DIVISOR] : negz_hi[j / DIVISOR];
            w[i] = __hfma2(w[i], s, z);
          } else {
            w[i] = __hmul2(w[i], s);
          }
        }
      }
```

**Comparison**

**Same real arithmetic, different rounding from dense decoding.** Explicit zeros always use the folded term. With zeros absent, $z=128$ is implicit. At group size 128 the direct path folds through 4 bits, the staged path only through 4 bits with tile size at most 16. Otherwise the converter subtracts the center before the scale multiply. With whole-row scales and no zeros the scale instead enters the epilogue.

**Binary16 arithmetic check.** At $r=4,q=128,z=127,s=\operatorname{round}_{16}(0.001)$, a unit input selecting this coefficient gives $\operatorname{round}_{16}(8.5s)=0.00850677490234375$ by dense decoding. The folded path predicts $16\operatorname{round}_{16}(8s+\operatorname{round}_{16}(-119.5s/16))=0.00848388671875$. This example uses scalar binary16 rounding. GPU execution remains unverified.

<a id="step-41"></a>

## 41 · Multiply 16 weight rows by eight token columns

**Main body**

§4, first component (lines 621–638), computes the transposed product internally so that weights fill the 16-row operand and activations the eight-column operand. The accumulation dtype is FP32.

**Code**

Each warp performs $16\times8\times16$ multiply-accumulate operations. The fragment passed first contains the decoded weights, the second contains activations. The four FP32 accumulator registers per lane also supply the next instruction’s input accumulators.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L302-L324` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <u32 OUT_K = 4> using FragC = Vec<float, OUT_K>;

__device__ inline void mma(const Float16Weight::FragA &a_frag, const Float16Weight::FragB &b_frag, FragC<> &frag_c) {
  const uint32_t *a = reinterpret_cast<const uint32_t *>(&a_frag);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(&b_frag);
  float *c = reinterpret_cast<float *>(&frag_c);

  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ inline void mma(const Bfloat16Weight::FragA &a_frag, const Bfloat16Weight::FragB &b_frag, FragC<> &frag_c) {
  const uint32_t *a = reinterpret_cast<const uint32_t *>(&a_frag);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(&b_frag);
  float *c = reinterpret_cast<float *>(&frag_c);

  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
```

**Comparison**

**Same tensor orientation and accumulation.** In row-major activation notation the internal product is $D_r(Q)A_{:,P}^{\top}$, up to the temporary $1/u$ factor. The store addresses transpose it back to token-major order.

<a id="step-42"></a>

## 42 · Stream direct activations and reduce small batches

**Main body**

§4, third component (lines 673–675), describes direct weight streaming and cached activations without staging or synchronization.

**Code**

Initialize the accumulators to zero. Each warp visits tiles with indices `warp + n_steps * WARPS_K`. For each tile, perform four 16-column products in order. Inactive token lanes read the last real row. Write valid FP32 partials to padded shared memory, synchronize, then use a halving shuffle tree to reduce each output across the $K$ splits. Split 0 restores $u$ and rounds to the output dtype.

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L41-L45` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  const u32 lane = threadIdx.x % 32;
  const u32 warp = threadIdx.x / 32;
  const u32 row_tile = blockIdx.x;
  const auto sixteen = fp16_to_fp162(fp32_to_fp16<Scalar_t>(16.0f));
  const auto zero = fp16_to_fp162(fp32_to_fp16<Scalar_t>(code_zero));
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L55-L59` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  FragC<> mma_acc{};

  for (u32 tile = warp; tile < n / 64; tile += WARPS_K) {
    const u32 index = row_tile * (n / 2) + tile * 32 + lane;
    const u32 v0_lo = weights.v0_lower[index], v0_hi = weights.v0_higher[index];
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L88-L90` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
    for (int j = 0; j < 4; ++j) {
      auto w = convert<Conv_t, BITS, Group_t, Group_t, !FOLD_CENTRE>(
          j, v0_lo, v0_hi, v1, v2, v3_lo, v3_hi, v4_lo, v4_hi, sixteen, zero);
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L112-L119` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
      const u32 batch = min(lane / 4, static_cast<u32>(BATCH - 1));
      const auto *x = input + batch * (n / 2) + tile * 32 + j * 8 + lane % 4;
      typename Weight_t::FragB activation;
      activation[0] = __ldg(x);
      activation[1] = __ldg(x + 4);
      mma(w, activation, mma_acc);
    }
  }
```

`inference_lib/matgptq_cuda/csrc/include/direct.cuh:L123-L146` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  __shared__ float partial[BATCH][16][WARPS_K + 1];
  const u32 col = 2 * (lane % 4);
  if (col < BATCH) {
    partial[col][lane / 4][warp] = mma_acc[0];
    partial[col][lane / 4 + 8][warp] = mma_acc[2];
  }
  if (col + 1 < BATCH) {
    partial[col + 1][lane / 4][warp] = mma_acc[1];
    partial[col + 1][lane / 4 + 8][warp] = mma_acc[3];
  }
  __syncthreads();
  const u32 split = threadIdx.x % WARPS_K;
  for (u32 index = threadIdx.x / WARPS_K; index < BATCH * 16; index += 32) {
    const u32 b = index / 16, row = index % 16;
    float sum = partial[b][row][split];
#pragma unroll
    for (int offset = WARPS_K / 2; offset > 0; offset /= 2)
      sum += __shfl_down_sync(FULL_MASK, sum, offset, WARPS_K);
    if (split == 0) {
      float scale = slice_unit<BITS>();
      if constexpr (GROUP_SIZE == -1 && !HAS_ZERO) scale *= fp16_to_float(scales[row_tile * 16 + row]);
      output[b * m + row_tile * 16 + row] = fp32_to_fp16<Scalar_t>(sum * scale);
    }
  }
```

**Comparison**

**Same direct inner loop, qualified synchronization claim.** Shared staging and barriers are absent in the streaming loop. The final reduction explicitly uses shared memory and a block barrier. Only valid rows are stored.

<a id="step-43"></a>

## 43 · Stage activation tiles and reuse weights for larger batches

**Main body**

§4, third component (lines 675–678), specifies double-buffered asynchronous activation copies and reuse across $T$ tokens.

**Code**

Map warps to output and reduction indices. Zero the FP32 accumulators. Each stage spans $64K$ input columns, using 16-byte copies of eight adjacent activations. Clamp out-of-range token rows to the last real row. Load the packed words for the output tile and reduction warp. Prefetch into the alternating buffer, wait for the current stage and synchronize. For each of four fragments, the weight conversion in steps 39–40 feeds $T/8$ separate MMA operations, with activation fragments loaded from shared memory.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L364-L391` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  static constexpr u32 WARP_SIZE = 32;
  static constexpr u32 CTA_THREADS = WARPS_M * WARPS_K * WARP_SIZE;
  static constexpr u32 OUTPUT_ROWS = 16;
  static constexpr u32 MMA_K = 16;
  static constexpr u32 MMA_N = 8;
  static constexpr u32 REDUCTION_TILE = 64; // k covered by one packed-weight load
  static constexpr u32 BATCH_TILES = BATCH_TILE / MMA_N;
  static constexpr u32 STAGE_K = REDUCTION_TILE * WARPS_K;
  static constexpr u32 B_PER_K_TILE = BATCH_TILE * MMA_K;
  static constexpr u32 STAGE_HALVES = STAGE_K * BATCH_TILE;
  static constexpr u32 CHUNKS_PER_BATCH = STAGE_K / 8;
  static constexpr u32 COPIES_PER_STAGE = BATCH_TILE * CHUNKS_PER_BATCH;
  static constexpr u32 COPIES_PER_THREAD = updiv(COPIES_PER_STAGE, CTA_THREADS);
  // A wide row block can have more threads than 16-byte chunks to stage.
  static constexpr bool COPIES_COVER_CTA = COPIES_PER_STAGE % CTA_THREADS == 0;
  // The cross-warp reduction only runs after the last stage, so it reuses s_b.
  static constexpr u32 REDUCE_HALVES = 2 * (WARPS_K - 1) * WARPS_M * WARP_SIZE * BATCH_TILES * 4;
  static constexpr u32 SMEM_HALVES = (2 * STAGE_HALVES > REDUCE_HALVES) ? 2 * STAGE_HALVES : REDUCE_HALVES;
  // Groups a single reduction tile spans; the coarser group sizes stay at one.
  static constexpr u32 GROUPS_PER_TILE = [] {
    if constexpr (GROUP_SIZE == -1) {
      return 1u;
    } else {
      return REDUCTION_TILE < static_cast<u32>(GROUP_SIZE)
                 ? 1u
                 : REDUCTION_TILE / static_cast<u32>(GROUP_SIZE);
    }
  }();
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L397-L420` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  const u32 thread_id = threadIdx.x;
  const u32 warp_id = thread_id / WARP_SIZE;
  const u32 lane_id = thread_id % WARP_SIZE;
  const u32 warp_m = warp_id % WARPS_M;
  const u32 warp_k = warp_id / WARPS_M;

  const u32 row_tile_count = m / OUTPUT_ROWS;
  const u32 block_row_tile = blockIdx.x * WARPS_M + warp_m;
  const bool active_row_tile = block_row_tile < row_tile_count;
  const u32 row_tile16 = min(block_row_tile, row_tile_count - 1);
  const u32 output_row_lower = row_tile16 * OUTPUT_ROWS + lane_id / 4;
  const u32 output_row_higher = output_row_lower + 8;
  const u32 batch_base = blockIdx.y * BATCH_TILE;
  const u32 active_batch = min(static_cast<u32>(BATCH_TILE), batch_size - batch_base);
  const u32 last_batch_row = batch_size - 1;

  FragC<> frag_c[BATCH_TILES];
#pragma unroll
  for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
      frag_c[batch_tile][i] = 0.0f;
    }
  }
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L36-L39` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
DEVICE_INLINE void cp_async128(Load_t *__restrict__ dst, const Load_t *__restrict__ src) {
  u32 s_dst = u32(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(s_dst), "l"(src));
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L441-L459` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  auto stage_copy = [&](u32 k_base, u32 buffer) {
#pragma unroll
    for (u32 c = 0; c < COPIES_PER_THREAD; c++) {
      const u32 copy = thread_id + c * CTA_THREADS;
      if constexpr (!COPIES_COVER_CTA) {
        if (copy >= COPIES_PER_STAGE) {
          break;
        }
      }
      const u32 batch = copy / CHUNKS_PER_BATCH;
      const u32 reduction = (copy % CHUNKS_PER_BATCH) * 8;
      const u32 dst = buffer * STAGE_HALVES + (reduction / MMA_K) * B_PER_K_TILE +
                      (batch / MMA_N) * 128 + ((reduction % MMA_K) / 8) * 64 + (batch % MMA_N) * 8;
      const u32 src_row = min(batch_base + batch, last_batch_row);
      cp_async128(reinterpret_cast<Load_t *>(s_b + dst),
                  reinterpret_cast<const Load_t *>(input + static_cast<size_t>(src_row) * n + k_base + reduction));
    }
    __pipeline_commit();
  };
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L487-L505` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  auto load_reduction_tile = [&](u32 reduction_tile) {
    ReductionTile tile{};
    const u32 weights_index = row_tile16 * (n / 2) + reduction_tile * WARP_SIZE + lane_id;
    tile.v0_lower = v0_lower_ptr[weights_index];
    tile.v0_higher = v0_higher_ptr[weights_index];
    if constexpr (BITS >= 3) {
      tile.v1 = v1_ptr[weights_index];
    }
    if constexpr (BITS >= 4) {
      tile.v2 = v2_ptr[weights_index];
    }
    if constexpr (BITS >= 6) {
      tile.v3_lower = v3_lower_ptr[weights_index];
      tile.v3_higher = v3_higher_ptr[weights_index];
    }
    if constexpr (BITS >= 8) {
      tile.v4_lower = v4_lower_ptr[weights_index];
      tile.v4_higher = v4_higher_ptr[weights_index];
    }
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L528-L546` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  const u32 stages = n / STAGE_K;
  const u32 reduction_tiles = n / REDUCTION_TILE;
  stage_copy(0, 0);
  auto tile = load_reduction_tile(min(warp_k, reduction_tiles - 1));

  for (u32 stage = 0; stage < stages; stage++) {
    const u32 buffer = stage & 1u;
    if (stage + 1 < stages) {
      stage_copy((stage + 1) * STAGE_K, buffer ^ 1u);
    }
    // Issued before this stage's MMAs so the ~500-cycle global latency is paid
    // under tensor-core work rather than in front of the first convert.
    const auto next = load_reduction_tile(min((stage + 1) * WARPS_K + warp_k, reduction_tiles - 1));
    if (stage + 1 < stages) {
      cp_async_wait<1>(); // this stage's copies landed; the next one is still in flight
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L326-L330` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <class T> __device__ inline void __ldsm2(T &frag_b, const void *smem_ptr) {
  uint32_t *b = reinterpret_cast<uint32_t *>(&frag_b);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b[0]), "=r"(b[1]) : "r"(smem));
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L335-L342` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
template <class T> __device__ inline void __ldsm4(T &frag_b_lower, T &frag_b_higher, const void *smem_ptr) {
  uint32_t *lower = reinterpret_cast<uint32_t *>(&frag_b_lower);
  uint32_t *higher = reinterpret_cast<uint32_t *>(&frag_b_higher);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(lower[0]), "=r"(lower[1]), "=r"(higher[0]), "=r"(higher[1])
               : "r"(smem));
}
```

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L576-L594` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
      const auto *b_base = s_b + buffer * STAGE_HALVES + (warp_k * 4 + mma_tile) * B_PER_K_TILE + lane_id * 8;
      typename Weight_t::FragB frag_b[BATCH_TILES];
      if constexpr (BATCH_TILES == 1) {
        __ldsm2(frag_b[0], b_base);
      } else {
#pragma unroll
        for (u32 batch_pair = 0; batch_pair < BATCH_TILES / 2; batch_pair++) {
          __ldsm4(frag_b[2 * batch_pair], frag_b[2 * batch_pair + 1], b_base + batch_pair * 256);
        }
      }
#pragma unroll
      for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
        mma(frag_a, frag_b[batch_tile], frag_c[batch_tile]);
      }
    }

    __syncthreads(); // the buffer is refilled two stages from now
    tile = next;
  }
```

**Comparison**

**Same staged reuse.** Warp $k_w$ processes reduction tile $\mathrm{stage}\cdot K+k_w$. The initial load, next-tile prefetch and last-stage wait leave the arithmetic order within a warp unchanged. Clamped rows supply unused lanes, which the next step excludes from the output.

<a id="step-44"></a>

## 44 · Sum staged partials and return token-major output

**Main body**

§4 (lines 621–638, 673–678) describes an FP32-accumulating split product. The main body does not fix the addition order or the placement of the final rescaling.

**Code**

Nonzero reduction warps place their partials in reused shared memory. After synchronization they return. Warp 0 adds sources $1,\ldots,K-1$ in ascending order, restores the unit factor, and casts only valid output rows and token columns. At group size 128 all per-group scaling already happened inside the loop.

`inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu:L596-L648` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```cuda
  if constexpr (WARPS_K > 1) {
    auto *s_reduce = reinterpret_cast<float *>(s_b);
    const u32 slot = (warp_m * WARP_SIZE + lane_id) * BATCH_TILES * 4;
    if (warp_k != 0) {
#pragma unroll
      for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
          s_reduce[(warp_k - 1) * WARPS_M * WARP_SIZE * BATCH_TILES * 4 + slot + batch_tile * 4 + i] =
              frag_c[batch_tile][i];
        }
      }
    }
    __syncthreads();
    if (warp_k != 0) {
      return;
    }
#pragma unroll
    for (u32 source = 1; source < WARPS_K; source++) {
#pragma unroll
      for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
          frag_c[batch_tile][i] +=
              s_reduce[(source - 1) * WARPS_M * WARP_SIZE * BATCH_TILES * 4 + slot + batch_tile * 4 + i];
        }
      }
    }
  }

  static constexpr float OUTPUT_SCALE = slice_unit<BITS>();
  float scale_lower = OUTPUT_SCALE, scale_higher = OUTPUT_SCALE;
  if constexpr (GROUP_SIZE == -1 && !HAS_ZERO) {  // with zeros the row scale was applied per weight
    scale_lower *= fp16_to_float(tensor_scale_lower);
    scale_higher *= fp16_to_float(tensor_scale_higher);
  }

#pragma unroll
  for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
    const u32 output_column = batch_tile * MMA_N + 2 * (lane_id % 4);
    if (active_row_tile && output_column < active_batch) {
      output[(batch_base + output_column) * m + output_row_lower] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][0] * scale_lower);
      output[(batch_base + output_column) * m + output_row_higher] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][2] * scale_higher);
    }
    if (active_row_tile && output_column + 1 < active_batch) {
      output[(batch_base + output_column + 1) * m + output_row_lower] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][1] * scale_lower);
      output[(batch_base + output_column + 1) * m + output_row_higher] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][3] * scale_higher);
    }
  }
```

**Comparison**

**Same matrix product.** Staged serial addition and the direct shuffle tree can round differently. The packed operator returns $[b,M]$ in the selected input format. The calling wrapper handles any outer reshape and bias, as shown in steps 24, 27 and 28.

<a id="step-45"></a>

## 45 · Advance the Transformers demo’s token cache

**Main body**

§4 (lines 621–638, 663–678) covers prefill and decoding. §5.4 (lines 1231–1235) describes compiled execution. The main body gives no token selection or cache indices.

**Code**

The fixed-slice demo uses the slow-tokenizer request and evaluation mode, tokenizes a single prompt, allocates a static cache and writes prefill positions $0,\ldots,L-1$. It stores the greedy next token at output index $L$. With compilation enabled, it compiles the single-token function in full-graph, dynamic, reduced-overhead mode. The first call feeding that new token uses cache position $L+1$, then increments after each step. The separate wrapper with all planes resident starts the corresponding cache call at $L$. That wrapper first attempts full-graph compilation of both prefill and decode and allows graph breaks on failure.

`inference_lib/inference_demo_transformers.py:L73-L83` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def decode_one_tokens(model, cur_token, input_pos, cache_position, past_key_values):
    logits = model(
        cur_token,
        position_ids=input_pos,
        cache_position=cache_position,
        past_key_values=past_key_values,
        return_dict=False,
        use_cache=True,
    )[0]
    new_token = torch.argmax(logits[:, -1], dim=-1)[:, None]
    return new_token
```

`inference_lib/inference_demo_transformers.py:L137-L142` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_path, use_fast=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        print(f"Model loaded on {self.device} | dtype={self.dtype} | compiled={self.compile_forward}")
```

`inference_lib/inference_demo_transformers.py:L146-L189` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def generate(self, input_str, max_new_tokens) -> Tuple:
        inputs = self.tokenizer(input_str, return_tensors="pt").to(device=self.device)
        input_ids = inputs.input_ids
        seq_len = input_ids.shape[1]

        cache_position = torch.arange(seq_len, dtype=torch.int64, device=self.device)
        generated_ids = torch.zeros(1, seq_len + max_new_tokens, dtype=torch.int, device=self.device)
        generated_ids[:, cache_position] = input_ids.to(self.device).to(torch.int)

        past_key_values = StaticCache(
            max_batch_size=1,
            config=self.model.config,
            max_cache_len=seq_len + max_new_tokens,
            device=self.device,
            dtype=self.dtype,
        )

        logits = self.model(
            input_ids,
            cache_position=cache_position,
            past_key_values=past_key_values,
            return_dict=False,
            use_cache=True,
        )[0]
        next_token = torch.argmax(logits[:, [-1]], dim=-1).to(torch.int)
        generated_ids[:, [seq_len]] = next_token

        torch._dynamo.config.capture_scalar_outputs = True

        if self.compile_forward:
            decode_fn = torch.compile(decode_one_tokens, fullgraph=True, dynamic=True, mode="reduce-overhead")
        else:
            decode_fn = decode_one_tokens

        with torch.inference_mode():
            cache_position = torch.tensor([seq_len + 1], device=self.device)
            for _ in range(1, max_new_tokens):
                next_token = decode_fn(
                    self.model, next_token.clone(), None, cache_position, past_key_values
                )
                generated_ids[:, cache_position] = next_token.int()
                cache_position += 1

        return self.tokenizer.decode(generated_ids[0])
```

`inference_lib/inference_demo_transformers.py:L201-L202` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--no_compile", action="store_true", help="Disable torch.compile on model.forward.")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Maximum number of new tokens to generate")
```

`inference_lib/inference_demo_transformers.py:L214-L225` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    with torch.inference_mode():
        demo = InferenceDemo(
            args.pretrained_model_path,
            mode,
            device="cuda",
            compile_forward=not args.no_compile,
            quant_weights_path=args.quant_weights_path,
            quantized_config_path=args.quant_non_uniform_config_path,
            quant_master_level=args.quant_master_level,
            quant_uniform_bitwidth=args.quant_uniform_bitwidth,
            group_size=args.group_size,
        )
```

`inference_lib/bench_e2e_transformers.py:L111-L114` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
def forward(model, ids, cache_position, cache):
    out = model(input_ids=ids, past_key_values=cache, cache_position=cache_position, use_cache=True,
                return_dict=True)
    return out.logits[:, -1:].argmax(-1)
```

`inference_lib/bench_e2e_transformers.py:L145-L148` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    def compile_both(fullgraph):
        torch._dynamo.reset()  # a new bitwidth or backend: start from fresh guards
        return (torch.compile(prefill_step, fullgraph=fullgraph, dynamic=True),
                torch.compile(decode_step, fullgraph=fullgraph, dynamic=False, mode="reduce-overhead"))
```

`inference_lib/bench_e2e_transformers.py:L155-L162` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        token.copy_(prefill(model, input_ids, prefill_pos, cache))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        pos.fill_(seq_len)
        for _ in range(decode_tokens):
            mark()
            token.copy_(decode(model, token, pos, cache))
            pos.add_(1)
```

`inference_lib/bench_e2e_transformers.py:L166-L174` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    compile_mode = "fullgraph"
    prefill, decode = compile_both(True)
    try:
        request(prefill, decode)
    except Exception as exc:  # noqa: BLE001
        print(f"    fullgraph failed ({type(exc).__name__}); allowing graph breaks", flush=True)
        compile_mode = "graph-breaks"
        prefill, decode = compile_both(False)
        request(prefill, decode)
```

**Comparison**

**Release-specific difference between callers.** The demo’s post-prefill cache index skips $L$ even though the output array contains a token there. It runs a fixed count without an EOS break and decodes the entire buffer. The effect of that index on positions and attention depends on the underlying Transformers model. The two callers cannot be assumed to have identical token histories.

<a id="step-46"></a>

## 46 · Advance the vLLM chat demo and distinguish the separate launcher

**Main body**

§§5.1 and 5.4 (lines 703–706, 1231–1235) establish vLLM integration. The main body specifies neither a chat sampler nor command-line parsing.

**Code**

The chat script sets a 4-bit slice and supplies temperature, nucleus threshold and a new-token limit. The demo uses its accumulated message history and the model’s chat template, with thinking disabled by default, then appends the first reply. A separate shell entry point builds a multiline argument and expands it unquoted into a parser expecting a single string.

`inference_lib/scripts/run_inference_vllm.sh:L5-L13` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
MODEL_ID="ISTA-DASLab/Llama-3.1-8B-Instruct-MatGPTQ"
SLICE=4

python inference_demo_vllm.py \
    --model $MODEL_ID \
    --slice $SLICE \
    --temperature 0.7 \
    --top-p 0.95 \
    --max-tokens 512
```

`inference_lib/inference_demo_vllm.py:L6` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # flashinfer's sampler compiles at first use: needs nvcc
```

`inference_lib/inference_demo_vllm.py:L18-L22` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--system", default=None, help="optional system prompt")
    parser.add_argument("--think", action="store_true", help="leave Qwen3 thinking mode on (off by default)")
```

`inference_lib/inference_demo_vllm.py:L32-L37` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_util)
    sampling = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)

    system = [{"role": "system", "content": args.system}] if args.system else []
    history = list(system)
```

`inference_lib/inference_demo_vllm.py:L47-L56` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
        if user == "/reset":
            history = list(system)
            print("(history cleared)")
            continue
        if not user:
            continue
        history.append({"role": "user", "content": user})
        out = llm.chat(history, sampling, use_tqdm=False, chat_template_kwargs={"enable_thinking": args.think})
        reply = out[0].outputs[0].text.strip()
        history.append({"role": "assistant", "content": reply})
```

`scripts/run_lmeval_vllm.sh:L9-L10` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
MODEL_ARGS="pretrained=
$MODEL_PATH,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.85,attention_backend=FLASH_ATTN"
```

`scripts/run_lmeval_vllm.sh:L14-L15` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=0
```

`scripts/run_lmeval_vllm.sh:L18-L20` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
SLICE_LEVEL=$SLICE_LEVEL python lmeval_vllm.py \
    --model vllm \
    --model_args $MODEL_ARGS \
```

`scripts/run_lmeval_vllm.sh:L28-L30` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```bash
SLICE_LEVEL=$SLICE_LEVEL python lmeval_vllm.py \
    --model vllm \
    --model_args $MODEL_ARGS \
```

`lmeval_vllm.py:L15-L21` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
# the plugin registers "matgptq_quant" in this process only, so vLLM's engine has to stay in it
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # flashinfer's sampler compiles at first use: needs nvcc
# vLLM's compile-cache key ignores the quant method's code, so a graph cached by the old dequant plugin would be reused
os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference_lib"))
import vllm_matgptq  # noqa: E402,F401  registers "matgptq_quant"
```

`lmeval_vllm.py:L48` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    parser.add_argument("--model_args", "-a", default="", help="Comma separated string arguments for model, e.g. `pretrained=EleutherAI/pythia-160m,dtype=float32`")
```

`lmeval_vllm.py:L69` · `68ac12be3c8740bca97a3af08fc38160e56d5fc8`

```python
    return parser.parse_args()
```

**Comparison**

**Separate paths with a launch gap.** The chat demo uses sampling, while the Transformers demo uses argmax. In `scripts/run_lmeval_vllm.sh`, ordinary Bash word splitting separates `pretrained=` from the model ID. The extra argument can stop parsing before model loading. The separate chat demo imports the plugin without the evaluation driver’s in-process engine setting. Worker registration in that environment is unverified. The quoted source establishes the intended settings but does not establish successful execution of that command.

## Verification and remaining gaps

- **Source coverage.** The local manuscript and all release files quoted above were readable. The comparison follows `scripts/run_matgptq.sh` and the named reload callers at the pinned commit. The numerical grid schedule, exact calibration draw and replay order come from those sources. The main body does not establish which command or external snapshot produced any published checkpoint.
- **CPU checks.** Isolated execution of the pinned Python code with PyTorch 2.8.0+cpu checked every parent byte at all five kernel widths, the tie and signed-error examples, a two-group linear with both zero-column masks, the saved schema and dense inverse permutation. A mock dataset and tokenizer checked chunk boundaries and token-budget truncation. An independent 96-candidate grid calculation checked constant, one-sided and varying rows, including an all-zero search diagonal. A synthetic two-block model with two projections per block and two unequal sequence lengths exercised capture, replacement, master-width replay and cache restoration. The test supplied a stand-in for the Transformers type import and intercepted file operations in memory. The release pins PyTorch 2.7.1.
- **Unverified execution.** The installed PyTorch build was CPU-only. Transformers, Datasets and W&B were unavailable. No full-model calibration, real checkpoint reload, compiled kernel, vLLM engine or generation run was performed. The packed arithmetic example is a scalar prediction. Shape handling, cache positions, launcher argument splitting and fused-layer loading are described at the source level. No bitwise parity across backends is assumed.

## Source notices

Code excerpts retain their original licenses. The repository-level MIT notice is reproduced below. The CUDA and C++ sources and `setup.py` carry individual Apache 2.0 headers. The excerpts preserve the quoted lines without modification.

<details>
<summary>MIT license · repository LICENSE</summary>

<pre>MIT License

Copyright (c) 2026 IST Austria Distributed Algorithms and Systems Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the &quot;Software&quot;), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED &quot;AS IS&quot;, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.</pre>

</details>

<details>
<summary>File-level notices · build and kernel sources</summary>

<pre>setup.py
#
# Copyright (C) 2026 Max Kleinegger (mkleinegger@gmail.com). All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the &quot;License&quot;);
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an &quot;AS IS&quot; BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

inference_lib/matgptq_cuda/csrc/bindings.cpp
/*
 * Copyright (C) 2026 Max Kleinegger (mkleinegger@gmail.com). All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the &quot;License&quot;);
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an &quot;AS IS&quot; BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

inference_lib/matgptq_cuda/csrc/include/direct.cuh
/*
 * Copyright (C) 2026 Max Kleinegger (mkleinegger@gmail.com). All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the &quot;License&quot;);
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an &quot;AS IS&quot; BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

inference_lib/matgptq_cuda/csrc/utils.cpp
/*
 * Copyright (C) 2026 Elvir Crncevic (elvircrn@gmail.com). All Rights Reserved.
 * Modified by Max Kleinegger (mkleinegger@gmail.com).
 *
 * Licensed under the Apache License, Version 2.0 (the &quot;License&quot;);
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an &quot;AS IS&quot; BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

inference_lib/matgptq_cuda/csrc/include/common.cuh
/*
 * Copyright (C) 2026 Elvir Crncevic (elvircrn@gmail.com). All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the &quot;License&quot;);
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an &quot;AS IS&quot; BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

inference_lib/matgptq_cuda/csrc/matgptq_gemm.cu
/*
 * Copyright (C) 2026 Elvir Crncevic (elvircrn@gmail.com). All Rights Reserved.
 * Heavily adapted by Max Kleinegger (mkleinegger@gmail.com).
 *
 * Licensed under the Apache License, Version 2.0 (the &quot;License&quot;);
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an &quot;AS IS&quot; BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */</pre>

</details>

<details>
<summary>Apache License 2.0 · standard license text</summary>

<pre>
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      &quot;License&quot; shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      &quot;Licensor&quot; shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      &quot;Legal Entity&quot; shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      &quot;control&quot; means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      &quot;You&quot; (or &quot;Your&quot;) shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      &quot;Source&quot; form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      &quot;Object&quot; form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      &quot;Work&quot; shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      &quot;Derivative Works&quot; shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      &quot;Contribution&quot; shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, &quot;submitted&quot;
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as &quot;Not a Contribution.&quot;

      &quot;Contributor&quot; shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a &quot;NOTICE&quot; text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an &quot;AS IS&quot; BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets &quot;[]&quot;
      replaced with your own identifying information. (Don&#x27;t include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same &quot;printed page&quot; as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the &quot;License&quot;);
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an &quot;AS IS&quot; BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
</pre>

</details>
