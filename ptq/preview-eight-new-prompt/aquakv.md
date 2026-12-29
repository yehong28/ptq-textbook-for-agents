# AQUA-KV · Predict a token’s cache across layers and quantize the residuals

Alina Shutova et al., *Cache Me If You Must: Adaptive Key-Value Quantization for Large Language Models*, ICML 2025, Q136. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf) · [goodevening13/aquakv](https://github.com/goodevening13/aquakv/tree/e744183f2f3a4a90381f20a6975456871fd1ae29) · [Source license](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LICENSE)

**Objective.** Given a pretrained causal transformer, calibration token sequences and a quantizer, fit two predictors per layer after the first. For each token, predict the key from the preceding layer’s reconstructed key. Reconstruct this key before predicting the value. Store codes for the two prediction errors so that a reader can recover the pair by replaying the predictors. The released evaluation scripts perform this replay once when a chunk closes, then retain dense tensors.

**Reading order.** [Inputs](#inputs) → [shared HIGGS codec](#codec) → [calibration](#calibration) → [inference drivers](#drivers) → [cache update and replay](#cache) → [scope and gaps](#gaps). The [two embedded codebooks](#grids) supply the exact constants of the example. The executable path is the three commands in the repository README at local HEAD `e744183f2f3a4a90381f20a6975456871fd1ae29`. File paths in source labels are relative to that checkout. Ranges are one-based and inclusive.

**Notation.** The paper numbers its first block 1. Code layer $\ell=0$ denotes that block. Let $B$ be batch size, $T$ token count, $h$ the number of KV heads, $a$ head width, and $C=ha$. A predictor row contains the $C$ features of **one token** before rotating the key. Hats denote reconstructed features. $Q$ produces a code, $D=Q^{-1}$ denotes the paper’s lossy dequantization operator, and $R=D\circ Q$. The paper’s $X$ is the transformer hidden state. The fitter reuses the name `X` for its own feature matrix.

**Paper boundary.** [§3.2, Algorithm 1, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=5) is the numbered main-body algorithm. [§3.3, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shutova25a/shutova25a.pdf#page=6) describes inference in prose and points to Algorithm 4. Algorithms 2–4 are outside the main body. References to Algorithm 1 during inference identify the calibration counterpart only. Unnumbered prose is identified by section and page. All comparisons below concern computations, including choices left open by the main body.

<a id="inputs"></a>

## Inputs and release configuration

### 1. Resolve the three commands

**Main body.** §3.2, Algorithm 1, Require and lines 1–4 (p. 5) take a model, data and $Q$. §4 (pp. 6–7) assigns 256 RedPajama sequences of 8,192 tokens, including 32 held out. §§3.3 and 4.1 (pp. 6–7) specify four sink tokens, a recent buffer of 128 and HIGGS group size 1,024.

**Code**

[`README.md:L24-L43` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/README.md#L24-L43)

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=16

# higgs and buffering
EDENN_D=2
EDENN_N=16
HADAMARD_GROUPSIZE=1024
RECENT_BUFFER_SIZE=128
PREFIX_SIZE=4

# model
MODEL_PATH=unsloth/Llama-3.2-3B
MODEL_SEQLEN=8192


# calibration
CALIBRATION_DATASET=pajama
TOTAL_NSAMPLES=256
VALIDATION_NSAMPLES=32
PREDICTORS_SAVE_PATH=./my_little_predictor.pt
```

[`README.md:L45-L48` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/README.md#L45-L48)

```bash
# LongBench
LONGBENCH_MODEL_NAME=llama-3.2-3B
LONGBENCH_OUT_PATH=./test_predictions
LONGBENCH_DATASETS=samsum,2wikimqa,trec,hotpotqa,multi_news,triviaqa,qmsum,passage_count,multifieldqa_en,musique,qasper,passage_retrieval_en,narrativeqa,gov_report
```

[`README.md:L51-L63` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/README.md#L51-L63)

```bash
python train_predictors.py --model_name $MODEL_PATH --model_seqlen $MODEL_SEQLEN --predictors_output_path $PREDICTORS_SAVE_PATH \
  --dataset $CALIBRATION_DATASET --total_nsamples $TOTAL_NSAMPLES --valid_nsamples $VALIDATION_NSAMPLES \
  --edenn_d $EDENN_D --edenn_n $EDENN_N --hadamard_groupsize $HADAMARD_GROUPSIZE --offload_activations
# ^-- note: train_predictors currently ignores $PREFIX_SIZE (attention sinks) and RECENT_BUFFER_SIZE (buffering) during calibration;

python evaluate_perplexity.py --model_name $MODEL_PATH --model_seqlen $MODEL_SEQLEN --predictors_input_path $PREDICTORS_SAVE_PATH \
  --edenn_d $EDENN_D --edenn_n $EDENN_N --hadamard_groupsize $HADAMARD_GROUPSIZE \
  --prefix_size $PREFIX_SIZE --recent_buffer_size $RECENT_BUFFER_SIZE
 
python evaluate_longbench.py --model $LONGBENCH_MODEL_NAME --predictors_input_path=$PREDICTORS_SAVE_PATH \
 --edenn_d $EDENN_D --edenn_n $EDENN_N --hadamard_groupsize $HADAMARD_GROUPSIZE \
 --prefix_size $PREFIX_SIZE --recent_buffer_size $RECENT_BUFFER_SIZE \
 --datasets=$LONGBENCH_DATASETS --out_path=$LONGBENCH_OUT_PATH --quantize
```

**Comparison.** The sizes agree. This recipe fits on the base Llama checkpoint, offloads activations and passes the same predictor file and grid arguments to both consumers. `--quantize` enables the LongBench branch. The other evaluator quantizes unless disabled. The 128-token threshold and four-token prefix apply only at inference. The LongBench model alias is resolved separately below.

### 2. Load the calibration model and set the numeric defaults

**Main body.** §3.2, Algorithm 1, lines 1–7 uses the original model to generate targets. §3.3, “Relation between AQUA-KV and Attention Sinks” (p. 6) explicitly excludes cache quantization error from this forward computation. The main body gives no loader flags, device selection or seed.

**Code**

[`train_predictors.py:L124-L141` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L124-L141)

```python
    parser.add_argument(
        "--not_quantize_first_layer",
        action="store_true",
        help="If this flag is set, the first layer will not be quantized.",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "float32", "bfloat16"],
        help="dtype to load the model in",
    )
    parser.add_argument(
        "--compute_dtype",
        type=str,
        default=None,
        help="dtype for computing activations",
    )
```

[`train_predictors.py:L154-L159` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L154-L159)

```python
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for calibration data and initialization. "
             "Note that the main training is not strictly deterministic.",
```

[`train_predictors.py:L211-L237` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L211-L237)

```python
    torch.set_num_threads(min(16, torch.get_num_threads()))

    args = parser.parse_args()
    # infer defaults
    if args.devices is None:
        if torch.cuda.is_available():
            args.devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        else:
            args.devices = [torch.device("cpu")]
    else:
        args.devices = [torch.device(device_str) for device_str in args.devices]
    assert len(args.devices) == 1, "training-time parallelism is not implemented yet"

    # load model and data
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=args.torch_dtype, low_cpu_mem_usage=True,
        use_cache=False
    )
    config = transformers.AutoConfig.from_pretrained(args.model_name)

    data = datautils.get_loaders(
        args.dataset,
        nsamples=args.total_nsamples,
        seed=args.seed,
        model_path=args.model_name,
        seqlen=args.model_seqlen,
    )
```

**Comparison.** The release disables the model cache and requires one visible training device. The example exposes GPU 0. `auto` delegates weight dtype to the checkpoint loader, and the default activation override is absent. The seed for sampling and fitting is zero. The model and dataset identifiers have no explicit revision pin.

### 3. Draw the actual calibration token windows

**Main body.** §4 (p. 6), calibration protocol, specifies random RedPajama sequences. Algorithm 1, line 1 starts with already chosen data. The main body leaves tokenization, rejection and crop endpoints open.

**Code**

[`aquakv/datautils.py:L181-L190` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/datautils.py#L181-L190)

```python
def get_loaders(
    name,
    nsamples=128,
    seed=0,
    seqlen=2048,
    eval_mode=False,
    model_path=None,
    use_fast_tokenizer=False,
    trust_remote_code=None,
):
```

[`aquakv/datautils.py:L214` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/datautils.py#L214)

```python
    set_seed(seed)
```

[`aquakv/datautils.py:L20-L23` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/datautils.py#L20-L23)

```python
def set_seed(seed: Optional[int]):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
```

[`aquakv/datautils.py:L230-L237` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/datautils.py#L230-L237)

```python
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, use_fast=use_fast_tokenizer, trust_remote_code=trust_remote_code
        )

        if name.lower() == "wikitext2":
            data = get_wikitext2(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
        elif name.lower() == "pajama":
            data = get_red_pajama(nsamples, seqlen, tokenizer, eval_mode=eval_mode)
```

[`aquakv/datautils.py:L26-L44` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/datautils.py#L26-L44)

```python
def get_red_pajama(nsamples, seqlen, tokenizer, eval_mode=False):
    print("Loading red_pajama from togethercomputer/RedPajama-Data-1T-Sample")
    assert not eval_mode, "Only train set is supported in RedPajama"
    traindata = load_dataset("togethercomputer/RedPajama-Data-1T-Sample", split="train")
    tokenizer.bos_token_id = 1
    tokenizer.eos_token_id = 2
    trainloader = []
    for _ in trange(nsamples, desc="Making red_pajama calibration set", leave=False):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        assert inp.shape[1] == seqlen
        trainloader.append(inp)
    return trainloader
```

**Comparison.** For `pajama`, request `use_fast=False`, set the tokenizer’s BOS/EOS IDs to 1 and 2, and use its normal call on each document. The assignments do not explicitly insert both tokens. Draw documents independently with replacement until token length $L>T$. Draw the start uniformly from $0,\ldots,L-T-1$ inclusive. A document of exactly $T$ tokens is rejected, and start $L-T$ is excluded. Each result is a separate $1\times T$ slice. There is no joining across documents.

### 4. Choose a codec for each layer

**Main body.** §3.2 (p. 5) allows an arbitrary $Q$. §4.1, “Alternative quantizers” and “First Layer Keys & Values” (p. 7), gives the two-dimensional HIGGS grids $n\in\{16,64,256\}$ and a default of four bits for the first Llama layer.

**Code**

[`train_predictors.py:L239-L257` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L239-L257)

```python
    common_quantizer_kwargs = dict(
        hadamard_groupsize = args.hadamard_groupsize, 
        channel_size=config.head_dim * config.num_key_value_heads
    )

    quantizer = HiggsQuantizer(
        edenn_d=args.edenn_d, 
        edenn_n=args.edenn_n, 
        **common_quantizer_kwargs
    )
    
    if args.not_quantize_first_layer:
        first_layer_quantizer = None
    else:
        first_layer_quantizer = HiggsQuantizer(
            edenn_d=2, 
            edenn_n=256,
            **common_quantizer_kwargs
    )
```

**Comparison.** The release agrees with §4.1. Both keys and values use $C=ah$, the product of `head_dim` and `num_key_value_heads`. Layer zero gets $(d,n)=(2,256)$ even when later residuals use $(2,16)$. These select $\log_2(n)/d=4$ and $2$ nominal index bits per scalar respectively. The `--not_quantize_first_layer` flag can remove the first codec. Query heads do not enter $C$.

<a id="codec"></a>

## Shared HIGGS codec

### 5. Load the ordered centroids and their squared norms

**Main body.** §2, “Vector Quantization” (p. 3), describes a Gaussian-optimized lattice. §4.1 (p. 7) gives dimensions and counts. The main body supplies neither the entries nor their ordering.

**Code**

[`aquakv/edenn.py:L15-L35` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/edenn.py#L15-L35)

```python
grids_folder = pathlib.Path(__file__).parent.resolve() / "grids"

GRIDS = {
}
# Read files in the folder and read grids in the EDEN{DIM}_{SIZE}.pt format
for file in grids_folder.iterdir():
    if file.suffix == ".pt":
        try:
            if file.name.startswith("EDEN"):
                dim, size = map(int, file.stem[4:].split('-'))
            elif file.name.startswith("QUIPSHARP"):
                dim, size = map(int, file.stem[9:].split('-'))
            else:
                raise ValueError("Could not parse grid file name")
        except ValueError:
            warnings.warn(f"failed to parse grid {file}")
            continue
        GRIDS[dim] = GRIDS.get(dim, {})
        if size in GRIDS[dim]:
            warnings.warn(f"Got multiple grids for {dim=} {size=}, overriding with {file}")
        GRIDS[dim][size] = torch.load(file, map_location='cpu')
```

[`aquakv/edenn.py:L40-L47` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/edenn.py#L40-L47)

```python
@functools.lru_cache()
def get_grid(dim: int, size: int, device: torch.device) -> torch.Tensor:
    return GRIDS[dim][size].to(device)


@functools.lru_cache()
def get_grid_norms_squared(dim: int, size: int, device: torch.device) -> torch.Tensor:
    return torch.linalg.norm(get_grid(dim, size, device), dim=1).square()
```

[`aquakv/quantizers.py:L22-L25` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L22-L25)

```python
QuantizedTensor = namedtuple("QuantizedTensor", ["idx", "scales"])

class HiggsQuantizer(QuantizerBase):
    def __init__(self, hadamard_groupsize: int, edenn_d: int, edenn_n: int, channel_size: int = 1024, chunk_size: int = 64) -> None:
```

[`aquakv/quantizers.py:L35-L41` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L35-L41)

```python
        self.hadamard_groupsize = hadamard_groupsize
        self.channel_size = channel_size
        self.grid = partial(get_grid, dim=edenn_d, size=edenn_n) # grid of shape [edenn_d, edenn_n]
        self.grid_norm = partial(get_grid_norms_squared, dim=edenn_d, size=edenn_n)
        self.edenn_d = edenn_d
        self.chunk_size = chunk_size
        self.hadamard_scale = 1 / hadamard_groupsize
```

**Comparison.** The loaders resolve each $(d,n)$ to a fixed table. The two loaded tables have shape $[n,d]$ and row stride $d$, reversing the shape in the inline comment. The lookup caches the device copy and computes each row’s norm and then its square on that device. The generator is absent from this execution path. The [embedded rows](#grids) preserve index order, including ties.

### 6. Pad, group and transform each token row

**Main body.** §2 (p. 3) describes HIGGS with a randomized Hadamard transformation. §3.3, “Per-token and per-channel compression” (p. 6), uses per-token compression, and §4.1 (p. 7) sets $H=1024$. Algorithm 1, lines 14 and 18 leave normalization inside $Q$.

**Code**

[`aquakv/quantizers.py:L5-L8` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L5-L8)

```python
import torch
from fast_hadamard_transform import hadamard_transform
from .edenn import get_grid, get_grid_norms_squared, pad_to_block, GRIDS
from optimum.quanto import MaxOptimizer, qint2, qint4, quantize_weight
```

[`aquakv/edenn.py:L56-L64` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/edenn.py#L56-L64)

```python
def pad_to_block(tensor, dims, had_block_size, value=0):
    pad_dims = [0 for _ in range(2 * len(tensor.shape))]
    for dim in dims:
        size = tensor.shape[dim]
        next_multiple_of_1024 = ((size - 1) // had_block_size + 1) * had_block_size
        delta = next_multiple_of_1024 - size
        pad_dims[-2 * dim - 1] = delta

    return F.pad(tensor, pad_dims, "constant", value)
```

[`aquakv/quantizers.py:L48-L59` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L48-L59)

```python
        batch_size = x.shape[0]
        channel_size = x.shape[1]
        assert channel_size == self.channel_size, "channel size from __init__ does not match the channel size of quantize argument. Make sure you create HiggsQuantizer with correct channel size"
        device = x.device
        x = x.to(dtype=torch.float32)
        x = pad_to_block(x, [1], self.hadamard_groupsize)
        mult = x.shape[1] // self.hadamard_groupsize
        x = x.reshape(-1, mult, self.hadamard_groupsize)
        scales = torch.linalg.norm(x, axis=-1) # [B, mult]
        x = hadamard_transform(x) / scales[:, :, None]

        x = pad_to_block(x, [2], self.edenn_d).reshape(batch_size, mult, -1, self.edenn_d)
```

**Comparison.** The grouping agrees. The visible call uses a plain transform, with no sampled signs or permutation. A reimplementation should keep that call order. For $N$ flattened token rows, cast to FP32 and right-pad $C$ to $mH$ with $m=\lceil C/H\rceil$. Save $s_{ij}=\|x_{ij}\|_2$ for each length-$H$ group. Compute the unnormalized transform and divide by that scale, then right-pad each transformed group to $d\lceil H/d\rceil$ and split adjacent coordinates. For an equivalent real-arithmetic transform, take $A_1=[1]$ and $A_{2k}=\begin{bmatrix}A_k&A_k\\A_k&-A_k\end{bmatrix}$, so $A_H^2=HI$. The external kernel’s rounding is unverified. No epsilon or zero-norm branch precedes division. An all-zero group reaches $0/0$.

### 7. Choose the nearest row and store its index

**Main body.** §2 (p. 3) and §4.1 (p. 7) specify nearest-point rounding. Algorithm 1, lines 14 and 18 use the same $Q$ for the two residual types. The main body gives no array layout, tie rule or integer container.

**Code**

[`aquakv/quantizers.py:L61-L69` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L61-L69)

```python
        result_idx = torch.empty((batch_size, mult, x.shape[2]), dtype=torch.uint8)
        for i, chunk in enumerate(torch.split(x, self.chunk_size, dim=0)):
            chunk_idx = torch.argmax(2 * chunk @ self.grid(device=device).T - self.grid_norm(device=device), dim=-1) # [B, mult, pad(pad(C)) / mult / d]
            result_idx[i * self.chunk_size: (i + 1) * self.chunk_size] = chunk_idx

        return QuantizedTensor(
            result_idx,
            scales
        )
```

**Comparison.** For finite vectors this is the same nearest-point rule. Expanding $\|u-g_j\|_2^2$ drops the common $\|u\|_2^2$ and leaves a maximization of $2u^\top g_j-\|g_j\|_2^2$. The expression doubles the input before matrix multiplication and takes the first maximum along the grid axis. Split in chunks of 64 token rows. Store indices of shape $[N,m,\lceil H/d\rceil]$ as `uint8` on the default allocation device (normally CPU), and FP32 scales of shape $[N,m]$ on the input device. The 16-point grid consumes one byte per pair. A full 1,024-feature group has 512 index bytes and a four-byte scale before object overhead. There is no nibble packing. An ID above 255 cannot survive this assignment unchanged.

### 8. Decode, undo padding and restore the calling dtype

**Main body.** §3.2, Algorithm 1, lines 14–15 and 18–19 decode a residual before adding it to the prediction. The main body does not prescribe inverse-transform scaling, truncation order or the intermediate precision.

**Code**

[`aquakv/quantizers.py:L77-L89` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L77-L89)

```python
        idx = quantized.idx
        scales = quantized.scales
        device = scales.device
        x = self.grid(device=device)[idx.int()].flatten(start_dim=2)  # [b, mult, C / mult / d, d] -> [b, mult, C / mult]

        # Cut the padded values
        x = x[..., :self.hadamard_groupsize]

        x = (x * scales.unsqueeze(dim=2)).half()  # [b, mult, C / mult] * [b, mult, 1]
        
        x = hadamard_transform(x, scale=self.hadamard_scale).flatten(start_dim=1)  # [b, mult, C / mult] => [b, C]
        
        return x[:, :self.channel_size]
```

[`aquakv/quantizers.py:L19-L20` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L19-L20)

```python
    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        return self.dequantize(self.quantize(x)).to(dtype=x.dtype, device=x.device)
```

**Comparison.** The release implements $D$ by integer lookup, joining the last two axes, trimming each group to $H$, multiplying by its stored norm, then casting to FP16 **before** the inverse transform. The transform scale is $1/H$. Flatten all groups and trim back to $C$. The calibration convenience method casts this result to the residual’s dtype and device. Cache code calls `dequantize` directly and makes its own cast. Moving the half conversion after the transform can change every later predictor input.

<a id="calibration"></a>

## Calibration in transformer order

### 9. Capture the inputs to block zero

**Main body.** §3.2, Algorithm 1, line 1 sets $X\leftarrow\mathrm{input\_embeddings}(\mathrm{data})$. The main body does not specify the extraction hook or mask.

**Code**

[`train_predictors.py:L260-L263` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L260-L263)

```python
    layers = modelutils.get_layers(model)

    inps, forward_args = modelutils.get_inps(
        model, data, args.model_seqlen, args.devices, args.offload_activations)
```

[`aquakv/modelutils.py:L16` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L16)

```python
LLAMA_LIKE = ("llama", "Yi", "mistral", "mixtral", "gemma", "cohere", "qwen2")
```

[`aquakv/modelutils.py:L202-L204` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L202-L204)

```python
def get_layers(model: transformers.PreTrainedModel) -> List[nn.Module]:
    if model.config.model_type in (*LLAMA_LIKE, "phi3"):
        return model.model.layers
```

[`aquakv/modelutils.py:L33-L34` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L33-L34)

```python
    layers = get_layers(model)
    device = devices[0] if not offload_activations else torch.device("cpu")
```

[`aquakv/modelutils.py:L45-L69` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L45-L69)

```python
    emb = model.get_input_embeddings()
    emb_device = emb.weight.device
    if emb_device.type != "cuda":
        emb = emb.to(device)
        # opt has other embeddings
        if model.config.model_type == "opt":
            model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(device)
            if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
                model.model.decoder.project_in = model.model.decoder.project_in.to(device)
    device = emb.weight.device  # now default device is the one where the embeddings are.
    layer_device = next(layers[0].parameters()).device
    layers[0] = layers[0].to(device)

    dtype = next(iter(model.parameters())).dtype
    nsamples_per_device = (len(data) - 1) // len(devices) + 1
    inps = [
        torch.zeros(
            (min(nsamples_per_device, len(data) - i * nsamples_per_device), model_seqlen, model.config.hidden_size),
            dtype=dtype,
            device=devices[i] if not offload_activations else "cpu",
            pin_memory=offload_activations,
        )
        for i in range(len(devices))
    ]
    forward_arg_names = ["attention_mask", "position_ids"]
```

[`aquakv/modelutils.py:L83-L101` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L83-L101)

```python
        def forward(self, inp, **kwargs):
            inps[cache["i"] // nsamples_per_device][cache["i"] % nsamples_per_device] = inp
            cache["i"] += 1
            for forward_arg_name in forward_arg_names:
                cache[forward_arg_name] = kwargs.get(forward_arg_name)
            raise CatcherExit()

    layers[0] = Catcher(layers[0])
    saved_num_threads = torch.get_num_threads()
    torch.set_num_threads(min(16, saved_num_threads))
    for batch_inps in data:
        try:
            if isinstance(batch_inps, (list, tuple)):
                batch_inps, *_ = batch_inps
            batch_inps = batch_inps.to(device)
            # call model.forward to trigger the Catcher
            model(batch_inps, attention_mask=torch.ones_like(batch_inps))
        except CatcherExit:
            pass  # exit after catcher finished without running the rest of the model layers
```

[`aquakv/modelutils.py:L103-L107` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L103-L107)

```python
    torch.set_num_threads(saved_num_threads)
    layers[0] = layers[0].module

    layers[0] = layers[0].to(layer_device)
    model.get_input_embeddings().to(emb_device)
```

[`aquakv/modelutils.py:L114-L116` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L114-L116)

```python
    forward_args = {k: cache[k] for k in forward_arg_names}
    assert cache["i"] == sum(len(inp_tensor) for inp_tensor in inps), "internal error: found empty rows in inps"
    return inps, forward_args
```

**Comparison.** This obtains the same initial states at the first block boundary. For Llama, replace the first decoder layer temporarily. Each model call starts with an all-ones mask. The catcher copies its input into the next row of a pinned CPU buffer $[256,T,\text{hidden size}]$ with the parameter dtype and aborts the rest of that forward. It overwrites the captured block mask and position IDs on each call, returning the last pair for reuse. The block mask is the one the model has prepared internally.

### 10. Prepare rotations and initialize both histories

**Main body.** §3.2, Algorithm 1, lines 2–4 initialize $(K_\mathrm{old},V_\mathrm{old})$ as empty and create an empty predictor collection. §3.3, “Positional embeddings” (p. 6), distinguishes pre- and post-RoPE representations. The main body does not specify the rotary API.

**Code**

[`train_predictors.py:L265-L279` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L265-L279)

```python
    for k, v in forward_args.items():
        forward_args[k] = v.to(args.devices[0]) if isinstance(v, torch.Tensor) else v

    # this is to make it compatible with transformers 4.48>=
    model.model.rotary_emb.to(args.devices[0])
    forward_args["position_embeddings"] = model.model.rotary_emb.forward(
        inps[0][:1].to(args.devices[0]), torch.arange(0, args.model_seqlen).unsqueeze(0).to(args.devices[0]))
    model.model.rotary_emb.cpu()

    outs = [torch.zeros_like(inp_tensor, pin_memory=inp_tensor.is_pinned()) for inp_tensor in inps]
    old_attn_keys = None
    old_attn_values = None

    key_predictors = {}
    value_predictors = {}
```

**Comparison.** The histories agree. The release moves tensor arguments to the single compute device and computes one cosine/sine pair for positions $0,\ldots,T-1$ from the model’s rotary module. It reuses this pair for the fixed-length windows. The second hidden-state buffer supports a swap after each block. Two dictionaries will index key and value modules separately.

### 11. Run one clean block and collect its targets

**Main body.** §3.2, Algorithm 1, lines 4–7 first obtain $(K,V)$ from the block on $X$ and then set $X\leftarrow\mathrm{block}(X)$. §3.3 (p. 6) identifies the clean forward and discusses pre-RoPE prediction.

**Code**

[`train_predictors.py:L24-L27` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L24-L27)

```python
    def forward(self, inp, **kwargs):
        output = self.inner(inp)
        self.outputs.append(output.to('cpu' if self.offload_activations else inp.device, copy=True))
        return output
```

[`train_predictors.py:L281-L290` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L281-L290)

```python
    for layer_index in range(len(layers)):
        print(f"\n---------------- Layer {layer_index} of {len(layers)} ----------------")
        layer_device_original = next(layers[layer_index].parameters()).device
        layer_dtype_original = next(layers[layer_index].parameters()).dtype
        layer = layers[layer_index].to(device=args.devices[0], dtype=args.compute_dtype or layer_dtype_original)

        layer.self_attn.k_proj = OutputCatcher(layer.self_attn.k_proj, args.offload_activations)
        layer.self_attn.v_proj = OutputCatcher(layer.self_attn.v_proj, args.offload_activations)

        modelutils.update_outs_inplace_(args.devices, layer, inps, outs, **forward_args, compute_mse=False)
```

[`aquakv/modelutils.py:L136-L138` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L136-L138)

```python
    assert len(inps) == len(outs) == len(devices)
    if len(devices) == 1:
        return _update_outs(layer, inps[0], outs[0], **kwargs)
```

[`aquakv/modelutils.py:L158-L161` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L158-L161)

```python
    device = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    out_losses = []
    for j in trange(len(inps_tensor), desc="calc outs after quantization", leave=False):
        outs_batch = layer(inps_tensor[j].to(device).unsqueeze(0), **forward_args)[0]
```

[`aquakv/modelutils.py:L170` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/modelutils.py#L170)

```python
        outs_tensor[j].copy_(outs_batch.reshape_as(outs_tensor[j]), non_blocking=True)
```

[`train_predictors.py:L292-L307` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L292-L307)

```python
        attn_keys = layer.self_attn.k_proj.outputs
        assert all(elem.shape[0] == 1 for elem in attn_keys)
        attn_keys = [elem[0] for elem in attn_keys]

        attn_values = layer.self_attn.v_proj.outputs
        assert all(elem.shape[0] == 1 for elem in attn_values)
        attn_values = [elem[0] for elem in attn_values]

        layer.self_attn.k_proj = layer.self_attn.k_proj.inner
        layer.self_attn.v_proj = layer.self_attn.v_proj.inner

        layers[layer_index] = layer.to(device=layer_device_original, dtype=layer_dtype_original)
        del layer
        torch.cuda.empty_cache()

        inps, outs = outs, inps
```

**Comparison.** The equations agree. A single forward on each sequence captures both projection outputs and returns them unchanged. Remove the singleton batch axis from each copy to get lists of $[T,C]$ targets. The keys precede RoPE and the values precede attention. Restore the modules and swap the clean output buffer into the next block’s input. Quantized reconstructions update only the predictor history. Neither prefix positions nor recent positions are removed from these calibration rows.

### 12. Bootstrap the previous pair without fitting a layer-zero map

**Main body.** §3.2, Algorithm 1, lines 8–11 literally assign $(K_\mathrm{old},V_\mathrm{old})\leftarrow(K,V)$ and continue. The adjacent §3.2 text describes direct first-layer compression. §4.1 (p. 7) specifies four bits by default for Llama.

**Code**

[`train_predictors.py:L309-L324` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L309-L324)

```python
        if layer_index == 0:
            old_attn_keys = attn_keys
            old_attn_values = attn_values
            if args.not_quantize_first_layer:
                print("Not quantizing first layer")
                continue

        ### training predictor below ###
        key_predictor_inputs = list(old_attn_keys)

        if layer_index == 0:
            key_predictor, mse_train_keys, mse_valid_keys = None, 10000, 10000
        else:
            key_predictor, mse_train_keys, mse_valid_keys = get_predictor(args, key_predictor_inputs, attn_keys)
        
        attn_keys = get_dequant_values(args, quantizer if layer_index != 0 else first_layer_quantizer, key_predictor, key_predictor_inputs, attn_keys)
```

[`train_predictors.py:L332-L338` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L332-L338)

```python
        value_predictor_inputs = [
            torch.cat([k_i, old_v_i], dim=-1) for k_i, old_v_i in zip(attn_keys, old_attn_values)]
        if layer_index == 0:
            value_predictor, mse_train_values, mse_valid_values = None, 10000,10000
        else:
            value_predictor, mse_train_values, mse_valid_values = get_predictor(args, value_predictor_inputs, attn_values)
        attn_values = get_dequant_values(args, quantizer if layer_index != 0 else first_layer_quantizer, value_predictor, value_predictor_inputs, attn_values)
```

**Comparison.** Only `--not_quantize_first_layer` takes the literal early exit. The README path sets both predictors to `None`. The reconstruction routine below substitutes zeros, so the pair advanced to layer one is $(R_0(K_0),R_0(V_0))$ using the 256-row grid. The constructed value input is unused by a null predictor. The two placeholder diagnostic numbers never become weights. This follows the text and §4.1 and changes the regressors relative to a literal reading of line 9.

### 13. Select the key features and target on every later layer

**Main body.** §§3.1–3.2 (pp. 4–5), Algorithm 1, lines 12–13 choose the same token’s previous reconstructed key and fit $f_K=\arg\min_f\|f(K_\mathrm{old})-K\|_2^2$.

**Code**

[`train_predictors.py:L317-L322` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L317-L322)

```python
        key_predictor_inputs = list(old_attn_keys)

        if layer_index == 0:
            key_predictor, mse_train_keys, mse_valid_keys = None, 10000, 10000
        else:
            key_predictor, mse_train_keys, mse_valid_keys = get_predictor(args, key_predictor_inputs, attn_keys)
```

**Comparison.** The inputs and targets agree. Each key row has width $C$ and the target is the current original projection. The predictor receives no separate input from another token, a value projection or a more distant layer. This call and the value call use the same splitting and regression steps below, with distinct fitted parameters.

### 14. Split sequences before flattening tokens

**Main body.** §4 (p. 6) reserves 32 sequences for hyperparameter selection and fits on the other 224. §3.2, Algorithm 1, lines 13 and 17 do not specify a permutation or token weighting.

**Code**

[`train_predictors.py:L33-L41` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L33-L41)

```python
    device = args.devices[0]
    X = torch.stack(predictor_inputs, dim=0)
    Y = torch.stack(targets, dim=0)
    assert X.shape[:-1] == Y.shape[:-1] == (args.total_nsamples, args.model_seqlen)
    train_ids, valid_ids = torch.randperm(
        len(X), generator=torch.Generator(X.device).manual_seed(args.seed), device=X.device
    ).split_with_sizes((args.total_nsamples - args.valid_nsamples, args.valid_nsamples))
    X_train, X_valid, Y_train, Y_valid = X[train_ids], X[valid_ids], Y[train_ids], Y[valid_ids]
    X_train, X_valid, Y_train, Y_valid = [t.flatten(0, -2) for t in (X_train, X_valid, Y_train, Y_valid)]
```

[`train_predictors.py:L50-L54` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L50-L54)

```python
    mse_train = compute_relative_mse(
        predictor, X_train, Y_train, compute_device=device, chunk_size=args.chunk_size)
    mse_valid = compute_relative_mse(
        predictor, X_valid, Y_valid, compute_device=device, chunk_size=args.chunk_size)
    return predictor, mse_train, mse_valid
```

**Comparison.** The counts agree. A new generator on the feature device is seeded identically for each call. With offload the permutation is on CPU. The first 224 permuted sequence IDs supply $224\cdot8192=1{,}835{,}008$ rows per fit and the final 32 sequences stay separate. The two leading dimensions collapse in that order. Every retained token receives equal weight. The trainer computes diagnostics on both splits but contains no hyperparameter-selection loop or refit on the holdout.

### 15. Accumulate the augmented Gram matrix

**Main body.** §3.2, Algorithm 1, lines 13 and 17 state squared-error regression with a closed-form linear default. The main body does not specify an intercept, accumulation dtype or blocking.

**Code**

[`train_predictors.py:L178-L189` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L178-L189)

```python
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=4096,
        help="Number of tokens in one chunk.",
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=1e-3,
        help="Percent of the average Hessian diagonal to use for dampening.",
    )
```

[`train_predictors.py:L42-L45` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L42-L45)

```python
    weight, bias = fit_linear_regression(
        X_train, Y_train, reg_rate=args.percdamp, fit_intercept=True,
        compute_device=device, compute_dtype=torch.float32, chunk_size=args.chunk_size
    )
```

[`aquakv/linear_utils.py:L31-L33` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/linear_utils.py#L31-L33)

```python
    assert X.ndim == Y.ndim == 2 and X.shape[0] == Y.shape[0], "X, Y must be [nsamples, in/out_features]"
    (nsamples, in_features), (_, out_features), source_device = X.shape, Y.shape, Y.device
    orig_dtype = X.dtype
```

[`aquakv/linear_utils.py:L42-L50` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/linear_utils.py#L42-L50)

```python
        CXX = torch.zeros(in_features + 1, in_features + 1, device=compute_device, dtype=compute_dtype or X.dtype)
        for chunk_start in trange(0, nsamples, chunk_size, desc='fit_linear_regression::CXX',
                                  leave=False, disable=not verbose):
            xb = X[chunk_start: chunk_start + chunk_size].to(
                device=compute_device, dtype=compute_dtype, non_blocking=True)
            if fit_intercept:
                xb = torch.cat([xb, torch.ones(xb.shape[0], 1, device=xb.device)], dim=1)
            CXX = torch.addmm(CXX, xb.T, xb, out=CXX)
            del xb
```

**Comparison.** For either fit, write $F$ for the feature rows, $Y$ for the corresponding targets, and $Z=[F,\mathbf 1]$. The call explicitly enables an intercept. The default chunked branch streams 4,096 rows at a time to the compute device in FP32 and accumulates $G=\sum_b Z_b^\top Z_b$ in place without dividing by the number of rows. Its dimension is $(C+1)^2$ entries for keys or $(2C+1)^2$ for values.

### 16. Damp every coordinate and form the pseudoinverse

**Main body.** §3.2, Algorithm 1, lines 13 and 17 show unpenalized squared error. No regularizer or inverse tolerance is specified in the main body.

**Code**

[`aquakv/linear_utils.py:L52-L58` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/linear_utils.py#L52-L58)

```python
    if reg_rate > 0:
        ix = torch.arange(len(CXX), device=compute_device or source_device)
        CXX[ix, ix] += reg_rate * abs(torch.diag(CXX)).mean()
        del ix

    CXX_pinv = torch.pinverse(CXX)
    del CXX
```

**Comparison.** This changes the fit. With positive default `percdamp`, set $\lambda=10^{-3}\operatorname{mean}(|\operatorname{diag}G|)$ on the unmodified augmented Gram matrix and compute $P=(G+\lambda I)^\dagger$ using `torch.pinverse` with no explicit tolerance. The last diagonal, equal to the training row count before damping, contributes to the mean and receives the same penalty. This is ridge regression on both weights and intercept. A nonpositive rate skips the addition.

### 17. Accumulate the cross-product and install the affine module

**Main body.** §3.2, Algorithm 1, lines 13, 17 and 20 require fitted functions that can be used immediately. The main body leaves the parameter orientation and conversion to storage dtype open.

**Code**

[`aquakv/linear_utils.py:L64-L83` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/linear_utils.py#L64-L83)

```python
        CXY = torch.zeros(in_features + 1, out_features, device=compute_device, dtype=compute_dtype or X.dtype)
        for chunk_start in trange(0, nsamples, chunk_size, desc='fit_linear_regression::CXY',
                                  leave=False, disable=not verbose):
            xb, yb = [tensor[chunk_start: chunk_start + chunk_size].to(
                device=compute_device, dtype=compute_dtype, non_blocking=True)
                for tensor in (X, Y)]
            if fit_intercept:
                xb = torch.cat([xb, torch.ones(xb.shape[0], 1, device=xb.device)], dim=1)
            CXY = torch.addmm(CXY, xb.T, yb, out=CXY)
            del xb, yb
        del X, Y

    W = (CXX_pinv @ CXY).T.to(source_device, dtype=orig_dtype)

    if fit_intercept:
        W, bias = W[:, :-1], W[:, -1]
    else:
        bias = None

    return W, bias
```

[`train_predictors.py:L46-L49` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L46-L49)

```python
    predictor = nn.Linear(*weight.shape[::-1], dtype=X.dtype, device=device)
    with torch.no_grad():
        predictor.weight[...] = weight
        predictor.bias[...] = bias
```

**Comparison.** The second FP32 pass re-creates exactly the same augmented rows and accumulates $M=\sum_bZ_b^\top Y_b$. Compute $(PM)^\top$, then convert to the target’s device and the input’s original dtype. Split off the last **column** as bias. Copy into a dense module computing $FW^\top+b$ at the input dtype. The key module stores $W_K[C,C]$ and $b_K[C]$, the value module $W_V[C,2C]$ and $b_V[C]$. Both use the rounded parameters for the subsequent reconstructions.

### 18. Reconstruct the key everywhere, including held-out sequences

**Main body.** §3.2, Algorithm 1, lines 14–15 give $K_\mathrm{residue}=D(Q(K-f_K(K_\mathrm{old})))$ and $K_\mathrm{rec}=f_K(K_\mathrm{old})+K_\mathrm{residue}$. The main body does not describe the loop over splits.

**Code**

[`train_predictors.py:L324-L327` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L324-L327)

```python
        attn_keys = get_dequant_values(args, quantizer if layer_index != 0 else first_layer_quantizer, key_predictor, key_predictor_inputs, attn_keys)
        del key_predictor_inputs
        if layer_index != 0:
            key_predictors[layer_index] = key_predictor.cpu()
```

[`train_predictors.py:L57-L75` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L57-L75)

```python
@torch.no_grad()
def get_dequant_values(
        args: Namespace, quantizer: QuantizerBase, predictor: nn.Module,
        predictor_inputs: Sequence[torch.Tensor], values: Sequence[torch.Tensor]):
    """Return a list of reconstructed (quantized-dequantized with predictor) tensors; values can be K or V"""
    assert len(predictor_inputs) == len(values)
    values_dequantized = []
    for i in trange(len(predictor_inputs), desc='get_dequant_values', leave=False):
        predictor_inputs_i = predictor_inputs[i].to(args.devices[0], non_blocking=True)
        values_i = values[i].to(args.devices[0], non_blocking=True)
        if predictor is None:
            values_pred_i = torch.zeros_like(values_i, device=values_i.device)
        else:
            values_pred_i = predictor(predictor_inputs_i)
        values_delta = values_i - values_pred_i
        values_delta_dequant_i = quantizer.quantize_dequantize(values_delta.flatten(0, -2)).reshape(values_delta.shape)
        values_dequantized.append(
            (values_delta_dequant_i + values_pred_i).to(values[i].device, non_blocking=True))
    return values_dequantized
```

**Comparison.** The residual sign and the reconstruction agree. For each sequence in the original list order, evaluate the fitted map (or create a zero prediction), subtract it from the target, flatten the leading axes, round-trip the difference through the chosen codec, restore shape, then add **decoded difference plus prediction**. Copy back to the target’s device. This is applied to all 256 windows so later splits still index aligned histories. The key module moves to CPU only after the reconstruction.

### 19. Fit and reconstruct the value using the just-decoded key

**Main body.** §3.2, Algorithm 1, lines 16–19 define $U=[V_\mathrm{old}\,;\,K_\mathrm{rec}]$, $f_V=\arg\min_f\|f(U)-V\|_2^2$, $V_\mathrm{residue}=D(Q(V-f_V(U)))$ and $V_\mathrm{rec}=f_V(U)+V_\mathrm{residue}$.

**Code**

[`train_predictors.py:L332-L340` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L332-L340)

```python
        value_predictor_inputs = [
            torch.cat([k_i, old_v_i], dim=-1) for k_i, old_v_i in zip(attn_keys, old_attn_values)]
        if layer_index == 0:
            value_predictor, mse_train_values, mse_valid_values = None, 10000,10000
        else:
            value_predictor, mse_train_values, mse_valid_values = get_predictor(args, value_predictor_inputs, attn_values)
        attn_values = get_dequant_values(args, quantizer if layer_index != 0 else first_layer_quantizer, value_predictor, value_predictor_inputs, attn_values)
        if layer_index != 0:
            value_predictors[layer_index] = value_predictor.cpu()
```

**Comparison.** The dependencies agree, but the column order is reversed. The release concatenates $[\,\widehat K_\ell,\widehat V_{\ell-1}\,]$ along the final axis. It repeats the same split, damped fit and residual reconstruction with $V_\ell$ as target. In the saved matrix, columns $0$ through $C-1$ multiply the current key. To feed the paper’s order to an existing checkpoint, exchange the two $C$-column blocks of $W_V$ and keep the bias fixed. Supplying a clean or a prediction-only key changes the input even with correctly ordered weights.

### 20. Advance the pair and serialize the predictors

**Main body.** §3.2, Algorithm 1, lines 20–23 store both functions for the layer, replace the previous pair with $(K_\mathrm{rec},V_\mathrm{rec})$, continue to the last block and return the predictors.

**Code**

[`train_predictors.py:L326-L327` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L326-L327)

```python
        if layer_index != 0:
            key_predictors[layer_index] = key_predictor.cpu()
```

[`train_predictors.py:L339-L340` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L339-L340)

```python
        if layer_index != 0:
            value_predictors[layer_index] = value_predictor.cpu()
```

[`train_predictors.py:L349-L351` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L349-L351)

```python
        old_attn_keys, old_attn_values = attn_keys, attn_values

    torch.save(dict(key_predictors=key_predictors, value_predictors=value_predictors), args.predictors_output_path)
```

**Comparison.** The recurrence agrees. Both histories advance together only after the value reconstruction. For $L$ blocks the serialized dictionary contains two dictionaries of CPU modules keyed by zero-based integers $1,\ldots,L-1$. Each layer contributes $3C^2+2C$ fitted scalars. The checkpoint contains no calibration activations, residual codes, grid choice, buffer settings or updated transformer weights. The consumer must recreate the codec and use matching feature widths and dtypes.

<a id="drivers"></a>

## Inference drivers and their call boundaries

### 21. Reload the predictors and model for fixed-length calls

**Main body.** §4 (p. 6) calls for cached autoregressive processing of 8,192-token sequences on a base model. §3.2, Algorithm 1, line 23 supplies the predictors. The main body does not specify the checkpoint loader, tokenizer or dtype policy.

**Code**

[`README.md:L56-L58` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/README.md#L56-L58)

```bash
python evaluate_perplexity.py --model_name $MODEL_PATH --model_seqlen $MODEL_SEQLEN --predictors_input_path $PREDICTORS_SAVE_PATH \
  --edenn_d $EDENN_D --edenn_n $EDENN_N --hadamard_groupsize $HADAMARD_GROUPSIZE \
  --prefix_size $PREFIX_SIZE --recent_buffer_size $RECENT_BUFFER_SIZE
```

[`evaluate_perplexity.py:L80-L85` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_perplexity.py#L80-L85)

```python
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "float32", "bfloat16"],
        help="dtype to load the model in",
```

[`evaluate_perplexity.py:L143-L163` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_perplexity.py#L143-L163)

```python
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # loading predictors
    key_predictors, value_predictors = None, None
    if args.predictors_input_path:
        key_values_predictors = torch.load(args.predictors_input_path, weights_only=False)
        key_predictors, value_predictors = key_values_predictors["key_predictors"], key_values_predictors["value_predictors"]
        [key_predictors[i].to(device) for i in key_predictors]
        [value_predictors[i].to(device) for i in value_predictors]

    # loading model and datasets
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    config = transformers.AutoConfig.from_pretrained(args.model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_name, config=config, torch_dtype=args.torch_dtype, low_cpu_mem_usage=True, device_map='auto')
    print(model)

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name, config=config, padding_side="left")

    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")['input_ids']
    step_size = args.chunk_size
```

**Comparison.** This command uses the same base model as calibration. Loading restores complete modules and moves each to the selected device without recasting its parameters. The model uses automatic dtype and device placement. The caller joins the test texts with two newlines, tokenizes the resulting string once with left padding configured and takes input IDs. No calibration-time BOS/EOS override is applied here. Omitting the checkpoint leaves both dictionaries `None`.

### 22. Construct the fixed-length cache factory

**Main body.** §3.3 (p. 6) requires a separate uncompressed prefix, a recent buffer and incremental layer-wise coding. §4.1 (p. 7) specifies the first-layer exception. The main body says materializing only one layer at a time is possible.

**Code**

[`evaluate_perplexity.py:L124-L133` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_perplexity.py#L124-L133)

```python
    parser.add_argument(
        "--not_quantize_first_layer",
        action="store_true",
        help="If this flag is set, the first layer will not be quantized.",
    )
    parser.add_argument("--prefix_size",
                        type=int,
                        default=4,
                        help="The number of first tokens that will not be quantized, because of attention sink.")
    parser.add_argument("--no_quant", action="store_true", help="Do not quantize.")
```

[`evaluate_perplexity.py:L165-L206` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_perplexity.py#L165-L206)

```python
    common_quantizer_kwargs = dict(
        hadamard_groupsize=args.hadamard_groupsize,
        channel_size=config.head_dim * config.num_key_value_heads
    )

    with torch.no_grad():
        if args.no_quant:
            cache_factory = None
        else:
            quantizer = HiggsQuantizer(
                edenn_d=args.edenn_d, 
                edenn_n=args.edenn_n, 
                **common_quantizer_kwargs
            )
            if args.not_quantize_first_layer:
                first_layer_quantizer = None
            else:
                first_layer_quantizer = HiggsQuantizer(
                    edenn_d=2, 
                    edenn_n=256, 
                    **common_quantizer_kwargs
                )

            cache_factory = lambda: TreatPrefixSeparately(
                prefix_size=args.prefix_size,
                prefix_cache=transformers.DynamicCache(),
                suffix_cache=PredictorHiggsCache(
                    config=model.config, 
                    min_buffer_size=args.recent_buffer_size,
                    save_dequantized_values=True,
                    make_quantized_cache=partial(
                        SingleChunkQuantizedCacheWithPredictors,
                        quantizer=quantizer,
                        key_predictors=key_predictors,
                        value_predictors=value_predictors,
                        first_layer_quantizer=first_layer_quantizer
                    )
                )
            )

        ppl_quantized = evaluate_perplexity(model, testenc, args.model_seqlen, device=device,
                                            step_size=step_size, cache_factory=cache_factory)
```

**Comparison.** The prefix, threshold and grid choices agree. `--no_quant` would bypass the factory, but the release example leaves that flag off. Each factory call creates a fresh prefix and suffix, and a partial constructor binds the shared modules and both quantizers to every suffix chunk. The explicit `save_dequantized_values=True` makes completed chunks dense after replay. This overrides the class default.

### 23. Determine which tokens share one call and one cache

**Main body.** §4 (p. 6) specifies cached sequence processing but gives no number of new tokens per call or final-window test.

**Code**

[`evaluate_perplexity.py:L100-L111` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_perplexity.py#L100-L111)

```python
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=32,
        help="Number of tokens processed in one forward pass for simulated sequential generation.",
    )
    parser.add_argument(
        "--recent_buffer_size",
        type=int,
        default=128,
        help="Accumulate at least this many tokens before quantizing.",
    )
```

[`evaluate_perplexity.py:L22-L26` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_perplexity.py#L22-L26)

```python
    if step_size is None:
        step_size = seqlen
    inps = [data[:, start : start + seqlen]
            for start in range(0, data.shape[1], seqlen) if start + seqlen < data.shape[1]
            ]  # ignore last incomplete sequence as in the GPTQ paper
```

[`evaluate_perplexity.py:L32-L45` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_perplexity.py#L32-L45)

```python
    for sequence_index, input_ids in enumerate(tqdm(inps, desc="Evaluating perplexity")):
        input_ids = input_ids.to(device)
        with torch.amp.autocast("cuda", enabled=amp_dtype is not None, dtype=amp_dtype or torch.float32):
            if cache_factory is None:
                cache = DynamicCache()
            else:
                cache = cache_factory()
            dtype = amp_dtype or next(model.parameters()).dtype
            lm_logits = torch.zeros(
                    (input_ids.shape[0], input_ids.shape[1], model.get_output_embeddings().out_features), device=device, dtype=dtype)
            for i in range(0, input_ids.shape[1], step_size):
                out = model(input_ids[:, i: i + step_size], use_cache=True, past_key_values=cache)
                assert out.past_key_values is cache
                lm_logits[:, i: i + step_size, ...] = out.logits
```

**Comparison.** The command supplies a step of 32, overriding the helper’s full-sequence fallback. Slice consecutive nonoverlapping windows at multiples of $T$ with the strict test $\text{start}+T<\text{length}$, excluding even a final full window ending exactly at the data boundary. Start a fresh cache per window and pass that same object through all 32-token calls. Assemble returned logits in sequence order at model dtype with no explicit AMP dtype. The causal model still masks future tokens within each call. Its cache makes one flush decision per layer per call.

### 24. Resolve the generation checkpoint and prompt length

**Main body.** §4 (pp. 6–7) describes LongBench with Instruct models and longer contexts. §4.2 (p. 8) distinguishes base and Instruct checkpoints. Neither section defines the repository alias mapping or launch settings.

**Code**

[`README.md:L45-L46` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/README.md#L45-L46)

```bash
# LongBench
LONGBENCH_MODEL_NAME=llama-3.2-3B
```

[`README.md:L60-L63` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/README.md#L60-L63)

```bash
python evaluate_longbench.py --model $LONGBENCH_MODEL_NAME --predictors_input_path=$PREDICTORS_SAVE_PATH \
 --edenn_d $EDENN_D --edenn_n $EDENN_N --hadamard_groupsize $HADAMARD_GROUPSIZE \
 --prefix_size $PREFIX_SIZE --recent_buffer_size $RECENT_BUFFER_SIZE \
 --datasets=$LONGBENCH_DATASETS --out_path=$LONGBENCH_OUT_PATH --quantize
```

[`LongBench/config/model2path.json:L3` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/model2path.json#L3)

```json
    "llama-3.2-3B": "unsloth/Llama-3.2-3B",
```

[`LongBench/config/model2path.json:L6` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/model2path.json#L6)

```json
    "llama-3.2-3B-Instruct": "meta-llama/Llama-3.2-3B-Instruct",
```

[`LongBench/config/model2maxlen.json:L10` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/model2maxlen.json#L10)

```json
    "llama-3.2-3B": 131072,
```

[`evaluate_longbench.py:L255-L270` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L255-L270)

```python
if __name__ == '__main__':
    time_started = time.time()
    seed_everything(42)
    args = parse_args()
    world_size = 1
    mp.set_start_method('spawn', force=True)

    if args.quantize != (args.edenn_n is not None or args.edenn_d is not None):
        raise RuntimeError(f"--quantize is {args.quantize}, but {args.edenn_n=} and {args.edenn_d=}")

    model2path = json.load(open("LongBench/config/model2path.json", "r"))
    model2maxlen = json.load(open("LongBench/config/model2maxlen.json", "r"))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_name = args.model
    # define your model
    max_length = model2maxlen[model_name]
```

[`evaluate_longbench.py:L193-L200` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L193-L200)

```python
def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
```

[`evaluate_longbench.py:L134-L141` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L134-L141)

```python
def get_pred(rank, world_size, data, max_length, max_gen, prompt_format, dataset, model_name, model2path, out_path, cache):
    free_port = find_free_port()
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(free_port)
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    device = torch.device(f'cuda:{rank}')
    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, device)
```

[`evaluate_longbench.py:L211-L223` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L211-L223)

```python
    elif "llama-3.1" in model_name or "llama-3.2" in model_name or "Qwen" in model_name:
        model = LlamaForCausalLMWithInputPartitioningForGenerationOnly.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16  # float16
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    else:
        raise NotImplementedError(f"Could not load {model_name}")

    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model = model.eval()
    return model, tokenizer
```

**Comparison.** The example diverges from §4. The actual alias maps to `unsloth/Llama-3.2-3B`. The Instruct alias is separate. This changes both model weights and chat formatting. The parent seeds with 42 and starts one worker using NCCL and CUDA. This Llama branch loads a BF16 generation wrapper, assigns the tokenizer’s pad ID and enters evaluation mode. It uses a 131,072-token prompt limit. Predictor moves below do not supply a dtype conversion, so their calibration dtype must be compatible.

### 25. Bind the generation cache and restore its modules

**Main body.** §§3.2–3.3 (pp. 5–6) reuse learned predictors and apply per-token quantization. §4.1 specifies the Llama first layer. The main body has no constructor defaults for either evaluator.

**Code**

[`evaluate_longbench.py:L87-L91` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L87-L91)

```python
    parser.add_argument(
        "--not_quantize_first_layer",
        action="store_true",
        help="If this flag is set, the first layer will not be quantized.",
    )
```

[`evaluate_longbench.py:L305-L325` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L305-L325)

```python
        if args.quantize:
            custom_quantization = True
            if args.predictors_input_path:
                key_values = torch.load(args.predictors_input_path, weights_only=False)
                key_predictors, value_predictors = key_values["key_predictors"], key_values["value_predictors"]
            else:
                key_predictors = None
                value_predictors = None

            cache = partial(get_aqua_cache,
                            hadamard_groupsize=args.hadamard_groupsize,
                            edenn_n=args.edenn_n,
                            edenn_d=args.edenn_d,
                            recent_buffer_size=args.recent_buffer_size,
                            prefix_size=args.prefix_size,
                            config=transformers.AutoConfig.from_pretrained(model2path[model_name]),
                            key_predictors=key_predictors,
                            value_predictors=value_predictors,
                            quantizer_type="higgs",
                            not_quantize_first_layer=args.not_quantize_first_layer
                            )
```

[`LongBench/custom_cache.py:L19-L49` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/custom_cache.py#L19-L49)

```python
    if key_predictors:
        # maybe need to clone if several devices acceptable
        for i in key_predictors:
            key_predictors[i].to(device)
    if value_predictors:
        # maybe need to clone if several devices acceptable
        for i in value_predictors:
            value_predictors[i].to(device)

    # creating higgs quantizer
    common_quantizer_kwargs = dict(
        hadamard_groupsize=hadamard_groupsize,
        channel_size=config.head_dim * config.num_key_value_heads
    )
    if quantizer_type == "higgs":
        quantizer = HiggsQuantizer(
            edenn_d=edenn_d, 
            edenn_n=edenn_n,
            **common_quantizer_kwargs
        )
    else:
        # for the future
        raise NotImplementedError
    if not_quantize_first_layer:
        first_layer_quantizer = None
    else:
        first_layer_quantizer = HiggsQuantizer(
            edenn_d=2, 
            edenn_n=256, 
            **common_quantizer_kwargs
        )
```

[`LongBench/custom_cache.py:L52-L65` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/custom_cache.py#L52-L65)

```python
    cache = TreatPrefixSeparately(prefix_size=prefix_size,
                                  prefix_cache=transformers.DynamicCache(),
                                  suffix_cache=PredictorHiggsCache(
                                                 config=config, min_buffer_size=recent_buffer_size,
                                                 save_dequantized_values=True,
                                                 make_quantized_cache=partial(
                                                   SingleChunkQuantizedCacheWithPredictors,
                                                   quantizer=quantizer,
                                                   key_predictors=key_predictors,
                                                   value_predictors=value_predictors,
                                                   first_layer_quantizer=first_layer_quantizer
                                                 )
                                            ))
    return cache
```

**Comparison.** The example passes `--quantize` and a checkpoint. The partial factory fixes HIGGS, recreates both quantizers and selects dense retention just like the other driver. Each call moves the dictionaries’ modules to the worker device and constructs a new cache. A missing path supplies no predictors. The explicit selector rejects other quantizer types. The flag for unquantized layer zero is absent from the example.

### 26. Prepare the generation input

**Main body.** §4 (pp. 6–7) uses task-dependent LongBench inputs without the short fixed-length cutoff. The main body does not specify trimming, tokenization or chat-template logic.

**Code**

[`evaluate_longbench.py:L271-L281` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L271-L281)

```python
    if args.all:
        datasets = DATASETS
    else:
        assert args.datasets is not None
        datasets = [ds.strip() for ds in args.datasets.split(",")]
        for dataset in datasets:
            if dataset not in DATASETS:
                raise ValueError(f"dataset {dataset} not supported")
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("LongBench/config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("LongBench/config/dataset2maxlen.json", "r"))
```

[`evaluate_longbench.py:L294-L300` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L294-L300)

```python
        else:
            data = load_dataset('THUDM/LongBench', dataset, split='test')
            if not os.path.exists(f"{args.out_path}/{model_name + suffix}"):
                os.makedirs(f"{args.out_path}/{model_name + suffix}")
            out_path = f"{args.out_path}/{model_name + suffix}/{dataset}.jsonl"
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
```

[`evaluate_longbench.py:L142-L153` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L142-L153)

```python
    for json_obj in tqdm(data):
        torch.cuda.empty_cache()
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
```

[`evaluate_longbench.py:L102-L123` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L102-L123)

```python
def build_chat(tokenizer, prompt, model_name):
    if "chatglm3" in model_name:
        prompt = tokenizer.build_chat_input(prompt)
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
    elif "llama2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    elif "xgen" in model_name:
        header = (
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions.\n\n"
        )
        prompt = header + f" ### Human: {prompt}\n###"
    elif "internlm" in model_name:
        prompt = f"<|User|>:{prompt}<eoh>\n<|Bot|>:"
    elif model_name.lower().endswith("instruct"):
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                       tokenize=False, add_generation_prompt=True)
        if prompt.startswith(tokenizer.bos_token):  # BOS will be added again in tokenization
            prompt = prompt[len(tokenizer.bos_token):]

    return prompt
```

[`evaluate_longbench.py:L159-L161` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L159-L161)

```python
        else:
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids[0].shape[-1]
```

**Comparison.** Format the selected prompt template with the input record, then tokenize without truncation. If it exceeds the model limit, decode the first and last 65,536 IDs separately with special tokens skipped and join with no separator. Retokenize the resulting string. The README base alias triggers no chat transformation, even where `build_chat` is called. For the separate Instruct alias the helper adds a generation prompt and strips one leading BOS string before retokenization on tasks that use it. The [caller configuration](#templates) supplies the literal templates and generation limits.

### 27. Start a fresh cache per prompt and choose the next tokens

**Main body.** §3.3 (p. 6) discusses autoregressive generation and §4 (pp. 6–7) identifies the long-context setup. The main body does not define a search policy, stop IDs or generation limits.

**Code**

[`evaluate_longbench.py:L162-L185` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L162-L185)

```python
        if dataset == "samsum": # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length+1,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.encode("\n", add_special_tokens=False)[-1]],
                past_key_values=cache(device),
                use_cache=True
            )[0]
        else:
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                past_key_values=cache(device),
                use_cache=True
            )[0]
        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)
```

[`evaluate_longbench.py:L126-L131` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L126-L131)

```python
def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response
```

**Comparison.** Each prompt gets its own `cache(device)`. Decoding uses one beam and no sampling, with the task’s maximum number of new tokens. For `samsum` the minimum total length is prompt length plus one and the EOS list also contains the last ID of a separately encoded newline. The other calls inherit the model’s stop settings. Take only the generated suffix, skip special tokens, and apply no additional text edits for this base Llama alias.

### 28. Partition a long prefill while preserving absolute positions

**Main body.** §3.3 (p. 6) allows chunking. The main body does not specify a wrapper, prefill width, mask slices or return value. Its reference to Algorithm 4 does not give that algorithm in the main body.

**Code**

[`evaluate_longbench.py:L226-L252` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/evaluate_longbench.py#L226-L252)

```python
class LlamaForCausalLMWithInputPartitioningForGenerationOnly(transformers.LlamaForCausalLM):
    """Llama wrapper that processes long prompts in chunks to save on peak memory usage; returns last chunk logits"""
    chunk_size_tokens = 8192
    TENSOR_KEYS = {'input_ids', 'attention_mask', 'cache_position'}  # <-- only these keys are tensors

    def forward(self, *args, **kwargs):
        assert not torch.is_grad_enabled()
        assert kwargs['past_key_values'] is not None and kwargs['use_cache'], kwargs
        assert not args, args
        for key, value in kwargs.items():
            assert (key in self.TENSOR_KEYS) == isinstance(value, torch.Tensor), (key, kwargs)
        input_len = kwargs['input_ids'].shape[1]
        start_position = kwargs['cache_position'][0].item()
        last_logits = None
        for chunk_start in range(0, input_len, self.chunk_size_tokens):
            chunk_kwargs = dict(kwargs)
            chunk_kwargs['input_ids'] = kwargs['input_ids'][
                                        :, chunk_start: chunk_start + self.chunk_size_tokens]
            chunk_kwargs['attention_mask'] = kwargs['attention_mask'][
                                             :, 0: start_position + chunk_start + self.chunk_size_tokens]
            chunk_kwargs['cache_position'] = kwargs['cache_position'][
                                             ..., chunk_start: chunk_start + self.chunk_size_tokens]
            last_logits = super().forward(**chunk_kwargs).logits

        return transformers.models.llama.modeling_llama.CausalLMOutputWithPast(
            logits=last_logits, past_key_values=kwargs['past_key_values']
        )
```

**Comparison.** The wrapper requires a cache, no gradients, keyword arguments and tensor values only for `input_ids`, `attention_mask` and `cache_position`. It slices IDs and positions in matching blocks of up to 8,192. The attention mask always starts at zero and covers the cached history plus the current block. It forwards each block through the parent model with the same cache, returning only the last block’s logits. A one-token continuation takes one iteration. Whether the external generation library supplies any extra tensor keyword, such as `position_ids`, is unverified. Such a tensor would fail the assertion before the first slice.

<a id="cache"></a>

## Cache update, write and replay

### 29. Initialize the live suffix and its empty write target

**Main body.** §3.3, “Inference Algorithm” (p. 6), describes uncompressed recent tokens and sequential quantization. The main body omits initial state, layer counters and object lifetimes.

**Code**

[`aquakv/cache_utils.py:L65-L81` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L65-L81)

```python
    def __init__(self, *, config: transformers.PretrainedConfig, make_quantized_cache: callable, min_buffer_size: int,
                 save_dequantized_values: bool = False):
        super().__init__()
        self.make_quantized_cache = make_quantized_cache
        self.save_dequantized_values = save_dequantized_values
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.buffer_size = min_buffer_size
        self.buffer_cache = transformers.cache_utils.DynamicCache()
        self.buffer_kwargs = []
        self.combined_buffer_kwargs = None

        self.quantized_caches: List[SingleChunkQuantizedCacheWithPredictors] = []
        self.latest_quantized_cache = self.make_quantized_cache()

        self.next_layer_idx = 0
        self.compressing = False
```

[`aquakv/cache_utils.py:L144-L157` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L144-L157)

```python
    def __init__(self, *, quantizer: QuantizerBase, first_layer_quantizer: QuantizerBase = None,
                 key_predictors: Optional[Dict[int, nn.Module]] = None,
                 value_predictors: Optional[Dict[int, nn.Module]] = None,
                 move_predictors_to_devices: bool = True):
        super().__init__()
        self.quantizer, self.key_predictors, self.value_predictors = quantizer, key_predictors, value_predictors
        self.first_layer_quantizer = first_layer_quantizer
        self.key_states_cache, self.value_states_cache, self.device_map = dict(), dict(), dict()
        self.previous_key_reconstruction = self.previous_value_reconstruction = None
        self.next_layer_idx = 0
        self.seq_length = 0
        self.cos = self.sin = None
        self.head_dim = None
        self.move_predictors_to_devices = move_predictors_to_devices
```

**Comparison.** The outer suffix has a live `DynamicCache`, a list of position metadata, an ordered list of finished chunks and one new write target for the next chunk. The target has separate per-layer key and value dictionaries, a previous pair, a layer cursor and one shared rotary table. A fresh target starts at layer zero with no history. `save_dequantized_values` defaults to false in the class. Both factories above set it to true.

### 30. Route the first four positions to the dense prefix

**Main body.** §3.3, “Relation between AQUA-KV and Attention Sinks” (p. 6), keeps the first four tokens uncompressed. The main body does not give the boundary-crossing case.

**Code**

[`aquakv/cache_utils.py:L19-L21` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L19-L21)

```python
        super().__init__()
        self.prefix_size = prefix_size
        self.prefix_cache, self.suffix_cache = prefix_cache, suffix_cache
```

[`aquakv/cache_utils.py:L23-L48` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L23-L48)

```python
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
               cache_kwargs: Optional[Dict[str, Any]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        num_new_tokens = key_states.shape[-2]
        num_added_to_prefix = min(self.prefix_size - self.prefix_cache.get_seq_length(layer_idx), num_new_tokens)

        if num_added_to_prefix == num_new_tokens and num_new_tokens > 0:
            assert self.suffix_cache.get_seq_length(layer_idx) == 0  # writing to prefix only
            return self.prefix_cache.update(key_states, value_states, layer_idx, cache_kwargs)

        else:
            if cache_kwargs and set(cache_kwargs.keys()) != {'sin', 'cos', 'cache_position'}:
                warnings.warn(f"{self.__class__.__name__} was not tested with {cache_kwargs=}")
            prefix_cache_kwargs = {
                k: (v[..., :num_added_to_prefix, :] if v.ndim > 1 else v[:num_added_to_prefix])
                for k, v in cache_kwargs.items()} if cache_kwargs else cache_kwargs
            suffix_cache_kwargs = {
                k: (v[..., num_added_to_prefix:, :] if v.ndim > 1 else v[num_added_to_prefix:])
                for k, v in cache_kwargs.items()} if cache_kwargs else cache_kwargs
            prefix_keys, prefix_values = self.prefix_cache.update(
                key_states[..., :num_added_to_prefix, :], value_states[..., :num_added_to_prefix, :],
                layer_idx, prefix_cache_kwargs)
            suffix_keys, suffix_values = self.suffix_cache.update(
                key_states[..., num_added_to_prefix:, :], value_states[..., num_added_to_prefix:, :],
                layer_idx, suffix_cache_kwargs)

            return torch.cat([prefix_keys, suffix_keys], dim=-2), torch.cat([prefix_values, suffix_values], dim=-2)
```

**Comparison.** The policy agrees. At each layer take $p=\min(4-\text{prefix length at that layer},\,\text{new length})$. If every new token fits and the call is nonempty, update only the prefix. Otherwise split the key and value on axis $-2$, split sine and cosine on their token axis and one-dimensional positions on axis 0. Update the prefix even for an empty prefix slice. The suffix processes the remainder. The tensors delivered to attention put the entire dense prefix first. Prefix rows never enter the predictor chain.

### 31. Append live rows and read the already closed chunks

**Main body.** §3.3 (p. 6) leaves recent entries uncompressed. It does not give the order of operations within a call, the empty-read convention or the device transfers.

**Code**

[`aquakv/cache_utils.py:L83-L103` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L83-L103)

```python
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
               cache_kwargs: Optional[Dict[str, Any]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        assert layer_idx in (self.next_layer_idx, 0), (layer_idx, self.next_layer_idx, 0)
        if layer_idx == 0:
            self.buffer_kwargs.append(cache_kwargs)
            assert set(cache_kwargs.keys()) == {'sin', 'cos', 'cache_position'}
        empty = key_states[..., :0, :]
        key_buffer, value_buffer = self.buffer_cache.update(key_states, value_states, layer_idx, cache_kwargs)
        empty_kwargs = {k: (v[..., :0, :] if v.ndim > 1 else v[:0])
                        for k, v in cache_kwargs.items()} if cache_kwargs else cache_kwargs
        dequantized_key_chunks, dequantized_value_chunks = zip(
            *[cache.update(empty, empty, layer_idx, empty_kwargs) for cache in self.quantized_caches
              ] + [(key_buffer, value_buffer)])
        
        # 70B fix
        actual_device = key_buffer.device
        dequantized_key_chunks = [k.to(actual_device) for k in dequantized_key_chunks] 
        dequantized_value_chunks = [v.to(actual_device) for v in dequantized_value_chunks]

        combined_key_states = torch.cat(dequantized_key_chunks, dim=-2)
        combined_value_states = torch.cat(dequantized_value_chunks, dim=-2)
```

[`aquakv/cache_utils.py:L127-L128` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L127-L128)

```python
        self.next_layer_idx = layer_idx + 1
        return combined_key_states, combined_value_states
```

**Comparison.** At layer zero record one metadata dictionary for this suffix call, requiring exactly sine, cosine and positions. Append incoming tensors to the live per-layer cache. Read each completed chunk with empty tensors, followed by the whole live buffer. Move old tensors to the live device, concatenate on the token axis and preserve those results for the return. The cursor normally advances by one and admits a restart at zero. These concatenations happen **before** the threshold test. A call that triggers compression still attends to its original buffered rows.

### 32. Trigger a whole-buffer flush and join the rotary tables

**Main body.** §3.3, “Inference Algorithm” (p. 6), describes up to $r=128$ recent tokens, with compression from the first layer to the last once full. The main body does not specify how a multi-token call crosses the limit.

**Code**

[`aquakv/cache_utils.py:L105-L115` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L105-L115)

```python
        if not self.compressing and key_buffer.shape[-2] >= self.buffer_size:
            self.compressing = True
            self.combined_buffer_kwargs = self.combine_buffer_kwargs()
            self.buffer_kwargs = []

        if self.compressing:
            self.latest_quantized_cache.update(
                key_buffer, value_buffer, layer_idx, self.combined_buffer_kwargs
            )
            self.buffer_cache.key_cache[layer_idx] = empty.clone()
            self.buffer_cache.value_cache[layer_idx] = empty.clone()
```

[`aquakv/cache_utils.py:L130-L134` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L130-L134)

```python
    def combine_buffer_kwargs(self):
        assert len(self.buffer_kwargs) > 0
        return dict(cos=torch.cat([kw['cos'] for kw in self.buffer_kwargs], dim=-2),
                    sin=torch.cat([kw['sin'] for kw in self.buffer_kwargs], dim=-2),
                    cache_position=torch.cat([kw['cache_position'] for kw in self.buffer_kwargs], dim=0))
```

**Comparison.** Layer order agrees. The implementation treats 128 as a minimum trigger, so a multi-token call may overshoot. When reached, set the shared flag, concatenate all recorded cosines and sines on axis $-2$ and positions on axis 0, and clear the metadata list. For each layer write its **entire** live pair with the same combined metadata, then replace its two live slots with cloned empty slices. No trailing window is kept when a flush completes.

### 33. Enter write mode and recover the pre-RoPE rows

**Main body.** §3.3, “Positional embeddings” and “Per-token and per-channel compression” (p. 6), discuss pre-RoPE prediction and token-wise coding. Algorithm 1, line 6 concerns the original target. The main body gives no inverse-rotation call or storage layout.

**Code**

[`aquakv/cache_utils.py:L9` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L9)

```python
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
```

[`aquakv/cache_utils.py:L193-L211` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L193-L211)

```python
        assert layer_idx in (self.next_layer_idx, 0), (layer_idx, self.next_layer_idx, 0)
        assert (key_states is None and value_states is None) or (key_states.shape == value_states.shape)
        saving_new_entries = key_states is not None and key_states.numel() != 0
        assert saving_new_entries == (layer_idx not in self.key_states_cache), "can only write once per layer"
        assert key_states.device == value_states.device and key_states.dtype == value_states.dtype
        if saving_new_entries:  # write mode
            device, dtype = key_states.device, key_states.dtype
            key_states_original, value_states_original = key_states, value_states
            assert 'sin' in cache_kwargs and 'cos' in cache_kwargs
            if self.cos is None:  # save the (identical) sin/cos for future reuse
                self.cos, self.sin = cache_kwargs['cos'], cache_kwargs['sin']

            if self.head_dim is None:
                self.head_dim = key_states.shape[-1]
            # undo rotation using cos(-alpha) = cos(alpha) and sin(-alpha) = -sin(alpha)
            key_states = apply_rotary_to_keys(key_states, cos=self.cos.to(device), sin=-self.sin.to(device))

            # v-- from [batch, num_heads, seq_length, head_dim] to [batch, seq_length, hidden_size]
            key_states, value_states = map(combine_heads, (key_states, value_states))
```

[`aquakv/cache_utils.py:L275-L278` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L275-L278)

```python
def apply_rotary_to_keys(key_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    _, key_states = apply_rotary_pos_emb(
        q=key_states[..., :1, :], k=key_states, cos=cos, sin=sin)
    return key_states
```

[`aquakv/cache_utils.py:L286-L288` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L286-L288)

```python
def combine_heads(key_states: torch.Tensor) -> torch.Tensor:
    assert key_states.ndim == 4  # [batch, num_heads, length, head_dim] -> [batch, length, hidden_dim]
    return key_states.transpose(1, 2).flatten(-2)
```

**Comparison.** The intended coordinates agree. A nonempty update may write a given layer only once. Inputs must match in shape, dtype and device. Preserve the incoming rotated key and value for the return. Save the first sine/cosine pair and head width. Use Llama’s rotation helper with negated sine on keys only, discarding the dummy query result. For split halves $x=[u,v]$, the rotation convention is $x\odot c+[-v,u]\odot s$, broadcasting across heads. Negating $s$ undoes a unit rotation in exact arithmetic. It need not reproduce the clean calibration projection bit for bit. Transpose $[B,h,T,a]$ to $[B,T,h,a]$ and flatten the last two axes of each tensor.

### 34. Write the first layer and keep its dense seed pair

**Main body.** §3.2 (p. 5) describes direct first-layer compression, and §4.1 (p. 7) selects four bits for Llama. Algorithm 1, lines 8–11 are the calibration analogue. The main body does not say which copies coexist during encoding.

**Code**

[`aquakv/cache_utils.py:L213-L228` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L213-L228)

```python
            if layer_idx == 0:
                if self.first_layer_quantizer:
                    ### hacking to not debug
                    self.quantized_first_layer_k_cache = self.first_layer_quantizer.quantize(
                        (key_states).flatten(0, -2))
                    reconstructed_key_states = self.first_layer_quantizer.dequantize(
                        self.quantized_first_layer_k_cache).view_as(key_states).to(dtype=dtype, device=device)
                    self.key_states_cache[0] = reconstructed_key_states
                    self.quantized_first_layer_v_cache = self.first_layer_quantizer.quantize(
                        (value_states).flatten(0, -2))
                    reconstructed_value_states = self.first_layer_quantizer.dequantize(
                        self.quantized_first_layer_v_cache).view_as(value_states).to(dtype=dtype, device=device)
                    self.value_states_cache[0] = reconstructed_value_states
                else:
                    reconstructed_key_states = self.key_states_cache[0] = key_states
                    reconstructed_value_states = self.value_states_cache[0] = value_states
```

**Comparison.** With the recipe’s first codec, flatten batch and time to $BT$ rows, quantize each tensor independently, decode it immediately, view it as $[B,T,C]$ and restore the incoming dtype and device. Dedicated fields hold both quantized objects. Dictionary entries at index zero hold the dense pre-RoPE reconstructions. Without this codec the entries are the unquantized flattened-head tensors. Later reads start directly from the dense pair.

### 35. Predict the next key and store its residual

**Main body.** §3.2 (p. 5), Algorithm 1, lines 12–15 give the calibration counterpart $p_K=f_K(\widehat K_{\ell-1})$, $\widehat K_\ell=p_K+D(Q(K_\ell-p_K))$. Figure 3 (p. 4) illustrates saving residuals during inference. The main body omits device and flattening rules.

**Code**

[`aquakv/cache_utils.py:L159-L167` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L159-L167)

```python
    def predict_next_key_states(self) -> torch.Tensor:
        if self.key_predictors is not None:
            if self.move_predictors_to_devices:
                predictor_device = next(self.key_predictors[self.next_layer_idx].parameters()).device
                if predictor_device != self.previous_key_reconstruction.device:
                    self.key_predictors[self.next_layer_idx].to(self.previous_key_reconstruction.device)
            return self.key_predictors[self.next_layer_idx](self.previous_key_reconstruction)
        else:
            return torch.zeros_like(self.previous_key_reconstruction)
```

[`aquakv/cache_utils.py:L229-L234` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L229-L234)

```python
            else:
                predicted_key_states = self.predict_next_key_states().to(device)
                self.key_states_cache[layer_idx] = self.quantizer.quantize(
                    (key_states - predicted_key_states).flatten(0, -2))
                reconstructed_key_states = predicted_key_states + self.quantizer.dequantize(
                    self.key_states_cache[layer_idx]).view_as(key_states).to(dtype=dtype, device=device)
```

**Comparison.** The prediction and subtraction agree. Select the module using the chunk’s layer cursor. By default move it to the preceding key’s device when needed, then move the prediction to the current device. A null dictionary predicts zeros. A present dictionary must contain this layer. Save only the later layer’s residual code in its key slot, immediately decode it, restore shape and input dtype/device, and add it to the prediction out of place. This yields the key the decoder can reproduce.

### 36. Predict the value, write its residual and advance both states

**Main body.** §3.2, Algorithm 1, lines 16–21 and Figure 3 (pp. 4–5) link the previous value and current reconstructed key to the value prediction. In the paper’s feature order, $p_V=f_V([\widehat V_{\ell-1}\,;\,\widehat K_\ell])$ and $\widehat V_\ell=p_V+D(Q(V_\ell-p_V))$. The main body omits the write-return convention.

**Code**

[`aquakv/cache_utils.py:L169-L180` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L169-L180)

```python
    def predict_next_value_states(self, reconstructed_key_states: torch.Tensor) -> torch.Tensor:
        if self.value_predictors is not None:
            value_predictor_inputs = torch.cat(
                [reconstructed_key_states.to(self.previous_value_reconstruction.device),
                 self.previous_value_reconstruction], dim=-1)
            if self.move_predictors_to_devices:
                predictor_device = next(self.value_predictors[self.next_layer_idx].parameters()).device
                if predictor_device != value_predictor_inputs.device:
                    self.value_predictors[self.next_layer_idx].to(value_predictor_inputs.device)
            return self.value_predictors[self.next_layer_idx](value_predictor_inputs)
        else:
            return torch.zeros_like(self.previous_value_reconstruction)
```

[`aquakv/cache_utils.py:L235-L242` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L235-L242)

```python
                predicted_value_states = self.predict_next_value_states(reconstructed_key_states).to(device)
                self.value_states_cache[layer_idx] = self.quantizer.quantize(
                    (value_states - predicted_value_states).flatten(0, -2))
                reconstructed_value_states = predicted_value_states + self.quantizer.dequantize(
                    self.value_states_cache[layer_idx]).view_as(value_states).to(dtype=dtype, device=device)

            # return original data since it's available, avoid quantization errors for that one step
            result_key, result_value = key_states_original, value_states_original
```

[`aquakv/cache_utils.py:L266-L269` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L266-L269)

```python
        self.next_layer_idx = layer_idx + 1
        self.previous_key_reconstruction = reconstructed_key_states
        self.previous_value_reconstruction = reconstructed_value_states
        return result_key, result_value
```

**Comparison.** The release again uses key first. Transfer that key to the previous value’s device, concatenate along the feature axis, move the affine module if required, and bring the prediction to the current device. A null value dictionary predicts zeros. Encode target minus prediction, immediately decode, cast and add out of place. Save the unrotated key and value reconstructions for the next layer. Both layer-zero and later writes return the incoming pair. The suffix already built the live return before invoking this writer.

### 37. Close only after the final layer and reset the live state

**Main body.** §3.3 (p. 6) specifies incremental quantization through the last layer and says a single layer can be materialized at a time. The main body does not prescribe a frozen chunk representation.

**Code**

[`aquakv/cache_utils.py:L117-L128` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L117-L128)

```python
        if self.compressing and layer_idx == self.num_layers - 1:  # compression done
            cache_to_save = self.latest_quantized_cache
            if self.save_dequantized_values:
                cache_to_save = FrozenCache(cache_to_save, config=self.config)
            self.quantized_caches.append(cache_to_save)

            self.latest_quantized_cache = self.make_quantized_cache()
            self.buffer_cache = transformers.cache_utils.DynamicCache()
            self.combined_buffer_kwargs = None
            self.compressing = False
        self.next_layer_idx = layer_idx + 1
        return combined_key_states, combined_value_states
```

**Comparison.** The layer boundary matches. In both examples the last update constructs `FrozenCache` synchronously, appends that object, replaces the write target and live buffer, clears the combined metadata and lowers the flag. The next call may start at layer zero. With the class default false, the list would instead hold the write-once object, whose noninitial entries are residual codes. The final partial buffer stays live until the threshold is reached or its cache is discarded.

### 38. Start a replay with zero-length inputs

**Main body.** §3.3 (p. 6) describes sequential materialization. The main body contains no numbered decoder, placeholder shape or eager replay procedure.

**Code**

[`aquakv/cache_utils.py:L291-L299` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L291-L299)

```python
class FrozenCache(transformers.cache_utils.DynamicCache):
    def __init__(self, cache: SingleChunkQuantizedCacheWithPredictors, config: transformers.PretrainedConfig):
        super().__init__()
        batch_size = cache.key_states_cache[0].shape[0]
        device, dtype = cache.key_states_cache[0].device, cache.key_states_cache[0].dtype
        cache_length = cache.get_seq_length()
        cache_position = torch.arange(cache_length, device=device)
        past_key_values = get_past_key_values(
            cache=cache, config=config, batch_size=batch_size, device=device, dtype=dtype)
```

[`aquakv/cache_utils.py:L320-L337` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L320-L337)

```python
    if hasattr(config, "head_dim"):
        head_dim = config.head_dim
    # Qwen config doesn't have `head_dim`. It can inferred.
    elif hasattr(config, "hidden_size") and hasattr(config, "num_attention_heads"):
        head_dim = config.hidden_size // config.num_attention_heads
    else:
        raise RuntimeError("Head dim cannot be inferred.")
    empty = torch.zeros(
        batch_size, config.num_key_value_heads, 0, head_dim, device=device, dtype=dtype)
    empty_rotary_coeffs = torch.zeros(
        batch_size, config.num_key_value_heads, 0, head_dim, device=device, dtype=dtype)

    past_key_values = []
    for layer_idx in range(config.num_hidden_layers):
        past_key_values.append(cache.update(
            empty, empty, layer_idx=layer_idx, cache_kwargs=dict(
                cos=empty_rotary_coeffs, sin=empty_rotary_coeffs, cache_position=torch.arange(0, device=device))))
    return past_key_values
```

**Comparison.** The frozen constructor takes batch size, device and dtype from the dense layer-zero key. It uses the configured head width, falling back to hidden width divided by the number of query heads in this helper only. The factories still access `config.head_dim` directly. Construct empty $[B,h,0,a]$ inputs and empty metadata. Iterate once across all model layers, appending each returned pair to a list. These empty inputs select read mode under the same write-once check. The real rotation coefficients were stored on write.

### 39. Rebuild each pair in key-then-value order

**Main body.** §3.2 (p. 5), Algorithm 1, lines 15 and 19 are the reconstruction equations during calibration. §3.3 (p. 6) does not prescribe in-place additions or how a decoder restarts.

**Code**

[`aquakv/cache_utils.py:L243-L257` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L243-L257)

```python
        else:  # read mode
            if layer_idx == 0:
                reconstructed_key_states = self.key_states_cache[0]
                reconstructed_value_states = self.value_states_cache[0]
                device, dtype = reconstructed_key_states.device, reconstructed_key_states.dtype
            else:
                dtype = key_states.dtype
                device = key_states.device
                reconstructed_key_states = self.predict_next_key_states().to(device)
                reconstructed_key_states += self.quantizer.dequantize(
                    self.key_states_cache[layer_idx]).view_as(reconstructed_key_states).to(dtype=dtype, device=device)

                reconstructed_value_states = self.predict_next_value_states(reconstructed_key_states).to(device)
                reconstructed_value_states += self.quantizer.dequantize(self.value_states_cache[layer_idx]).view_as(
                    reconstructed_value_states).to(dtype=dtype, device=device)
```

**Comparison.** At index zero reload the dense pair. At later indices compute the key prediction, decode the key slot, reshape to the prediction, convert to the empty input’s dtype/device and add **in place**. Only then construct the value input with that reconstructed key and the previous value, and apply the same in-place addition to the value prediction. The reader never needs the original targets. The residuals themselves are not predicted a second time.

### 40. Restore the attention layout without rotating the predictor history

**Main body.** §3.3, “Positional embeddings” (p. 6), assigns RoPE to attention keys and leaves values unrotated. The main body does not give a split-head routine or state-update sequence.

**Code**

[`aquakv/cache_utils.py:L281-L283` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L281-L283)

```python
def split_heads(key_states: torch.Tensor, head_dim: int) -> torch.Tensor:
    assert key_states.ndim == 3  # [batch, length, hidden_dim] -> [batch, num_heads, length, head_dim]
    return key_states.reshape(*key_states.shape[:2], -1, head_dim).transpose(1, 2)
```

[`aquakv/cache_utils.py:L259-L269` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L259-L269)

```python
            # apply rotary embedding again
            assert self.sin is not None and self.cos is not None and self.head_dim is not None
            result_key_without_rotary = split_heads(reconstructed_key_states, self.head_dim)
            result_key = apply_rotary_to_keys(
                result_key_without_rotary, cos=self.cos.to(device), sin=self.sin.to(device))
            result_value = split_heads(reconstructed_value_states, self.head_dim)

        self.next_layer_idx = layer_idx + 1
        self.previous_key_reconstruction = reconstructed_key_states
        self.previous_value_reconstruction = reconstructed_value_states
        return result_key, result_value
```

**Comparison.** The attention convention agrees. View each row as $h$ heads of width $a$ and transpose to $[B,h,T,a]$. Apply the saved positive-sine rotation only to the returned key. Advance the cursor and retain both flattened reconstructions in pre-rotation coordinates for the next prediction. Feeding the returned attention key to the next predictor would change its features.

### 41. Serve subsequent reads and report the total cached length

**Main body.** Figure 3 (p. 4) depicts residual-only storage per block. §3.3 (p. 6) describes one-layer materialization as sufficient. The main body does not give an API for sequence lengths or repeated reads.

**Code**

[`aquakv/cache_utils.py:L300-L312` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L300-L312)

```python
        for layer_idx in range(len(past_key_values)):
            super().update(*past_key_values[layer_idx], layer_idx=layer_idx,
                           cache_kwargs=dict(cache_position=cache_position))

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert key_states.numel() == value_states.numel() == 0
        return self.key_cache[layer_idx], self.value_cache[layer_idx]
```

[`aquakv/cache_utils.py:L182-L184` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L182-L184)

```python
    def get_seq_length(self, layer_idx: int = 0) -> int:
        assert layer_idx == 0
        return self.key_states_cache[0].shape[-2] if self.key_states_cache else 0
```

[`aquakv/cache_utils.py:L136-L138` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L136-L138)

```python
    def get_seq_length(self, *args, **kwargs) -> int:
        return self.buffer_cache.get_seq_length(*args, **kwargs) + sum(
            quantized_cache.get_seq_length(*args, **kwargs) for quantized_cache in self.quantized_caches)
```

[`aquakv/cache_utils.py:L50-L51` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L50-L51)

```python
    def get_seq_length(self, **kwargs) -> int:
        return self.prefix_cache.get_seq_length(**kwargs) + self.suffix_cache.get_seq_length(**kwargs)
```

**Comparison.** The two drivers retain a dense rotated key and a dense value for **every** layer of each finished chunk. Initialization passes chunk-local positions $0,\ldots,T-1$ to the dense cache after the actual rotation has already been applied. An empty read returns the indexed tensors directly. Subsequent calls skip prediction and inverse transforms for that chunk. Total length is prefix plus live suffix plus all completed lengths. The unfrozen chunk’s own length query requires layer zero and uses the time dimension of its dense seed. The returned history is ordered prefix, completed chunks from oldest to newest, then live suffix including the current input.

### 42. Identify the first query that can read a reconstruction

**Main body.** §3.3 (p. 6) states the recent-token policy. The main body gives no query index for a particular schedule.

**Code**

[`aquakv/cache_utils.py:L102-L107` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L102-L107)

```python
        combined_key_states = torch.cat(dequantized_key_chunks, dim=-2)
        combined_value_states = torch.cat(dequantized_value_chunks, dim=-2)

        if not self.compressing and key_buffer.shape[-2] >= self.buffer_size:
            self.compressing = True
            self.combined_buffer_kwargs = self.combine_buffer_kwargs()
```

[`aquakv/cache_utils.py:L117-L121` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L117-L121)

```python
        if self.compressing and layer_idx == self.num_layers - 1:  # compression done
            cache_to_save = self.latest_quantized_cache
            if self.save_dequantized_values:
                cache_to_save = FrozenCache(cache_to_save, config=self.config)
            self.quantized_caches.append(cache_to_save)
```

[`aquakv/cache_utils.py:L127-L128` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L127-L128)

```python
        self.next_layer_idx = layer_idx + 1
        return combined_key_states, combined_value_states
```

**Comparison.** The timing follows from the order of these operations. Count tokens from one with a new cache and a four-token prefix. For full calls of width $w$, the first call ending at or beyond $4+128$ closes the chunk at $e=w\lceil132/w\rceil$. That call returns the original buffer. If another token arrives, token $e+1$ is the first query to read that chunk’s reconstruction.

| New tokens per call | End of first closing call | Suffix rows encoded | First subsequent query |
|---|---:|---:|---:|
| 1, streaming from empty | 132 | 128 | 133 |
| 32, fixed-length driver | 160 | 156 | 161 |
| 8,192, full initial prefill | 8,192 | 8,188 | 8,193 |

At total length 128 in the middle row, only 124 suffix positions have arrived. A full additional call contributes 32. Each later closure starts with an empty recent buffer and a prefix that is already full. A shorter last call is tested on its actual length.

<a id="gaps"></a>

## Other paper choices and verification limits

### 43. Distinguish the published quantizer options from the selected backend

**Main body.** §§3.3 and 4.1 (pp. 5–7) also discuss Quanto with per-token axis 0 and group size 64, QuaRot with group size 1,024, and HIGGS with $d=4,n=256$. §4.2, Table 5 (p. 8), identifies grids $(8,256)$ and $(4,64)$.

**Code**

[`aquakv/quantizers.py:L100-L115` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L100-L115)

```python
    def __init__(self, nbits: int, q_group_size: int = 64, axis: int = 0):
        super().__init__()
        self.nbits, self.axis, self.q_group_size = nbits, axis, q_group_size
        if self.nbits not in [2, 4]:
            raise ValueError(f"`nbits` for `quanto` backend has to be one of [`2`, `4`] but got {self.nbits}")

        self.qtype = qint4 if self.nbits == 4 else qint2
        self.optimizer = MaxOptimizer()  # hardcode as it's the only one for per-channel quantization

    def quantize(self, tensor):
        scale, zeropoint = self.optimizer(tensor, self.qtype, self.axis, self.q_group_size)
        qtensor = quantize_weight(tensor, self.qtype, self.axis, scale, zeropoint, self.q_group_size)
        return qtensor

    def dequantize(self, qtensor):
        return qtensor.dequantize()
```

[`LongBench/custom_cache.py:L33-L41` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/custom_cache.py#L33-L41)

```python
    if quantizer_type == "higgs":
        quantizer = HiggsQuantizer(
            edenn_d=edenn_d, 
            edenn_n=edenn_n,
            **common_quantizer_kwargs
        )
    else:
        # for the future
        raise NotImplementedError
```

**Comparison.** The separate Quanto helper forwards the chosen 2- or 4-bit type, axis and group size to an external optimizer and passes both scale and zero point to its weight quantizer. No README command invokes it. No active QuaRot implementation was located. The Git tree supplies $(2,16),(2,64),(2,256),(4,256),(6,4096),(8,65536)$. The two Table 5 grids are absent. Generating a new table would not establish the centroids used in the paper. Only the two tables used by the traced example are embedded below.

### 44. Separate optional predictors and pruning from the dense fit

**Main body.** §4.1 (p. 7) also describes rank-256 reduced-rank regression, a two-layer MLP with doubled hidden width and layer normalization, four-bit GPTQ predictor weights and calibration on unquantized inputs. §4.4 (p. 9) describes a separate combination with H₂O. Train normally without pruning, select the retained 20% of tokens with the heavy-hitter oracle at inference, then compress those tokens.

**Code**

[`aquakv/linear_utils.py:L86-L92` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/linear_utils.py#L86-L92)

```python
def reduced_rank_regression(
        X: torch.Tensor, Y: torch.Tensor, rank: int, *,
        reg_rate: float = 0, svd_niter: Optional[int] = 100, fit_intercept: bool = True,
        compute_device: Optional[torch.device] = None,
        compute_dtype: torch.dtype = None,
        chunk_size: Optional[int] = None,
):
```

[`train_predictors.py:L42-L49` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/train_predictors.py#L42-L49)

```python
    weight, bias = fit_linear_regression(
        X_train, Y_train, reg_rate=args.percdamp, fit_intercept=True,
        compute_device=device, compute_dtype=torch.float32, chunk_size=args.chunk_size
    )
    predictor = nn.Linear(*weight.shape[::-1], dtype=X.dtype, device=device)
    with torch.no_grad():
        predictor.weight[...] = weight
        predictor.bias[...] = bias
```

[`aquakv/cache_utils.py:L89-L95` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/cache_utils.py#L89-L95)

```python
        empty = key_states[..., :0, :]
        key_buffer, value_buffer = self.buffer_cache.update(key_states, value_states, layer_idx, cache_kwargs)
        empty_kwargs = {k: (v[..., :0, :] if v.ndim > 1 else v[:0])
                        for k, v in cache_kwargs.items()} if cache_kwargs else cache_kwargs
        dequantized_key_chunks, dequantized_value_chunks = zip(
            *[cache.update(empty, empty, layer_idx, empty_kwargs) for cache in self.quantized_caches
              ] + [(key_buffer, value_buffer)])
```

**Comparison.** The reduced-rank helper exists, but the traced trainer calls the dense fit, applies no predictor weight quantizer and uses reconstructed histories. The cache appends every suffix token. Neither evaluator exposes the paper’s H₂O selection, and no matching pruning or QuaRot path was located in the released Python files. No invocation of the alternative predictor recipes was established for these commands. The main body does not give the missing implementation details.

### 45. Locate the boundary of the source verification

**Main body.** §4.4, “Inference time” (p. 9), mentions custom CUDA kernels. The main body does not give their arithmetic, the library revisions or the exact checkpoint snapshots.

**Code**

[`README.md:L7` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/README.md#L7)

```text
The current code version is designed for reproducing and prototyping. Efficient inference kernels are TBU.
```

[`requirements.txt:L1-L13` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/requirements.txt#L1-L13)

```text
torch==2.5.1
transformers==4.46.3
datasets==2.20.0
optimum==1.23.3
optimum-quanto==0.2.6
quanto==0.2.0
rouge==1.0.1
jieba==0.42.1
fuzzywuzzy==0.18.0
einops==0.8.0
wheel==0.45.1
flash_attn
tqdm
```

[`aquakv/quantizers.py:L6-L8` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/quantizers.py#L6-L8)

```python
from fast_hadamard_transform import hadamard_transform
from .edenn import get_grid, get_grid_norms_squared, pad_to_block, GRIDS
from optimum.quanto import MaxOptimizer, qint2, qint4, quantize_weight
```

**Comparison.** All source excerpts and both active grid files were readable at the pinned commit. The requirements pin PyTorch 2.5.1 and Transformers 4.46.3. The reference path imports an external Hadamard operator without a direct entry for it in this requirements file. The custom inference kernels described in §4.4 are not provided as an executable path here. The package implementations of Llama attention, cache concatenation, positional rotations and generation are outside this checkout. Exact dataset, tokenizer and checkpoint revisions and accelerator rounding remain unresolved.

**Verification scope.** Small CPU checks used selected Git definitions for the split, fit, codec and cache, with local PyTorch 2.8 and stand-ins for the external Hadamard transform, rotary helper and Transformers cache. The affine solution was checked against a direct regularized solve, sample indices against explicit nearest-point distances for both 1,024-coordinate codecs, and the three timings above against both frozen and unfrozen reads. These checks used synthetic tensors and three cache layers. The 32-token schedule used 1,024-coordinate Hadamard groups with padding. The one-token and 8,192-token schedules used groups of eight to isolate the timing logic. No pretrained model, external dataset, pinned GPU stack or complete generation run was executed.

<a id="grids"></a>

## Exact HIGGS tables for the example

These are binary tensor data, separate from the source excerpts. Each block encodes the complete raw storage member of the indicated Git object as Base64. Remove whitespace, Base64-decode, and check the SHA-256 of the decoded bytes. Interpret consecutive four-byte words as little-endian IEEE 754 binary32. Reshape in row-major order to `[n, 2]` with storage offset zero and strides `(2, 1)`. Keep the rows in their original order. No header, scaling or coordinate reordering is needed.

### Later-layer residuals · 16 rows

[`aquakv/grids/EDEN2-16.pt` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/grids/EDEN2-16.pt) · member `EDEN2-16/data/0` · 128 bytes  
SHA-256 `df6cae4951820d4a51518debbdc6838a12e0c0d071f6f32142dfb4fdc6650a34`

```base64
VVBmv9Jp0b8fEHa/YMvMPzzm8L9rxC0/Ldy5Pqq/+7+1cC6/YqoTv8EcOj80Yh4/igCsProm6z8zEu4/
0DEWPWQ2MD4kr3C/s0bhvy/aH7/UPWa/FTalPrvoVj/leJq+CgjEP36opT9OZZq6NmlnOcW2tj8dnJq/
2hslvtb1YD8=
```

### Direct first-layer keys and values · 256 rows

[`aquakv/grids/EDEN2-256.pt` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/aquakv/grids/EDEN2-256.pt) · member `EDEN2-256/data/0` · 2,048 bytes  
SHA-256 `3ef50bd3d6b9e3128d26fbc75dbfe84b3455ef09c3920ed38dc0e1c00e76f5c3`

```base64
DBggwDHbNz4QGi2/J+2iP/+65r+X5UI/PM0JvxqVJsC9bFc/Xi9cvwXKMz+GFlRAeuURP6UBJUCStlJA
TAMav51gDj9l3eK/r3oGwGCwqzx79es+XcZXPwU3uj84mB2/H3FNQP6ZtT4Br2M/0McYv4akXD8PMU3A
t2uRP6g/dL64EtU/JzJtvwoHvT9usZ8/Y42Gvwv3+D+cFsi/WSCnvq5PO76uoZU+wyJlvxjBsb8YFKi9
KC6qv3+P+b4bq70/JKfWvyztNMABvcC/EP/xP1Gx6j/ll4Y/QqCnPgVJhj9s8FLAwsAzv3Hj679KpJ2/
S4Vbvxit2b8Lco+/rJQlP6qyIr7N6+a/b51avyGDED9pqLW/rRQev1s6ij/TwOQ/jO2VPx1MQD9+XwpA
Yu9NP//Osj+cM5+/k+dzvgr1XD0BeBNASCWiv5IUtj94kBE/xPDAPrilNr+ulgJAO0bRPimSQz9ygpG/
O3m5Pj3Mvb9E9dE+DeC4Posay7+VIc+/1bkRwCdLm79pHGs/e0WwvmvMx763FF8+WLlHQOdlpz9DMcs/
wknTv+4B3L+VTx293lcwv18ZV780U0y/aU2Ov31lGsC/xas/U0Epvwh2fj9Qfam+egkrvlUvGsA86xTA
AZzUP5Q4CsCn3nM8RAvHPv0K8zx1d/A/HxaXP53BLEDsH+k/zpMYv46O5b659FRAZy2+viFjCcDeH46/
NgkdwC8/yL7bwyo/zRLzPpIVmb/IzVa8vZwhwKVaBcBiBdq/XsuNv1ZFAL6b3tO+wIWXP/ch/b9OGNg/
dmzUv6vhCMBn0AQ9cBQnP++saT+tJRw/TALFvgny3T7HkIw+5uyNvszB1D2EABJAhtVrvDlWS8BxwKS/
amxlv5p0Ej/Y7Wu/9teOPxjQQr+rDRxAPhgTwKmOlr7qIXq/VCxvvyjFjT+7UMa/FctFQN7jJkCARwNA
Bwhtv38ftD/W7TK+dl0KP4R4Zb+OvVM/m+QlP2mmgT+pFHs/qCh8vQXjLL6Es4c/+oAVP4rqmTvqP6++
5Aafv4INIECOqbs+bKY0vqItrT8lT1w9i000QPyanr9QrRZAKGQhPzMlK7+j+uA/Z4IsP3cV4z6tnBk/
RR60vazA671ht9M/8w2uPmQnLL1emgm/DnzZvtMtSr8aHYk9BpyZP40OUMBRH5M+iJHOvyAk/T4rEa4/
KLmFPoq8E0BPUqw/D1ybv6F09r9iVvq+5SToP7iFP74eNbK+TM+JP9MGiL/HIe4+k24IQMDDBb66+0e/
aMCDPQgYxb96MJS+bTYUv8iwG78IFPg+dKssQMuZPb5UzQI+Yd44v0q9Xj/YarM++TBiPmKQ/T6DZiXA
O9JMvxhbLD8q1re/harDv4JXhT/vpY+/QoIgv/Cmeb8qBGC/v8MowD0dMT8gQxQ+bPorvbEOyL/R7bc/
xG/HPrKDCsBE5yy+lzNMP2TyR8Ax1aA/+i4vP9Ax176Znvc/dKz3P1OgRzz66gbAJ5Eiv9FiPD+eWVa/
KxcfvyEuqD06f3K/Lrs7QGFyv7+1urA//E6Vvsi2ij0st20/N9+YvxVWzD8r3dE/KU2lvmsHsr8Wb6m9
iH3oPxv/o7/Vyko/50QHwEnwFD/A2aE/2PT2Pw5bdL6SQmM/M1KYPw+SvD+SvGQ/wIQ2wOsgxr/wx3k+
G/dBP9ZQBj+C0ybA7k+TPyEltD/7VIe+Ig8EQBQaxz8YaBe70lAFQEh83L8r4Aq/TvyIv025aj8HQ2U/
m+VPv2OXLECBIZm+8fnDv0iznT8dM8e/lj3uP9VFsj2BpWI+6ZLnv5d34b7Me8W+nFTxvzOamD8MVw9A
C06aO/7akT8eKOo+/gXBv1vkST4TkvA+8mbFP6vxoL+sPbi+m+rev18hGr8aoIk/GaBCPr16D0DmRu2+
jNm4Pk3YnL3B06e/4zDdPhHPHT8dRns+m5z2vxW3pr7XRxa/MXhAvm8Zhr+jTLw+sG6dvy0nnz/b9D0+
ZP9oPiPRkrw8SgE+3T2VP5mJAL/dLBm/C8Ozv618QD8avCa+4Ph9P5UlrL9EdE+/1OacPjIZMj+bEOk/
eh0ywCV1a77MkbG+3kwfQG/+uL9bX5y/jvwLwO+BZD+TYNo/tQQ2wMBSjj+Zgh/AgkwlwKM6BkAKTEw9
oc6XvmwVBMAb6Ei/wVLQvgXhaT9jP3u/z2XGvskbtr+s1Ts/J+6cPl4BqD8nqZs/L2/7v4Sym7/nlxU+
hGUTwC5MwL4+XWw/3swLQNLAS77hb9M/ReE2v8yNyb6K00e/d2QGwK7NZj+WSdq/FaXTPQFJwz8BTPC/
Rb8UQJsb9j9ToC9AaXIZv6iYdT4GwKw/g6Bpv0xkYL9SA0zAyhyav30rwr8OjbY/4ZwJQPdcuz+mNNU/
SIdQPvpk/773/gQ/hnR2vnxLjr+/eZS/XV1ZvwEkLL6FU6M+L9R2v4QEEb9aXRi/5kDRv5nsab+3huE+
4/fxvrB0CcDS5/I+k9jqP5EduT/BwJY/J3CIP1X3dL9tdcI97lTrv+4Rlz6UyvW+RAd0PHsHBr/nZuK/
PrQEQF3tYb/XzChAIndYP5XSJkCU60i/HieYv2/cbj+z+8I+onoIPqxOLz9yCD0/FcahP9iD77v3Tzs+
nKKcv1p7UD+fs78/SD0oP/Wl9z4p/DK/upwJQKxnTz9yB9E9w5KzvZXeir/0hji/dNQVPRttpD463+Y/
qJlIv7Ts1z8=
```

<a id="templates"></a>

## Generation caller configuration

These configuration excerpts supply the inputs for the generation steps above. The same dataset name selects the template and the maximum continuation length. Only the rows used by the README command appear here. They are literal fragments of the two JSON objects.

### Input templates

[`LongBench/config/dataset2prompt.json:L2-L4` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2prompt.json#L2-L4)

```json
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
```

[`LongBench/config/dataset2prompt.json:L6-L8` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2prompt.json#L6-L8)

```json
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
```

[`LongBench/config/dataset2prompt.json:L10-L12` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2prompt.json#L10-L12)

```json
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
```

[`LongBench/config/dataset2prompt.json:L14-L16` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2prompt.json#L14-L16)

```json
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
```

[`LongBench/config/dataset2prompt.json:L18-L19` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2prompt.json#L18-L19)

```json
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
```

### Maximum new tokens

[`LongBench/config/dataset2maxlen.json:L2-L4` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2maxlen.json#L2-L4)

```json
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
```

[`LongBench/config/dataset2maxlen.json:L6-L8` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2maxlen.json#L6-L8)

```json
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
```

[`LongBench/config/dataset2maxlen.json:L10-L12` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2maxlen.json#L10-L12)

```json
    "gov_report": 512,
    "qmsum": 512,
    "multi_news": 512,
```

[`LongBench/config/dataset2maxlen.json:L14-L16` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2maxlen.json#L14-L16)

```json
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
```

[`LongBench/config/dataset2maxlen.json:L18-L19` · `e744183f2f3a`](https://github.com/goodevening13/aquakv/blob/e744183f2f3a4a90381f20a6975456871fd1ae29/LongBench/config/dataset2maxlen.json#L18-L19)

```json
    "passage_count": 32,
    "passage_retrieval_en": 32,
```
