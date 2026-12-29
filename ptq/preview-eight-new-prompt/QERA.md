# QERA · Low-rank reconstruction of quantization error

Cheng Zhang, Jeffrey T. H. Wong, Can Xiao, George A. Constantinides and Yiren Zhao. *QERA: an Analytical Framework for Quantization Error Reconstruction*, ICLR 2025. [Conference paper LB5cKhgOTu](https://openreview.net/pdf?id=LB5cKhgOTu) · [Main-body equations in the authors’ v2 text](https://arxiv.org/html/2410.06040v2#S3) · [ChengZhang-98/QERA at local HEAD](https://github.com/ChengZhang-98/QERA/tree/bd7fc86a2e44d41f95b9b0421f27f5624dd37064) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`.

**Objective.** Given a pretrained layer, a weight quantizer, calibration inputs and rank budget $k$, choose two factors that correct the decoded layer’s output. QERA takes a truncated SVD **after scaling the weight error by the layer’s input statistics**. It removes that scale from the left factor and adds the resulting low-rank path to the decoded projection at inference.

| Route | What changes |
|---|---|
| [Preparation](#preparation) | Resolve the command, choose fresh or saved factors, load the original model. |
| [Calibration](#calibration) | Measure one statistic per distinct projection input. The script uses diagonal RMS. The exact branch retains all pairwise products. |
| [Weight decoding](#weight-decoding) | Group original weight rows and emulate MXINT rounding. |
| [Factor fitting](#factor-fitting) | Scale the signed residual, truncate, solve and name the factors. |
| [Inference and storage](#inference-and-storage) | Rebuild the BF16 model, attach the factors, apply both paths, then save the fitted tensors. |
| [Adapter initialization](#adapter-initialization) | A separate use of the same solution in the paper’s quantized fine-tuning setup. It ends at initialization. |
| [Verification and gaps](#verification-and-gaps) | Distinguish inspected code and local tensor checks from external dependencies. |

**Notation.** As in §3.1, one token is a row $x\in\mathbb R^{1\times m}$, $W\in\mathbb R^{m\times n}$, and $y=xW$. Write $\widetilde W$ for the decoded base, $E=W-\widetilde W$, $A\in\mathbb R^{m\times k}$ and $B\in\mathbb R^{k\times n}$. A PyTorch linear layer stores $W^\top$ with shape $[n,m]$. $X$ stacks the $N$ token rows seen by **one** projection. $S$ denotes its input scale, while `S` returned by `torch.linalg.svd` is a vector of singular values. The two are distinct.

The main-body references below use the numbered equations and accompanying prose. Sections 3.1–3.3 give no numbered QERA pseudocode. Appendix-only settings supply no part of the paper account. Each source block is a contiguous range from the pinned Git object, including its indentation. The PTQ trace follows `experiments/ptq/quantize_and_eval.sh` on the standard Llama model path. Conditional branches are marked where they enter.

## Preparation

### 01 · Fix the output objective and the rank budget

**Main body** §3.1, Eqs. (5), (8)–(9). For a fixed decoded map, choose $C_k=AB$ of rank at most $k$ to minimize the expected squared difference on the **same input**.

$$
\widetilde y=x(\widetilde W+C_k),\qquad
\min_{\operatorname{rank}C_k\le k}\ \mathbb E_x\|x(\widetilde W+C_k)-xW\|_2^2 .
$$

Eqs. (6)–(7) solve a different problem by truncating the raw residual in weight space. §3.2, after Eq. (20), leaves quantization and dequantization free. In §4.3, Tables 3–4 associate the 4.25-bit setting with rank 32. Table 3 also pairs 3.25 bits with rank 64.

**Code**

[`experiments/configs/w-only-uniform-rank.yaml` · L45-L57](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/configs/w-only-uniform-rank.yaml#L45-L57) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```yaml
  default-1:
    rank: 32
    name: qera
    is_ptq: true
    x_quantizer:
      name: bypass
    w_quantizer:
      name: mxint
      width: 4
      block_size: 32
      block_axis: -1
    b_quantizer:
      name: bypass
```

[`src/qera/approximate.py` · L124-L135](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L124-L135) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    weight = layer.weight

    weight_q = w_quantizer(weight).to(weight.device)
    scale = scale.to(weight.dtype).to(weight.device)
    if scale.ndim == 1:
        assert (
            scale.shape[0] == weight.shape[1]
        ), "Scale must have the same number of elements as the weight"
        scaled_q_error_T = torch.diag(scale) @ (weight - weight_q).transpose(0, 1)
    elif scale.ndim == 2:
        assert scale.shape[0] == scale.shape[1], "Scale must be a square matrix"
        scaled_q_error_T = scale @ (weight - weight_q).transpose(0, 1)
```

[`src/qera/quantize/quantized_layers/linear.py` · L81-L85](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_layers/linear.py#L81-L85) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
                out = F.linear(x, self.weight, self.bias)
                if self.A is not None and self.B is not None:
                    xA = self.A_out_quantizer(torch.matmul(x, self.A))
                    xAB = self.B_out_quantizer(torch.matmul(xA, self.B))
                    return out + xAB
```

The active configuration fixes the weight grid and rank before any SVD. The fitter scales the transposed residual on its input side. At inference the same `x` enters the base and both correction multiplies. The optional unchanged bias cancels in the objective.

**Comparison** Matches Eq. (5) algebraically and implements the solution to Eq. (9) through a weighted factorization. The rank stays fixed per projection. No gradient step, alternating weight update or search over ranks occurs.

### 02 · Resolve the executable command

**Main body** §4.1 names TinyLlama and uses both Theorem 1 and Theorem 2 for PTQ. The main body specifies no shell command, checkpoint revision or configuration precedence.

**Code**

[`experiments/ptq/quantize_and_eval.sh` · L10-L30](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/ptq/quantize_and_eval.sh#L10-L30) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
cd ../../
check_rval "cd to project root"

scaling_mode="diag"
model_name=TinyLlama/TinyLlama_v1.1 # change to other checkpoints like meta-llama/Llama-3.1-8B
model_name_esc=$(echo $model_name | sed 's/\//-/g')

if [[ $scaling_mode == "w-only" ]]; then
    other_args="--disable-qera"
else
    other_args="--qera-scaling-mode $scaling_mode"
fi

python ptq_pipeline.py experiments/configs/w-only-uniform-rank.yaml \
    --model-name $model_name \
    --perplexity-eval-batch-size 2 \
    --disable-perplexity-eval --lm-eval-num-fewshot 0 --lm-eval-batch-size auto \
    --max-position-embeddings 2048 \
    $other_args \
    --output-dir ./checkpoints/ptq/${scaling_mode}/${model_name_esc} \
    --num-calibration-samples 128
```

[`ptq_pipeline.py` · L4-L12](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/ptq_pipeline.py#L4-L12) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
sys.path.append(Path(__file__).parents[0].joinpath("src").as_posix())


from qera.ptq_pipeline import pipeline_qera
from qera.logging import set_logging_verbosity

if __name__ == "__main__":
    set_logging_verbosity("info")
    pipeline_qera()
```

[`src/qera/ptq_pipeline.py` · L200-L211](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L200-L211) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    args = parser.parse_args()
    args = vars(args)

    with open(args["config"], "r") as f:
        config = yaml.safe_load(f)

    override_args = {}
    args.pop("config")
    for entry, value in args.items():
        if value is not None:
            config[entry] = value
            override_args[entry] = value
```

From `experiments/ptq`, the shell changes to the repository root. It passes `--qera-scaling-mode diag`. Only `w-only` would disable the correction. The root Python file calls `pipeline_qera`, which overwrites YAML entries only for non-null arguments. The output directory becomes `./checkpoints/ptq/diag/TinyLlama-TinyLlama_v1.1`.

**Comparison** The supplied command selects Theorem 2. Theorem 1 requires a mode change. Nothing here identifies the precise command used for every model in the paper.

### 03 · Resolve calibration, precision and alternate settings

**Main body** §3.1, after Eq. (9), permits an empirical mean. §4.3, Fig. 3, varies sample count. The main body does not fix this script’s batch size, number of workers, dtypes, quantizer layout or square-root implementation. §4.1 refers detailed settings to an appendix.

**Code**

[`experiments/configs/w-only-uniform-rank.yaml` · L1-L31](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/configs/w-only-uniform-rank.yaml#L1-L31) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```yaml
model_name: TinyLlama/TinyLlama_v1.1
# Note that the dtype for statistic profiling is hard-coded float32,
# since the SVD of float16 is not supported by pytorch
qera_dtype: float32 # the precision for computing A, and B. Note that scale is always computed in float64
eval_dtype: bfloat16 # the precision for evaluation
device_map: auto-balanced
num_workers: 8
output_dir: null
disable_perplexity_eval: false
disable_lm_eval: false
overwrite_output_dir: null

# calibration & perplexity
AB_dict: null
calibration_set: "slim_pajama_6b"
num_calibration_samples: 256
perplexity_eval_batch_size: 4
perplexity_eval_set: "wikitext2"
perplexity_max_seq_length: 2048
# lm-eval-harness
lm_eval_tasks: ["qera_benchmark_classic", "qera_benchmark_hard"]
lm_eval_batch_size: 4
lm_eval_num_fewshot: 0
max_position_embeddings: null

# QERA
disable_qera: false # if true, quantization only without A & B
qera_scaling_mode: diag # "rxx" or "diagonal"
qera_sqrtm_implementation: blocked # "blocked" or "iterative"
qera_sqrtm_num_iters: 100
qera_scaling_mode_map: null
```

[`README.md` · L38-L39](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/README.md#L38-L39) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```markdown
    - `diag`: QERA-approx in our paper.
    - `exact`: QERA-exact in our paper.
```

[`src/qera/ptq_pipeline.py` · L147-L168](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L147-L168) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    parser.add_argument(
        "--qera-scaling-mode",
        dest="qera_scaling_mode",
        type=str,
        help="QERA scaling mode, one of ['diagonal', 'diag', 'rxx', 'identity', 'lqer'].",
        default=None,
        choices=[
            "diagonal",
            "diag",
            "rxx",
            "identity",
            "lqer",
        ],  # "diag" is alias of "diagonal"
    )
    parser.add_argument(
        "--qera-sqrtm-implementation",
        dest="qera_sqrtm_implementation",
        type=str,
        help="QERA sqrtm implementation, one of ['blocked', 'iterative'].",
        default=None,
        choices=["blocked", "iterative"],
    )
```

[`src/qera/ptq_pipeline.py` · L216-L229](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L216-L229) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    model_name = config["model_name"]
    qera_dtype = getattr(torch, config["qera_dtype"])
    eval_dtype = getattr(torch, config["eval_dtype"])
    device_map = config["device_map"]
    num_workers = config["num_workers"]
    output_dir = (
        Path(config["output_dir"]) if config["output_dir"] is not None else None
    )
    AB_dict = config["AB_dict"]
    calibration_set = config["calibration_set"]
    num_calibration_samples = config["num_calibration_samples"]
    perplexity_evaluation_set = config["perplexity_eval_set"]
    perplexity_eval_batch_size = config["perplexity_eval_batch_size"]
    perplexity_max_seq_length = config["perplexity_max_seq_length"]
```

[`src/qera/ptq_pipeline.py` · L235-L245](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L235-L245) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    max_position_embeddings = config["max_position_embeddings"]

    disable_qera = config["disable_qera"]
    qera_scaling_mode = config["qera_scaling_mode"]
    qera_sqrtm_implementation = config["qera_sqrtm_implementation"]
    qera_sqrtm_num_iters = config["qera_sqrtm_num_iters"]
    qera_config = config["qera_config"]
    disable_perplexity_eval = config["disable_perplexity_eval"]
    disable_lm_eval = config["disable_lm_eval"]
    qera_scaling_mode_map = config["qera_scaling_mode_map"]
    overwrite_output_dir = config["overwrite_output_dir"]
```

[`experiments/configs/w-only-uniform-rank-3bit.yaml` · L18-L30](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/configs/w-only-uniform-rank-3bit.yaml#L18-L30) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```yaml
perplexity_eval_set: "wikitext2"
perplexity_max_seq_length: 2048
# lm-eval-harness
lm_eval_tasks: ["qera_benchmark_classic", "qera_benchmark_hard"]
lm_eval_batch_size: "auto"
lm_eval_num_fewshot: 0

# QERA
disable_qera: false # if true, quantization only without A & B
qera_scaling_mode: diag # "rxx" or "diagonal"
qera_sqrtm_implementation: blocked # "blocked" or "iterative"
qera_sqrtm_num_iters: 100
qera_scaling_mode_map: null
```

[`experiments/configs/w-only-uniform-rank-3bit.yaml` · L44-L56](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/configs/w-only-uniform-rank-3bit.yaml#L44-L56) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```yaml
  default-1:
    rank: 64
    name: qera
    is_ptq: true
    x_quantizer:
      name: bypass
    w_quantizer:
      name: mxint
      width: 3
      block_size: 32
      block_axis: -1
    b_quantizer:
      name: bypass
```

The command overrides 256 sequences and batches of four with **128 sequences in batches of two**. The block length remains 2,048. The separate positional limit also becomes 2,048. Calibration and factor fitting use FP32, evaluation uses BF16. Disabling the later standalone evaluation leaves calibration enabled. The parser accepts `diag` or `diagonal` and spells the full-matrix option `rxx`. The README’s `exact` spelling would be rejected by this parser. The separate 3-bit file changes width to 3 and rank to 64, retaining 32 entries per group. It omits `max_position_embeddings`, which the pipeline reads unconditionally. The script’s override supplies that key if the config path is switched.

**Comparison** The two width/rank choices are consistent with the table settings. The default script runs only the 4-bit case. The effective arithmetic follows the executable dtype choices and the hooks below, including where they disagree with a YAML comment.

### 04 · Select a fresh fit or a saved factor dictionary

**Main body** §3.2, Eq. (20), and §3.3, Eq. (22), define a correction for a particular base and input statistic. The main body gives no checkpoint selection or reuse rule.

**Code**

[`src/qera/ptq_pipeline.py` · L80-L82](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L80-L82) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    parser.add_argument(
        "--AB-dict", dest="AB_dict", type=str, help="AB dict", default=None
    )
```

[`src/qera/ptq_pipeline.py` · L247-L266](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L247-L266) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    # check output directory
    if overwrite_output_dir:
        logger.warning("⚠️ Overwriting output directory")
        AB_dict_in_output_dir = output_dir / "AB_dict.pt"
        if AB_dict_in_output_dir.is_file():
            if AB_dict is not None:
                if Path(AB_dict) != AB_dict_in_output_dir:
                    logger.warning(
                        f"⚠️ AB_dict is specified but not the same as the one in the output directory: {AB_dict_in_output_dir}. Use the specified {AB_dict}"
                    )
            else:
                AB_dict = AB_dict_in_output_dir
                logger.warning(f"🔊 Using AB_dict in the output directory: {AB_dict}")
    else:
        if (
            output_dir is not None
            and output_dir.is_dir()
            and len(list(output_dir.iterdir())) > 0
        ):
            raise ValueError(f"Output directory {output_dir} is not empty")
```

[`src/qera/ptq_pipeline.py` · L306](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L306) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if not disable_qera and AB_dict is None:
```

[`src/qera/ptq_pipeline.py` · L370-L377](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L370-L377) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if not disable_qera:
        layers_to_approximate = find_layers_to_approximate(model)
        if AB_dict is None:
            logger.info("🚀 QERA is enabled. Computing A & B...")
            AB_dict, mse_df = compute_AB_and_approximation_error(
                model, layers_to_approximate, scale_dict, qera_config, False
            )
            del scale_dict
```

[`src/qera/ptq_pipeline.py` · L383-L390](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L383-L390) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        else:
            logger.info(
                "🚀 QERA is enabled and AB_dict is specified. Attaching A & B..."
            )
            AB_dict = torch.load(AB_dict)
            mse_df = None
    else:
        logger.warning("⚠️ QERA is disabled, skipping layer approximation")
```

With `AB_dict: null`, QERA enabled and an empty or new destination, run the calibration and factor-fitting sections. A nonempty destination raises by default. With overwrite enabled the code can pick up the destination’s `AB_dict.pt` unless an explicit path takes priority. A supplied dictionary skips hooks and fitting. The pipeline still loads the first model, derives the target names and loads tensors with `torch.load` before rebuilding for inference. Disabling QERA skips both fitting and attachment.

**Comparison** Release-only behavior. A reused tensor file can silently pair an old correction with a different base, grid or calibration setup. No compatibility check against the fit configuration occurs here.

### 05 · Load and place the original network

**Main body** §3.1, Eq. (9), and §3.2, Eq. (11), take statistics of the linear layer’s input. The main body leaves the model-loading order, prefix precision, attention backend and device placement unspecified.

**Code**

[`requirements.txt` · L1-L7](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/requirements.txt#L1-L7) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```text
torch==2.3.0
transformers==4.44.2
colorlog
wandb
modin[ray]
accelerate
datasets
```

[`requirements.txt` · L12](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/requirements.txt#L12) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```text
nvitop
```

[`src/qera/ptq_pipeline.py` · L285-L304](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L285-L304) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    # Load model and tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    other_model_kwargs = {}
    if max_position_embeddings is not None:
        other_model_kwargs["max_position_embeddings"] = max_position_embeddings
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=qera_dtype,
        _attn_implementation="eager",
        **other_model_kwargs,
    )
    model.eval()
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    device_map_ = create_device_map(model, device_map=device_map)
    logger.info(f"Device map: {device_map_}")
    model = dispatch_model(model, device_map_)
    data_collator = transformers.DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )
```

[`src/qera/utils.py` · L80-L109](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/utils.py#L80-L109) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def create_device_map(model, device_map) -> dict[str, int]:
    if device_map == "auto":
        device_map = infer_auto_device_map(
            model,
            no_split_module_classes=model._no_split_modules,
        )
    elif device_map == "auto-balanced":
        max_memory = {
            i: torch.cuda.mem_get_info(i)[0] // 2
            for i in range(torch.cuda.device_count())
        }
        device_map = infer_auto_device_map(
            model,
            no_split_module_classes=model._no_split_modules,
            max_memory=max_memory,
        )
        n_devices = torch.cuda.device_count()
        n_decoder_layers = model.config.num_hidden_layers
        n_layers_per_device = n_decoder_layers // n_devices
        balanced_device_map = {}
        current_device = 0
        current_decoder_idx = 0

        for layer_name in device_map:
            if ".layers." in layer_name:
                if (current_decoder_idx + 1) % n_layers_per_device == 0:
                    current_device += 1
                current_decoder_idx += 1
            balanced_device_map[layer_name] = min(current_device, n_devices - 1)
        device_map = balanced_device_map
```

Load tokenizer and model under the same identifier. Set eager attention, pass the positional override, switch to evaluation mode, tie weights if supported and dispatch. Under `auto-balanced`, first infer a map with half of each GPU’s free memory. Iterate over its keys, increasing the device **before** assigning each layer at a multiple of the integer layers-per-device count, and cap at the last device. The code needs visible CUDA devices. With more devices than layers its modulo divisor can also become zero.

**Comparison** The release chooses the original FP32-loaded prefix for every statistic in one pass through the calibration batches. No decoder is replaced between profiling two layers. Later inference can present different inputs to downstream projections.

## Calibration

### 06 · Identify distinct inputs and register hooks

**Main body** §3.2, Eq. (11), and §3.3, Eq. (23), associate the statistic with $x$. Two projections receiving the same $x$ therefore have the same scale. §5, Fig. 5, identifies a shared K/Q/V input. The main body does not enumerate hook sites or specify the sharing implementation.

**Code**

[`src/qera/ptq_pipeline.py` · L310-L317](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L310-L317) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        layers_to_register_and_share = find_layers_to_register_scale_hook(model)
        profiler_factory = register_scale_hooks(
            model,
            layers_to_register_and_share=layers_to_register_and_share,
            mode=qera_scaling_mode,
            torch_dtype=qera_dtype,
            mode_map=qera_scaling_mode_map,
        )
```

[`src/qera/models/__init__.py` · L32-L36](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/__init__.py#L32-L36) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from .llama_decoder import (
    quantize_llama_model,
    find_layers_to_approximate_llama,
    find_layers_to_register_scale_hook_llama,
)
```

[`src/qera/models/__init__.py` · L115-L117](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/__init__.py#L115-L117) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def find_layers_to_register_scale_hook(model):
    if isinstance(model, (LlamaForCausalLM, LlamaForSequenceClassification)):
        return find_layers_to_register_scale_hook_llama(model)
```

[`src/qera/utils.py` · L42-L47](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/utils.py#L42-L47) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_layer_name(module, layer):
    # get the name of the op relative to the module
    for name, m in module.named_modules():
        if m is layer:
            return name
    raise ValueError(f"Cannot find op {layer} in module {module}")
```

[`src/qera/models/llama_decoder.py` · L381-L407](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L381-L407) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    assert model.config._attn_implementation == "eager"
    layers_to_register = []

    for decoder_layer in model.model.layers:
        k_name = get_layer_name(model, decoder_layer.self_attn.k_proj)
        q_name = get_layer_name(model, decoder_layer.self_attn.q_proj)
        v_name = get_layer_name(model, decoder_layer.self_attn.v_proj)
        layers_to_register.append(
            dict(target_layer=k_name, layers_sharing_scale=[q_name, v_name]),
        )
        o_name = get_layer_name(model, decoder_layer.self_attn.o_proj)
        layers_to_register.append(
            dict(target_layer=o_name, layers_sharing_scale=[]),
        )

        gate_name = get_layer_name(model, decoder_layer.mlp.gate_proj)
        up_name = get_layer_name(model, decoder_layer.mlp.up_proj)
        layers_to_register.append(
            dict(target_layer=gate_name, layers_sharing_scale=[up_name]),
        )

        down_name = get_layer_name(model, decoder_layer.mlp.down_proj)
        layers_to_register.append(
            dict(target_layer=down_name, layers_sharing_scale=[]),
        )

    return layers_to_register
```

[`src/qera/statistic_profiler/scale.py` · L438-L442](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L438-L442) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if mode in ["diagonal", "diag", "rxx", "identity", "lqer"]:
        if mode in ["diagonal", "diag"]:
            hook_factory = ScaleHookFactoryDiagonal(torch_dtype)
        elif mode == "rxx":
            hook_factory = ScaleHookFactoryRxx(torch_dtype)
```

[`src/qera/statistic_profiler/scale.py` · L450-L454](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L450-L454) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        for target_and_share in layers_to_register_and_share:
            target_layer_name = target_and_share["target_layer"]
            target_layer = get_layer_by_name(model, target_layer_name)
            handle = target_layer.register_forward_hook(hook_factory.get_scale_hook(target_layer_name))
            hook_factory.handles.append(handle)
```

For each eager Llama block, hook the key projection for key, query and value. Hook the gate projection for gate and up. Hook the attention output and MLP down projections separately. In particular, the down input is the gated product, and the attention output projection sees the concatenated heads. The factory installs forward hooks that read the first positional input. Four distinct statistics serve seven projections.

**Comparison** Sharing is exact for identical input rows. Every projection still has its own weight residual and its own pair of factors. Only one member of each group contributes to its count.

### 07 · Select raw records before tokenization

**Main body** §3.1, after Eq. (9), suggests taking a calibration sample from data such as a pretraining corpus. No main-body equation or algorithm specifies a PTQ split, corpus revision, sampling order or oversampling factor.

**Code**

[`src/qera/ptq_pipeline.py` · L324-L331](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L324-L331) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        calibration_datamodule = get_data_module(
            name=calibration_set,
            tokenizer=tokenizer,
            padding="max_length",
            max_length=perplexity_max_seq_length,
            num_raw_samples=20 * num_calibration_samples,
            num_workers=num_workers,
        )
```

[`src/qera/datasets/__init__.py` · L21-L22](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/__init__.py#L21-L22) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif name == "slim_pajama_6b":
        return get_raw_data_module_slim_pajama_6b()
```

[`src/qera/datasets/__init__.py` · L88-L105](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/__init__.py#L88-L105) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    raw_data_module = get_raw_data_module(name)
    if num_raw_samples is not None:
        raw_data_module = hf_datasets.DatasetDict(
            **{
                split: raw_data_module[split].select(range(min(num_raw_samples, len(raw_data_module[split]))))
                for split in raw_data_module.keys()
            }
        )
    data_module = preprocess_data_module(
        raw_data_module,
        name,
        tokenizer=tokenizer,
        padding=padding,
        max_length=max_length,
        num_proc=num_workers,
        args=args,
    )
    return data_module
```

[`src/qera/datasets/__init__.py` · L56-L62](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/__init__.py#L56-L62) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        case "slim_pajama_6b":
            return preprocess_data_module_slim_pajama_6b(
                raw_dataset_dict,
                tokenizer=tokenizer,
                max_length=max_length,
                num_proc=num_proc,
            )
```

[`src/qera/datasets/slim_pajama.py` · L10-L11](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama.py#L10-L11) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    dataset_dict = hf_datasets.load_dataset("DKYoon/SlimPajama-6B")
    return dataset_dict
```

Resolve `slim_pajama_6b` to `DKYoon/SlimPajama-6B`. Take the first $\min(20\cdot128,\text{split length})$ records independently from each split, then preprocess. Only the train split enters the loader. The dispatcher passes the maximum length and process count to this preprocessor. It drops the requested `padding` argument.

**Comparison** The prefix of up to 2,560 raw records per split is a code choice. The later 128-sample limit counts processed sequences, so stopping at 128 raw documents would change the token stream.

### 08 · Construct token blocks and batches

**Main body** §3.1, Eq. (9), does not prescribe token boundaries, separators, a remainder policy, padding or collator behavior.

**Code**

[`src/qera/datasets/slim_pajama.py` · L20-L32](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama.py#L20-L32) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if tokenizer.pad_token in ["<unk>", None]:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        return tokenizer(["\n\n".join(examples["text"])])

    encodings = raw_data_module.map(
        tokenize_function,
        batched=True,
        remove_columns=raw_data_module["train"].column_names,
        desc="Running tokenizer on dataset",
        num_proc=num_proc,
    )
```

[`src/qera/datasets/slim_pajama.py` · L34-L39](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama.py#L34-L39) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def group_texts(examples):
        # Concatenate all texts.
        # >>> sum([[1,2,3],[4,5,6]],[])
        # [1, 2, 3, 4, 5, 6]
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
```

[`src/qera/datasets/slim_pajama.py` · L42-L59](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama.py#L42-L59) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        if total_length >= max_length:
            total_length = (total_length // max_length) * max_length
        # Split by chunks of block_size.
        result = {
            k: [t[i : i + max_length] for i in range(0, total_length, max_length)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    preprocessed = encodings.map(
        group_texts,
        batched=True,
        num_proc=num_proc,
        desc="Grouping texts",
    )

    return preprocessed
```

[`src/qera/ptq_pipeline.py` · L333-L339](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L333-L339) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        calibration_dataloader = DataLoader(
            calibration_datamodule["train"],
            batch_size=perplexity_eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=data_collator,
        )
```

Change a missing or literal `<unk>` pad token to EOS. Within each first-pass map batch, join texts with two newlines and tokenize the resulting single string with tokenizer defaults. In each second-pass batch, concatenate the lists for each key, use the first key’s length, and slice the keys in parallel. If at least one full 2,048-token block exists, drop the tail. A nonempty batch shorter than one block survives as one short example. Copy input IDs to labels. Use eight processes for the maps and eight loader workers, the non-MLM collator from step 05, batch size two and no shuffle.

**Comparison** These boundaries are release choices. Tokenizing each document separately or joining the entire corpus in one call can change special tokens and group boundaries. The two map calls rely on library defaults for their batch sizes.

### 09 · Forward the calibration batches

**Main body** §3.1, Eqs. (8)–(9), replace the expectation by a sample mean. §3.2, Eq. (11), depends only on the inputs to each layer. The main body gives no batching or masking rule for the estimator.

**Code**

[`src/qera/ptq_pipeline.py` · L343-L354](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L343-L354) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        profile_outputs = evaluate_perplexity(
            model=model,
            eval_dataloader=calibration_dataloader,
            num_samples=(
                num_calibration_samples
                if qera_scaling_mode != "identity"
                else perplexity_eval_batch_size
            ),
            progress_bar=True,
            input_device=None,
            description="Calibrating",
        )
```

[`src/qera/evaluate/evaluate_lm.py` · L20-L38](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/evaluate/evaluate_lm.py#L20-L38) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if num_samples is not None:
        if not num_samples >= eval_dataloader.batch_size:
            txt = f"num_samples {num_samples} must be greater than batch_size {eval_dataloader.batch_size}"
            raise ValueError(txt)
        if not num_samples <= eval_dataloader.batch_size * len(eval_dataloader):
            txt = (
                f"num_samples {num_samples} must be less than or equal to "
                f"batch_size * len(eval_dataloader) = "
                f"{eval_dataloader.batch_size} * {len(eval_dataloader)} = {eval_dataloader.batch_size * len(eval_dataloader)}"
            )
            raise ValueError(txt)

    losses = []
    model.eval()

    if num_samples:
        num_batches = num_samples // eval_dataloader.batch_size
    else:
        num_batches = len(eval_dataloader)
```

[`src/qera/evaluate/evaluate_lm.py` · L47-L61](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/evaluate/evaluate_lm.py#L47-L61) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    batch_size = eval_dataloader.batch_size
    seq_len = next(iter(eval_dataloader))["input_ids"].shape[1]
    evaluated_samples = 0
    for i, batch in enumerate(eval_dataloader):
        if num_samples and i >= num_batches:
            break

        assert (
            batch["input_ids"].shape[1] == seq_len
        ), f"sequence length is not a constant current seq_len = {batch['input_ids'].shape[1]} != {seq_len}"
        with torch.no_grad():
            if input_device is None:
                input_device = next(iter(model.state_dict().values())).device
            batch = {k: v.to(input_device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            outputs = model(**batch)
```

Check the count against the nominal loader capacity, floor-divide by batch size, and infer the required length from a separate peek at the first batch. Restart iteration from the beginning. Move tensor fields to the first state tensor’s device and run the original model without gradients. With full batches this produces 64 forwards and $128\cdot2048=262{,}144$ token rows at each hooked input. The actual hooks count their own rows. A different collated length triggers the assertion. The capacity check uses the nominal batch size even for a partial final batch.

**Comparison** The hooks in steps 10–11 sum all positions, including the final token and any padding positions. An attention mask can affect the activations, but the hook never filters rows by mask, shifted label or loss. The loss routine supplies forwards only.

### 10 · Accumulate channel energies for QERA-approx

**Main body** §3.3, Assumption 1 and Theorem 2, Eqs. (21)–(24). Under $\mathbb E[x_i x_j]=0$ for $i\ne j$, the root of the second moment is diagonal. Its entries are $s_i=\sqrt{\mathbb E[x_i^2]}$ and $S=\operatorname{diag}(s)$. This is a statement about raw products. Zero centered covariance alone does not imply Eq. (21) for nonzero means.

**Code**

[`src/qera/statistic_profiler/scale.py` · L25-L34](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L25-L34) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def __init__(self, torch_dtype) -> None:
        self.scales = {}
        self.n_samples = {}
        self.compute_devices = {}
        self.torch_dtype = torch_dtype
        self.handles = []

    def get_scale_hook(self, name: str) -> callable:
        self.scales[name] = None
        self.n_samples[name] = 0
```

[`src/qera/statistic_profiler/scale.py` · L36-L61](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L36-L61) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        @torch.no_grad()
        def scale_hook(
            module: torch.nn.Linear,
            input: tuple[torch.Tensor],
            output: torch.Tensor,
        ) -> None:
            x = input[0]
            x = x.view(-1, x.shape[-1])
            num_samples, _ = x.shape
            x = x.pow(2).sum(0)

            self.n_samples[name] += num_samples
            if self.scales[name] is None:
                self.compute_devices[name] = x.device
                if self.torch_dtype is None:
                    self.torch_dtype = x.dtype
                if self.compute_devices[name].type == "cpu":
                    logger.warning("Using CPU for computing scale, this may be slow")
                scale = x.to(self.torch_dtype)
            else:
                scale = self.scales[name].to(self.compute_devices[name])
                scale = scale + x.to(self.torch_dtype)

            self.scales[name] = scale

        return scale_hook
```

This is the script’s active hook. View the batch and sequence axes as rows, preserve the final feature axis and sum squares over rows. Increase the count by the number of rows. The first sum initializes the accumulator on the input device. Later hook calls move the previous sum to that device and add the new sum in `self.torch_dtype`. With this configuration both the local reduction and accumulator are FP32. The hook uses `view`, so the leading dimensions must be compatible with that view.

**Comparison** The hook estimates the diagonal of Eq. (11) directly. It never centers features, tests the assumption or switches modes adaptively. If raw cross-moments are nonzero, the subsequent SVD solves a diagonal approximation to the objective.

### 11 · Accumulate all channel pairs for QERA-exact

**Main body** §3.2, Theorem 1, Eq. (11). With token rows $x_t$, the empirical uncentered autocorrelation is $R=X^\top X/N=\sum_t x_t^\top x_t/N$. Off-diagonal products enter with their signs. §5’s normalized magnitude is a visualization of the statistic.

**Code**

[`src/qera/statistic_profiler/scale.py` · L148-L155](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L148-L155) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def __init__(self, torch_dtype) -> None:
        self.scales = {}
        self.n_samples = {}
        self.compute_devices = {}
        self.torch_dtype = torch_dtype
        self.handles = []

        self._force_cpu = False
```

[`src/qera/statistic_profiler/scale.py` · L161-L185](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L161-L185) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        self.scales[name] = None
        self.n_samples[name] = 0

        @torch.no_grad()
        def scale_hook(
            module: torch.nn.Linear,
            input: tuple[torch.Tensor],
            output: torch.Tensor,
        ) -> None:
            x = input[0]
            x = x.reshape(-1, x.shape[-1])
            n_samples, in_features = x.shape
            if self.scales[name] is None:
                if self.torch_dtype is None:
                    self.torch_dtype = x.dtype
                self.compute_devices[name] = x.device
                if self.compute_devices[name].type == "cpu":
                    logger.warning("Using CPU for computing Rxx, this may be slow")

                if self._force_cpu:
                    self.scales[name] = np.zeros((in_features, in_features), dtype=np.float64)
                else:
                    self.scales[name] = torch.zeros(
                        in_features, in_features, dtype=torch.float64
                    )  # *: hard-coded float64
```

[`src/qera/statistic_profiler/scale.py` · L194-L205](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L194-L205) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
            else:
                compute_device = self.compute_devices[name]
                scales = self.scales[name].to(compute_device)
                x = x.to(self.torch_dtype)
                x = x.to(compute_device)
                # batched outer product
                # *: outer product in self.torch_dtype (float32 is preferred), then accumulate in float64
                delta = torch.einsum("bi,bj->ij", x, x).to(torch.float64)  # *: hard-coded float64
                # delta = torch.einsum("bi,bj->ij", x, x).to(self.torch_dtype)
                scales += delta
                self.scales[name] = scales.cpu()
                self.n_samples[name] += n_samples
```

With `rxx`, replace step 10 by this hook. Reshape to $[N_b,m]$, initialize an $m\times m$ FP64 zero tensor, transfer the accumulated sum to the input device, compute each batch Gram matrix by FP32 `einsum`, then promote that result to FP64. Add in place, move the sum back to CPU and increase the count by $N_b$. The default `_force_cpu` flag is false.

**Comparison** Matches the numerator of Eq. (11). Promotion takes place after the within-batch products and reductions. Computing every product in FP64 or replacing the sum by its normalized absolute value would change the matrix.

### 12 · Stop sampling and normalize the diagonal scale

**Main body** §3.3, Eq. (23). The sample value is $s_i=\sqrt{\sum_t x_{ti}^2/N}$. Remark 2 requires nonzero second moments to make $S$ invertible.

**Code**

[`src/qera/ptq_pipeline.py` · L356-L364](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L356-L364) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        profiler_factory.remove_all_hooks()
        if qera_scaling_mode == "rxx":
            scale_dict = profiler_factory.get_scale_dict(
                progress_bar=True,
                sqrtm_implementation=qera_sqrtm_implementation,
                sqrtm_num_iters=qera_sqrtm_num_iters,
            )
        else:
            scale_dict = profiler_factory.get_scale_dict(progress_bar=True)
```

[`src/qera/statistic_profiler/scale.py` · L69-L81](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L69-L81) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        for name in scale_names_prog_bar:
            # for name in self.scales:
            scale = self.scales[name].to(self.compute_devices[name])
            scale = torch.sqrt(scale) * (1 / math.sqrt(self.n_samples[name]))
            # scale = torch.clamp(scale, min=CLAMP_MIN)
            self.scales[name] = scale

        return self.scales

    def remove_all_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
```

[`src/qera/statistic_profiler/scale.py` · L280-L283](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L280-L283) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def remove_all_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
```

Remove the hooks after the last calibration forward. For `diag`, take the elementwise square root of the accumulated sum first and multiply by a Python reciprocal square root of the row count. Keep the result as a length-$m$ vector until the factorization. The minimum clamp is commented out.

**Comparison** Matches Eq. (23) in real arithmetic. The order matters for rounding. A zero channel remains zero when constructing the scaled residual, even though a later solve replaces it.

### 13 · Take the matrix square root for the exact branch

**Main body** §3.2, Eqs. (10)–(12), use the symmetric positive semidefinite square root $S=R^{1/2}$, with $S^\top S=R$. The main body does not mandate a numerical algorithm for computing it.

**Code**

[`src/qera/statistic_profiler/scale.py` · L9](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L9) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from scipy import linalg as spla
```

[`src/qera/statistic_profiler/scale.py` · L132-L136](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L132-L136) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def sqrtm_scipy(A: np.ndarray):
    if not isinstance(A, np.ndarray):
        raise RuntimeError("input matrix must be a numpy array")
    A_sqrt = spla.sqrtm(A)
    return A_sqrt
```

[`src/qera/statistic_profiler/scale.py` · L229-L233](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L229-L233) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        if sqrtm_implementation == "blocked":
            # convert to numpy
            for name in self.scales:
                if not self._force_cpu:
                    self.scales[name] = self.scales[name].numpy()
```

[`src/qera/statistic_profiler/scale.py` · L259-L278](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L259-L278) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
            num_cores = multiprocessing.cpu_count()
            num_processes = max(1, num_cores // 64)

            with multiprocessing.Pool(num_processes) as pool:
                with tqdm(total=len(self.scales), desc="Computing scale", disable=not progress_bar) as pbar:
                    for name, scale in zip(self.scales.keys(), pool.imap(sqrtm_scipy, self.scales.values())):
                        self.scales[name] = scale
                        pbar.update()

            # convert to torch tensor
            for name in self.scales:
                scale = self.scales[name]
                n_samples = self.n_samples[name]
                scale = torch.from_numpy(scale).to(self.torch_dtype).to(self.compute_devices[name])
                scale = scale * (1 / math.sqrt(n_samples))
                self.scales[name] = scale
        else:
            raise ValueError(f"Unknown sqrtm_implementation: {sqrtm_implementation}")

        return self.scales
```

For `rxx`, the pipeline in step 12 passes `blocked`. Convert each unnormalized FP64 sum to NumPy on CPU. In key order use SciPy’s `sqrtm` through a pool of $\max(1,\lfloor\text{CPU count}/64\rfloor)$ workers. Convert each root back to the configured real dtype and original device **before** multiplying by $1/\sqrt N$. No explicit symmetrization, eigenvalue clipping or check on an imaginary component intervenes. A complex result passes through the real cast. The parser in step 03 accepts `iterative`, but the active function raises for every name except `blocked`.

**Comparison** For a real PSD sum, $\sqrt{X^\top X}/\sqrt N=(X^\top X/N)^{1/2}$. This is the matrix function in Eq. (11) and its following definition. Numerical conversion can spoil exact symmetry or positivity. The iteration count has no effect on this path.

### 14 · Share finished scales and enumerate the weights

**Main body** §3.2, Eq. (12), and §3.3, Eq. (24), require one scaled residual per weight matrix. The main body does not supply this traversal or a named-module exclusion list.

**Code**

[`src/qera/ptq_pipeline.py` · L366-L367](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L366-L367) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        del profiler_factory
        share_scales(scale_dict, layers_to_register_and_share)
```

[`src/qera/ptq_pipeline.py` · L370-L376](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L370-L376) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if not disable_qera:
        layers_to_approximate = find_layers_to_approximate(model)
        if AB_dict is None:
            logger.info("🚀 QERA is enabled. Computing A & B...")
            AB_dict, mse_df = compute_AB_and_approximation_error(
                model, layers_to_approximate, scale_dict, qera_config, False
            )
```

[`src/qera/statistic_profiler/scale.py` · L491-L495](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/statistic_profiler/scale.py#L491-L495) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    for target_and_share in layers_to_register_and_share:
        target_layer_name = target_and_share["target_layer"]
        layers_sharing_scale = target_and_share["layers_sharing_scale"]
        for layer_sharing_scale in layers_sharing_scale:
            scale_dict[layer_sharing_scale] = scale_dict[target_layer_name]
```

[`src/qera/models/__init__.py` · L95-L97](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/__init__.py#L95-L97) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def find_layers_to_approximate(model):
    if isinstance(model, (LlamaForCausalLM, LlamaForSequenceClassification)):
        return find_layers_to_approximate_llama(model)
```

[`src/qera/models/llama_decoder.py` · L410-L421](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L410-L421) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def find_layers_to_approximate_llama(model: LlamaForCausalLM):
    layers_to_approximate = []

    for layer_name, layer in model.named_modules():
        if not isinstance(layer, nn.Linear):
            continue
        if "lm_head" in layer_name:
            continue

        layers_to_approximate.append(layer_name)

    return layers_to_approximate
```

Assign shared dictionary entries by reference. Independently traverse `named_modules()` and select all `nn.Linear` instances except names containing `lm_head`. On the standard TinyLlama block these are query, key, value, output, gate, up and down. Embeddings, normalization weights and the language-model head receive no correction. An extra linear without a recorded scale would fail lookup.

**Comparison** The per-weight solve agrees with the equations. The release chooses the target set and shares statistics only within the input groups from step 06.

## Weight decoding

### 15 · Resolve each projection’s configuration and working device

**Main body** §3.1, Eq. (5), and §3.2, after Eq. (20), treat the quantizer and rank as inputs. The main body gives no naming scheme, pattern precedence or schedule for moving weights.

**Code**

[`experiments/configs/w-only-uniform-rank.yaml` · L32-L36](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/configs/w-only-uniform-rank.yaml#L32-L36) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```yaml
qera_config:
  # llama/mistral/phi3 (partially)
  'model\.layers\.[0-9]+\.self_attn\.(k|q|v|o)_proj': default-1
  'model\.layers\.[0-9]+\.mlp\.(gate|down|up)_proj': default-1
  'model\.layers\.[0-9]+\.self_attn\.(matmul_0|matmul_1)': default-matmul
```

[`src/qera/utils.py` · L27-L39](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/utils.py#L27-L39) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def find_matched_pattern(query: str, patterns: list[str]) -> str | None:
    patterns: list[re.Pattern] = [re.compile(pattern) for pattern in patterns]

    matched_patterns = []

    for pattern in patterns:
        if pattern.fullmatch(query):
            matched_patterns.append(pattern)

    if len(matched_patterns) > 1:
        raise ValueError(f"Multiple patterns matched: {matched_patterns}")

    return matched_patterns[0].pattern if len(matched_patterns) == 1 else None
```

[`src/qera/utils.py` · L50-L55](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/utils.py#L50-L55) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_layer_by_name(module, layer_name):
    # get the op by its name relative to the module
    for name, m in module.named_modules():
        if name == layer_name:
            return m
    raise ValueError(f"Cannot find op {layer_name} in module {module}")
```

[`src/qera/utils.py` · L145-L152](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/utils.py#L145-L152) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_full_device_map(model: torch.nn.Module):
    device_map = {}
    for name, module in model.named_modules():
        try:
            device_map[name] = next(chain(module.parameters(), module.buffers())).device
        except StopIteration:
            pass
    return device_map
```

[`src/qera/approximate.py` · L20-L48](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L20-L48) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
@torch.no_grad()
def compute_AB_and_approximation_error(
    model,
    layers_to_approximate: list[str],
    scale_dict: dict[str, torch.Tensor],
    qera_config: dict,
    move_model_back: bool = True,
):
    AB_dict = {}
    df = pd.DataFrame(columns=["layer_name", "mse", "rank"])

    full_device_map = get_full_device_map(model)
    model = model.to("cpu")

    for layer_name in tqdm(layers_to_approximate, desc="Computing low-rank A and B"):
        torch.cuda.empty_cache()
        # device
        layer = get_layer_by_name(model, layer_name)
        layer.to(full_device_map[layer_name])
        # scale
        scale = scale_dict[layer_name].clone()
        # qera config
        matched_entry = find_matched_pattern(layer_name, qera_config.keys())
        if isinstance(matched_entry, str):
            matched_entry = qera_config[matched_entry]
        layer_qera_config = deepcopy(qera_config[matched_entry])
        layer_AB_dict, mse = _compute_scales_and_error_for_fc(
            layer_name, layer, scale, layer_qera_config
        )
```

Record the first parameter or buffer device for each module and move the model to CPU. For each target, move that layer back to its recorded device and clone its scale. Match the entire dotted name against all configuration keys. Multiple matches raise. Here the matched pattern indexes the alias `default-1`, which indexes a fresh deep copy of the layer configuration. This matters because the fitter pops quantizer names. With no match the subsequent lookup would fail. The pipeline passes `False` for `move_model_back`.

**Comparison** This dispatch implements a common rank and grid for all seven projections. Each receives its own copy of the configuration. A fit never updates the model used to estimate another layer’s inputs.

### 16 · Bind the decoded weight and factor quantizers

**Main body** §2, Eqs. (2)–(3), distinguish encoded $W_q=q(W)$ from decoded $\widetilde W=\mathrm{dq}(W_q)$. §3.2, after Eq. (20), permits any such pair. It does not prescribe a quantizer for the right factor.

**Code**

[`src/qera/approximate.py` · L113-L126](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L113-L126) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    rank = layer_qera_config["rank"]

    w_quantizer = partial(
        get_quantizer(layer_qera_config["w_quantizer"].pop("name")),
        **layer_qera_config["w_quantizer"],
    )

    ab_q_config = deepcopy(layer_qera_config["x_quantizer"])

    ab_quantizer = partial(get_quantizer(ab_q_config.pop("name")), **ab_q_config)

    weight = layer.weight

    weight_q = w_quantizer(weight).to(weight.device)
```

[`src/qera/quantize/__init__.py` · L3](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/__init__.py#L3) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from .quantizers import get_quantizer
```

[`src/qera/quantize/quantizers/__init__.py` · L8-L15](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/__init__.py#L8-L15) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_quantizer(name: str):
    match name:
        case "bypass":
            return bypass_quantizer
        case "block_fp":
            return block_fp_quantizer
        case "mxint":
            return mxint_quantizer
```

[`src/qera/quantize/quantizers/bypass.py` · L1-L2](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/bypass.py#L1-L2) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def bypass_quantizer(x, *args, **kwargs):
    return x
```

[`src/qera/quantize/quantizers/mxint.py` · L178-L186](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L178-L186) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def mxint_quantizer(x: torch.Tensor, width: int, block_size: int, block_axis: int):
    """Emulated quantizer from bfloat16 to mxint8.

    :param torch.Tensor x: torch.bfloat16 tensor
    :param int block_size: number of elements in each block
    :param int block_axis: group the elements into blocks along the specified axis
    :return torch.Tensor: emulated mxint tensor with the same shape as x, dtype=torch.bfloat16
    """
    return MXINTQuantize.apply(x, width, block_size, block_axis)
```

[`src/qera/quantize/quantizers/mxint.py` · L161-L170](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L161-L170) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
class MXINTQuantize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        width: int,
        block_size: int,
        block_axis: int,
    ):
        return _mxint_quantizer(x, width, block_size, block_axis)
```

Bind `w_quantizer` to MXINT with the YAML width, group size and axis. The factor quantizer is constructed from a copy of the **input** quantizer configuration. It is the identity here. Call the weight quantizer on the original stored $[n,m]$ weight. Its custom autograd forward calls the floating-point emulator detailed in steps 17–19. Only the decoded tensor is passed back to the fitter.

**Comparison** The fixed decoded base is consistent with Eq. (5). This release makes the choice of MXINT and, separately, a bypass for the right factor. Bias does not enter this residual.

### 17 · Pad each weight row and form MXINT blocks

**Main body** §3.2, following Eq. (20), leaves the grid free. The main body does not specify MXINT grouping, an axis, padding or internal working precision.

**Code**

[`src/qera/quantize/quantizers/mxint.py` · L111-L121](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L111-L121) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def _mxint_quantizer(x: torch.Tensor, width: int, block_size: int, block_axis: int) -> torch.Tensor:
    ori_type = x.dtype
    assert ori_type in [torch.float32, torch.float16, torch.bfloat16, torch.float64]
    x = x.to(torch.float32)
    assert width <= 8 and width >= 2
    assert _check_shape_mxint(x, block_size, block_axis)

    ori_shape = x.size()
    # group the elements into blocks along the specified axis
    x = pad_zeros_if_necessary(x, block_size, block_axis)
    x, view_args, permute_args = group_tensor(x, block_size, block_axis)
```

[`src/qera/quantize/quantizers/mxint.py` · L101-L102](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L101-L102) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif x.ndim == 2:
        assert block_axis in [0, 1, -1, -2], "block_axis must be 0, 1, -1, or -2 for 2D tensor"
```

[`src/qera/quantize/quantizers/mxint.py` · L82-L90](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L82-L90) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if x.shape[block_axis] % block_size == 0:
        return x

    pad_size = block_size - x.shape[block_axis] % block_size
    pad_shape = list(x.shape)
    pad_shape[block_axis] = pad_size
    pad = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
    x = torch.cat([x, pad], dim=block_axis)
    return x
```

[`src/qera/quantize/quantizers/mxint.py` · L40-L55](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L40-L55) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if block_axis < 0:
        block_axis = x.ndim + block_axis

    ori_shape = x.size()
    if x.ndim == 1:
        return x.reshape(-1, block_size), ori_shape, (0,)
    elif x.ndim == 2:
        if block_axis == 0:
            permute_args = (1, 0)
            x = x.permute(1, 0)
            view_args = x.size()
            x = x.contiguous()
            return x.reshape(-1, block_size), view_args, permute_args
        else:
            permute_args = (0, 1)
            return x.view(-1, block_size), ori_shape, permute_args
```

Remember the incoming dtype and shape, convert values to FP32 and zero-pad the last axis on the right until divisible by 32. Axis $-1$ becomes axis 1 for a matrix. The selected two-dimensional branch uses `view(-1, block_size)` with identity restore permutation. There are $n\lceil m/32\rceil$ blocks, each from a single output row. Both the fit and the inference quantization call this routine.

**Comparison** Release-only choices. Grouping the paper’s untransposed $W$ along its last axis would share exponents across outputs. The code groups across inputs of a single output.

### 18 · Select the shared exponent

**Main body** §3.1, Eq. (5), requires a decoded base. The main body gives no shared-exponent, subnormal or zero-block rule.

**Code**

[`src/qera/quantize/quantizers/mxint.py` · L123-L140](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L123-L140) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    sign = x < 0

    # set subnormal numbers to 0
    x = x.abs()
    is_normal = x >= torch.finfo(torch.bfloat16).smallest_normal
    x = torch.where(is_normal, x, 0.0)

    is_zeros = torch.all(x == 0.0, dim=1, keepdim=True)
    # extract exponent
    exponent = (x.view(dtype=torch.int32) >> 23) & 0xFF

    # use the max exponent as the shared scale
    group_max_exp = exponent.max(dim=1, keepdim=True).values
    group_max_exp = torch.where(is_zeros, 1, group_max_exp)
    group_max_exp = (group_max_exp << 23).view(torch.float32)

    # elements after the shared scale is extracted
    x = x / group_max_exp
```

Save `x < 0` before taking absolute values. Zero magnitudes below the BF16 smallest normal $2^{-126}$. Read the eight biased exponent bits from each FP32 bit pattern and take the maximum across each block, preserving the singleton dimension. Reinterpret that field with zero mantissa as the power of two $g$. For a finite nonzero block this is $2^{\lfloor\log_2\max_i|w_i|\rfloor}$ after thresholding. An all-zero block gets biased field 1, giving $g=2^{-126}$. Divide magnitudes by $g$. These regular-value formulas assume finite inputs. The literal comparison also maps NaNs to zero, while infinities can produce an infinite block scale.

**Comparison** The exponent is chosen before rounding and only from the block maximum’s exponent field. The method equations impose none of these choices. A scale based on the full maximum divided by a code limit gives a different residual.

### 19 · Round, saturate, decode and crop

**Main body** §3.2, after Eq. (20), leaves rounding and dequantization unspecified. §4.3, Table 3, gives nominal precisions, without defining a packed tensor format.

**Code**

[`src/qera/quantize/quantizers/mxint.py` · L142-L158](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/mxint.py#L142-L158) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    # round the elements to the nearest fixed-point number
    # note that the element of the MXINT has 1 sign bit, and (width - 1) bits for the mantissa
    # the radix point is after the first bit of the mantissa.
    # for example, the mantissa of MXINT8 follows the form:  _ . _ _ _ _ _ _ , i.e., 1-bit before the radix point, 6-bit after the radix point
    x = x * (2 ** (width - 2))
    x = x.round().clamp(0, 2 ** (width - 1) - 1)

    x = x * group_max_exp / (2 ** (width - 2))
    x = torch.where(sign, -x, x)

    # restore x to the original shape
    x = x.view(view_args).permute(permute_args)
    # if len(ori_shape) == n, then slice x to ori_shape by x[:ori_shape[0], :ori_shape[1], ..., :ori_shape[n-1]]
    x = x[tuple(slice(ori_shape[i]) for i in range(len(ori_shape)))]

    x = x.to(ori_type)
    return x
```

For width $b$, multiply normalized magnitudes by $f=2^{b-2}$, round to nearest with ties to even, then clamp to $[0,2^{b-1}-1]$. For $b=4$ this gives $f=4$ and codes 0 through 7. For $b=3$ it gives $f=2$ and codes 0 through 3. Multiply the code by $g$ **before** dividing by $f$, restore the saved sign, reshape, undo the permutation, slice back to the unpadded shape and cast to the input dtype. At four bits the largest decoded magnitude is $7g/4$. Saturation does not trigger a new exponent search.

**Comparison** The numerical grid is release-specific. Counting one eight-bit exponent per complete 32-value block would give $b+8/32$ nominal bits per weight. This emulator returns floating values and saves no packed integer or exponent array.

## Factor fitting

### 20 · Form the scaled residual with the correct sign

**Main body** §3.2, Eqs. (13)–(17). Set $P=\widetilde W+C_k-W=C_k-E$. Expanding the output norm and gathering $x_i x_j$ gives

$$
\mathbb E\|xP\|_2^2
=\sum_{ij}R_{ij}\langle P_{i,:},P_{j,:}\rangle
=\operatorname{tr}(RPP^\top)=\|SP\|_F^2 .
$$

For the exact root this equals $\|X(C_k-E)\|_F^2/N$ on the calibration sample. Eq. (12) and the substitution before Eq. (18) set $Q=SE$ and $Q_k=SC_k$, minimizing $\|Q_k-Q\|_F^2$. §3.3, Eq. (24), makes the same construction with the diagonal $S$.

**Code**

[`src/qera/approximate.py` · L124-L137](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L124-L137) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    weight = layer.weight

    weight_q = w_quantizer(weight).to(weight.device)
    scale = scale.to(weight.dtype).to(weight.device)
    if scale.ndim == 1:
        assert (
            scale.shape[0] == weight.shape[1]
        ), "Scale must have the same number of elements as the weight"
        scaled_q_error_T = torch.diag(scale) @ (weight - weight_q).transpose(0, 1)
    elif scale.ndim == 2:
        assert scale.shape[0] == scale.shape[1], "Scale must be a square matrix"
        scaled_q_error_T = scale @ (weight - weight_q).transpose(0, 1)
    else:
        raise ValueError("Scale must be either a vector (diagonal) or a matrix")
```

Cast the scale to the weight’s dtype and device. Subtract decoded from original in PyTorch layout, transpose to $[m,n]$, then multiply on the left. For a vector, check its length against `weight.shape[1]` and materialize an $m\times m$ diagonal matrix. For a dense root, check squareness and use it directly. The scaled matrix is $[m,n]$ in both cases.

**Comparison** Matches Eqs. (12) and (24). The positive residual $W-\widetilde W$ is essential because the correction is added. The code can solve the objective without ever constructing $P$ or replaying $X$ in the fit.

### 21 · Retain the leading singular directions

**Main body** §3.2, Eqs. (18)–(20). When $S$ is invertible it preserves rank, so for $Q=U\Sigma V^\top$ the best scaled rank-$k$ matrix is $Q_k=U_{:,1:k}\Sigma_{1:k,1:k}(V^\top)_{1:k,:}$. §3.3, Eqs. (22)–(24), use the same truncation. Here $1{:}k$ denotes the first $k$ components.

**Code**

[`src/qera/approximate.py` · L139-L143](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L139-L143) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    U, S, V_T = torch.linalg.svd(scaled_q_error_T)

    U = U[:, :rank]
    S = S[:rank]
    V_T = V_T[:rank, :]
```

The PTQ call keeps PyTorch’s default full matrices. Slice the first $k$ columns of $U$, the first $k$ singular values and the first $k$ rows of the returned $V^\top$. For the supported ranks the shapes after slicing are $[m,k]$, $[k]$ and $[k,n]$. The code supplies neither a randomized approximation nor a singular-value threshold. It assumes the requested rank fits both dimensions.

**Comparison** Matches the truncated SVD in both theorems. Sign choices can change the two saved arrays together. Ties across the truncation boundary can also change the chosen subspace. No extra convention resolves them.

### 22 · Solve for the left factor with diagonal scaling

**Main body** §3.3, Eq. (22) and the prose after Remark 2, assign $A=S^{-1}U_k$. Remark 2 requires $\mathbb E[x_i^2]\ne0$ in every channel. The main body gives no diagonal replacement value.

**Code**

[`src/qera/approximate.py` · L145-L146](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L145-L146) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if scale.ndim == 1:
        A = _compute_scale_inv_dot_U(scale, U)
```

[`src/qera/approximate.py` · L68-L72](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L68-L72) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if scale.ndim == 1:
        scale = torch.where(
            scale <= 0, torch.ones_like(scale) * torch.finfo(scale.dtype).eps, scale
        )
        return torch.linalg.solve(torch.diag(scale), U)
```

For the vector branch, replace each nonpositive scale by machine epsilon for its dtype, $2^{-23}$ in FP32. Preserve every positive entry, however small. Build a fresh diagonal matrix and solve $SA=U_k$ with a matrix right-hand side. This happens only **after** the SVD of the original scaled residual.

**Comparison** Matches the formula for positive scales. A zero channel was absent from the scaled objective. The code chooses a finite divisor for that row only at solve time. Perturbing the matrix before truncation or setting the row of $A$ to zero is a different rule.

### 23 · Solve for the left factor with a full matrix

**Main body** §3.2, Eqs. (10) and (20), set $A=(R^{1/2})^{-1}U_k$. Remark 1 suggests adding a small diagonal perturbation if the root has a zero eigenvalue.

**Code**

[`src/qera/approximate.py` · L148-L149](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L148-L149) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif scale.ndim == 2:
        A = _compute_scale_inv_dot_U(scale, U)
```

[`src/qera/approximate.py` · L73-L89](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L73-L89) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif scale.ndim == 2:
        try:
            return torch.linalg.solve(scale, U)
        except RuntimeError as e:
            logger.warning(
                f"Matrix inversion failed: {e} Adding turbulence to the scale matrix"
            )
            U_scale, S_scale, V_T_scale = torch.linalg.svd(scale)
            S_scale = torch.where(
                S_scale <= 0,
                torch.ones_like(S_scale) * torch.finfo(S_scale.dtype).eps,
                S_scale,
            )
            scale = U_scale @ torch.diag(S_scale) @ V_T_scale
            return torch.linalg.solve(scale, U)
    else:
        raise ValueError("Scale must be either a vector (diagonal) or a matrix")
```

Try `solve(scale, U)` first. Only a `RuntimeError` triggers an SVD of the scale itself. Replace nonpositive singular values by dtype epsilon, reconstruct the scale in its singular bases and retry once. The retained $U_k$ of the **weight residual** stays fixed. A successful but ill-conditioned solve gets no adjustment, and small positive singular values survive the fallback.

**Comparison** The ordinary solve implements Eq. (20). The fallback differs from adding $\epsilon I$ to the whole matrix. It changes selected singular values only after a failed solve, without recomputing the truncated residual or taking a pseudoinverse.

### 24 · Put the singular values in the right factor

**Main body** §3.2, Eq. (20) and the following assignment, and §3.3, Eqs. (22) and (24), require $B=\Sigma_k(V^\top)_{1:k,:}$. The implementation sentence after §3.3 Remark 2 prints a slice of $V$ without the transpose. That literal reading conflicts with Eq. (22) under the $U\Sigma V^\top$ convention.

**Code**

[`src/qera/approximate.py` · L120-L122](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L120-L122) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    ab_q_config = deepcopy(layer_qera_config["x_quantizer"])

    ab_quantizer = partial(get_quantizer(ab_q_config.pop("name")), **ab_q_config)
```

[`src/qera/approximate.py` · L145-L152](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L145-L152) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if scale.ndim == 1:
        A = _compute_scale_inv_dot_U(scale, U)
        B = ab_quantizer(torch.diag(S) @ V_T)
    elif scale.ndim == 2:
        A = _compute_scale_inv_dot_U(scale, U)
        B = ab_quantizer(torch.diag(S) @ V_T)
    else:
        raise ValueError("Scale must be either a vector (diagonal) or a matrix")
```

[`src/qera/quantize/quantizers/bypass.py` · L1-L2](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantizers/bypass.py#L1-L2) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def bypass_quantizer(x, *args, **kwargs):
    return x
```

Multiply the diagonal singular-value matrix into the rows of the returned `V_T` and pass the result through `ab_quantizer`. Both branches use the same operation. Only $B$ passes through this quantizer during the fit. The selected bypass leaves it unchanged. No square roots of singular values are split across the factors.

**Comparison** Matches the displayed equations and resolves the prose ambiguity in favor of $V^\top$. If a nonidentity input quantizer were selected, $AB$ could change already at fitting time.

### 25 · Record the factors and finish each layer

**Main body** §3.1, Eqs. (6) and (9), distinguish unweighted weight error from squared output error. §3.2, Eq. (20), and §3.3, Eq. (22), specify the product, leaving dictionary names and logging unspecified.

**Code**

[`src/qera/approximate.py` · L154-L166](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L154-L166) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    A_name = layer_name + ".A"
    B_name = layer_name + ".B"

    mean_squared_error = (
        torch.nn.functional.mse_loss(
            weight.transpose(0, 1), weight_q.transpose(0, 1) + A @ B
        )
        .cpu()
        .item()
    )
    if mean_squared_error > 1e-3:
        logger.warning(f"Mean squared error for {layer_name}: {mean_squared_error}")
    return {A_name: A, B_name: B}, mean_squared_error
```

[`src/qera/approximate.py` · L49-L58](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L49-L58) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        layer_AB_dict = {k: v.to("cpu") for k, v in layer_AB_dict.items()}
        AB_dict.update(layer_AB_dict)
        df.loc[len(df)] = [layer_name, mse, layer_qera_config["rank"]]

        layer.to("cpu")

    if move_model_back:
        move_module_to_device(model, full_device_map)

    return AB_dict, df
```

Name the tensors by the full module path plus `.A` and `.B`. Separately compute the mean over all $mn$ entries of $(W-\widetilde W-AB)^2$ using the *fitting* weight and factors. Record this scalar and the rank. Copy the factors to CPU in their fitting dtype, update the dictionary and return the layer to CPU. Repeat steps 15–25 for each target. The false move-back argument leaves the original model there.

**Comparison** The stored pair is the fitted solution. The scalar only controls reporting. It never selects a candidate, changes the rank, alters the fit or weights a subsequent layer.

## Inference and storage

### 26 · Rebuild from the original checkpoint

**Main body** §3.1, Eq. (5), and §3.2, Eq. (12), use one fixed $\widetilde W$ in fitting and application. The main body does not specify a second model load or any intervening casts.

**Code**

[`src/qera/ptq_pipeline.py` · L392-L408](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L392-L408) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    del model
    torch.cuda.empty_cache()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=eval_dtype,
        _attn_implementation="eager",
        **other_model_kwargs,
    )
    logger.info("🚀 Quantizing model...")
    quantize_model(model, qera_config)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    model.eval()
    if not disable_qera:
        attach_AB(model, layers_to_approximate, AB_dict)
    device_map_ = create_device_map(model, device_map=device_map)
    model = dispatch_model(model, device_map_)
```

[`src/qera/models/__init__.py` · L71-L74](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/__init__.py#L71-L74) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
@torch.no_grad()
def quantize_model(model, qera_config) -> None:
    if isinstance(model, (LlamaForCausalLM, LlamaForSequenceClassification)):
        q_model = quantize_llama_model(model, qera_config)
```

Discard the calibration model and reload the original identifier in BF16 with eager attention and the same positional override. `quantize_model` mutates the Llama model in place. Re-tie weights if supported, call `eval()`, attach factors if enabled, rebuild the device map and dispatch. Steps 27–29 expand the replacement and attachment calls. The base remains undecoded until the first projection forward.

**Comparison** There are two potential decoded bases. The fit uses MXINT on the FP32-loaded tensor. Inference uses MXINT on the BF16-loaded tensor. The internal FP32 upcast cannot restore discarded bits. For example, in a block with $g=1$, FP32 $1.126$ rounds to $1.25$ in MXINT4. Its BF16 value $1.125$ gives the tie $4.5$, rounded to 4, hence $1.0$. This is an arithmetic illustration, with no claim that a particular checkpoint contains this value.

### 27 · Reconstruct the decoder configuration and transfer parameters

**Main body** §3.1, Eq. (5), applies to one linear map. The main body does not specify decoder replacement, rotary embedding ownership or how to transfer a state dictionary.

**Code**

[`src/qera/models/llama_decoder.py` · L301-L339](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L301-L339) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def build_qera_config_llama(model: LlamaForCausalLM, qera_config: dict):
    parsed_config = {}

    decoder_layer_i: LlamaDecoderLayer
    for i, decoder_layer_i in enumerate(model.model.layers):
        parsed_config[f"model_layer_{i}"] = {"self_attn": {}, "mlp": {}}
        for fc_short_name in ["k_proj", "q_proj", "v_proj", "o_proj"]:
            fc_name = get_layer_name(
                model, getattr(decoder_layer_i.self_attn, fc_short_name)
            )
            matched_entry = find_matched_pattern(fc_name, qera_config.keys())
            assert matched_entry is not None, f"Cannot find matched entry for {fc_name}"
            if isinstance(qera_config[matched_entry], str):
                matched_entry = qera_config[matched_entry]
            parsed_config[f"model_layer_{i}"]["self_attn"][fc_short_name] = deepcopy(
                qera_config[matched_entry]
            )
        for matmul_short_name in ["matmul_0", "matmul_1"]:
            matmul_name = fc_name.replace("o_proj", matmul_short_name)
            matched_entry = find_matched_pattern(matmul_name, qera_config.keys())
            assert (
                matched_entry is not None
            ), f"Cannot find matched entry for {matmul_name}"
            if isinstance(qera_config[matched_entry], str):
                matched_entry = qera_config[matched_entry]
            parsed_config[f"model_layer_{i}"]["self_attn"][matmul_short_name] = (
                deepcopy(qera_config[matched_entry])
            )
        for fc_short_name in ["gate_proj", "up_proj", "down_proj"]:
            fc_name = get_layer_name(model, getattr(decoder_layer_i.mlp, fc_short_name))
            matched_entry = find_matched_pattern(fc_name, qera_config.keys())
            assert matched_entry is not None, f"Cannot find matched entry for {fc_name}"
            if isinstance(qera_config[matched_entry], str):
                matched_entry = qera_config[matched_entry]
            parsed_config[f"model_layer_{i}"]["mlp"][fc_short_name] = deepcopy(
                qera_config[matched_entry]
            )

    return parsed_config
```

[`src/qera/models/llama_decoder.py` · L342-L364](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L342-L364) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def quantize_llama_model(model: LlamaForCausalLM, qera_config: dict):
    qera_config = build_qera_config_llama(model, qera_config)

    for layer_id, ori_decoder_layer in enumerate(model.model.layers):
        layer_entry = f"model_layer_{layer_id}"
        layer_qera_config = qera_config[layer_entry]

        # replace the decoder layer with quantized decoder layer
        new_decoder_layer = LlamaQuantizedDecoderLayer(
            model.config, layer_id, layer_qera_config
        )
        ori_rope = ori_decoder_layer.self_attn.rotary_emb
        new_decoder_layer.to(next(iter(ori_decoder_layer.parameters())).dtype)
        new_decoder_layer.self_attn.rotary_emb = ori_rope
        new_decoder_layer.to(next(iter(ori_decoder_layer.parameters())).device)
        new_decoder_layer.load_state_dict(ori_decoder_layer.state_dict(), strict=False)
        model.model.layers[layer_id] = new_decoder_layer
        # remove the original layer
        del ori_decoder_layer

    model._no_split_modules = ["LlamaDecoderLayer", "LlamaQuantizedDecoderLayer"]

    return model
```

Build a per-layer dictionary for the four attention projections, two attention products and three MLP projections. Synthesize product names by replacing `o_proj` in the last attention projection name, then resolve aliases with full matches. Cast each newly constructed block to the original parameter dtype, put back the original rotary module, move to the original device and load the old state with `strict=False`. Install the block by index and update the list of unsplittable classes.

**Comparison** These are code choices. Copying the state transfers the BF16 source projections and norm weights. Non-strict loading tolerates missing or unexpected keys. The wrapper outside the decoder stack stays in place.

### 28 · Construct the seven corrected projections

**Main body** §3.1, Eq. (5), models a bias-free $m\to n$ projection. The main body leaves projection dimensions, biases, normalization and architecture-specific choices to the model.

**Code**

[`src/qera/quantize/quantized_layers/__init__.py` · L1-L7](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_layers/__init__.py#L1-L7) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from .linear import LinearQERA

QUANTIZED_MODULE_MAP = {
    "linear": {
        "qera": LinearQERA,
    }
}
```

[`src/qera/quantize/quantized_layers/__init__.py` · L10-L15](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_layers/__init__.py#L10-L15) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_quantized_layer_cls(op: str, q_config: dict) -> LinearQERA:
    assert op in QUANTIZED_MODULE_MAP, f"Unsupported quantized op: {op}"
    assert (
        q_config["name"] in QUANTIZED_MODULE_MAP[op]
    ), f"Unsupported quantized config: {q_config}"
    return QUANTIZED_MODULE_MAP[op][q_config["name"]]
```

[`src/qera/models/llama_decoder.py` · L8-L18](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L8-L18) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from transformers.models.llama.modeling_llama import (
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    ACT2FN,
    LlamaConfig,
    Cache,
    repeat_kv,
    LlamaForCausalLM,
    LlamaDecoderLayer,
)
```

[`src/qera/models/llama_decoder.py` · L208-L226](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L208-L226) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
LLAMA_ATTENTION_CLASSES = {
    "eager": LlamaQuantizedAttention,
}


class LlamaQuantizedDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int, qera_config: dict):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LLAMA_ATTENTION_CLASSES[config._attn_implementation](
            config=config, layer_idx=layer_idx, qera_config=qera_config["self_attn"]
        )

        self.mlp = LlamaQuantizedMLP(config, qera_config=qera_config["mlp"])
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
```

[`src/qera/models/llama_decoder.py` · L65-L79](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L65-L79) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
```

[`src/qera/models/llama_decoder.py` · L86-L94](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L86-L94) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        self.q_proj = get_quantized_layer_cls("linear", q_config=qera_config["q_proj"])(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias, q_config=qera_config["q_proj"])
        self.k_proj = get_quantized_layer_cls("linear", q_config=qera_config["k_proj"])(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias, q_config=qera_config["k_proj"])
        self.v_proj = get_quantized_layer_cls("linear", q_config=qera_config["v_proj"])(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias, q_config=qera_config["v_proj"])
        self.o_proj = get_quantized_layer_cls("linear", q_config=qera_config["o_proj"])(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias, q_config=qera_config["o_proj"])
        self.qera_config = qera_config
        # fmt: on

        # TODO (joao): remove in v4.45 (RoPE is computed in the model, not in the decoder layers)
        self.rotary_emb = LlamaRotaryEmbedding(config=self.config)
```

[`src/qera/models/llama_decoder.py` · L29-L31](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L29-L31) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
```

[`src/qera/models/llama_decoder.py` · L36-L40](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L36-L40) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        self.gate_proj = get_quantized_layer_cls("linear", q_config=qera_config["gate_proj"])(self.hidden_size, self.intermediate_size, bias=False, q_config=qera_config["gate_proj"])
        self.up_proj = get_quantized_layer_cls("linear", q_config=qera_config["up_proj"])(self.hidden_size, self.intermediate_size, bias=False, q_config=qera_config["up_proj"])
        self.down_proj = get_quantized_layer_cls("linear", q_config=qera_config["down_proj"])(self.intermediate_size, self.hidden_size, bias=False, q_config=qera_config["down_proj"])
        # fmt: on
        self.act_fn = ACT2FN[config.hidden_act]
```

Dispatch `linear/qera` to `LinearQERA`. Let $h$ be hidden size, $H$ the query head count, $D=h/H$ and $H_v$ the key/value head count. Query and output use $h\to h$. Key and value use $h\to H_vD$. All four use `config.attention_bias`. Gate and up map $h$ to the intermediate width, and down maps it back. All three are biasless. Construct both RMS norms with the configured epsilon and use the configured activation.

**Comparison** The same low-rank formula works for each rectangular shape. The code keeps an optional attention bias in the base path only. No extra low-rank factors are created for norms, RoPE or attention products.

### 29 · Initialize quantizer state and attach the saved factors

**Main body** §3.2, following Eq. (20), and §3.3, Eq. (22), use separate high-precision factors. The main body does not prescribe their storage dtype, parameter registration or quantizers for intermediate products.

**Code**

[`src/qera/quantize/quantized_layers/linear.py` · L25-L68](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_layers/linear.py#L25-L68) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        self.q_config = q_config
        if q_config is None:
            self.bypass = True
        else:
            self.bypass = q_config.get("bypass", False)
            self.is_ptq = q_config.get("is_ptq", False)

            self._w_is_quantized = False

            self.A = None
            self.B = None

            x_quantizer_config = deepcopy(q_config["x_quantizer"])
            w_quantizer_config = deepcopy(q_config["w_quantizer"])

            self.x_quantizer = partial(
                get_quantizer(x_quantizer_config.pop("name")), **x_quantizer_config
            )
            self.w_quantizer = partial(
                get_quantizer(w_quantizer_config.pop("name")), **w_quantizer_config
            )

            if self.bias is not None:
                b_quantizer_config = deepcopy(
                    q_config.get("b_quantizer", q_config["x_quantizer"])
                )
                self.b_quantizer = partial(
                    get_quantizer(b_quantizer_config.pop("name")), **b_quantizer_config
                )

            A_out_quantizer_config = deepcopy(
                q_config.get("A_out_quantizer", q_config["x_quantizer"])
            )
            B_out_quantizer_config = deepcopy(
                q_config.get("B_out_quantizer", q_config["x_quantizer"])
            )
            self.A_out_quantizer = partial(
                get_quantizer(A_out_quantizer_config.pop("name")),
                **A_out_quantizer_config
            )
            self.B_out_quantizer = partial(
                get_quantizer(B_out_quantizer_config.pop("name")),
                **B_out_quantizer_config
            )
```

[`src/qera/approximate.py` · L169-L182](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/approximate.py#L169-L182) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def attach_AB(model, layers_to_approximate, AB_dict: dict[str, torch.Tensor]):
    for layer_name in layers_to_approximate:
        A = AB_dict[layer_name + ".A"]
        B = AB_dict[layer_name + ".B"]

        layer: torch.nn.Linear = get_layer_by_name(model, layer_name)
        device = layer.weight.device
        dtype = layer.weight.dtype
        A = A.to(dtype).to(device)
        B = B.to(dtype).to(device)
        layer.A = torch.nn.Parameter(A)
        layer.B = torch.nn.Parameter(B)

    return model
```

A configured layer defaults to `bypass=False` and uses the YAML’s `is_ptq=True`. Initialize the weight flag to false and both factors to `None`. Construct the input and weight quantizers from deep copies. The bias uses its explicit bypass, while both intermediate quantizers default to the input bypass. For each exact module key, cast each factor to the destination weight dtype and device and wrap it as a parameter. The CPU dictionary from a fresh fit retains its FP32 values.

**Comparison** Matches the separate factor layout. Runtime uses BF16 copies, which can change the product. Layer bypass would skip the entire correction. Quantizer bypass here means an identity operation inside the active layer.

### 30 · Enter the no-gradient inference path

**Main body** §4.1 names the downstream evaluation harness. The main body does not specify the import chain, gradient context, batch wrapper or save ordering.

**Code**

[`src/qera/ptq_pipeline.py` · L19](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L19) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from .evaluate import evaluate_perplexity, evaluate_harness_downstream
```

[`src/qera/evaluate/__init__.py` · L1-L2](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/evaluate/__init__.py#L1-L2) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from .evaluate_lm import evaluate_perplexity
from .harness_evaluate import evaluate_harness_downstream, harness_make_table
```

[`src/qera/evaluate/harness_evaluate.py` · L3-L8](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/evaluate/harness_evaluate.py#L3-L8) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
from lm_eval.models.huggingface import HFLM
from lm_eval.evaluator import (
    simple_evaluate as _simple_evaluate,
)  # as evaluate_harness_downstream
from lm_eval.utils import make_table as harness_make_table
from lm_eval.tasks import TaskManager
```

[`.gitmodules` · L1-L3](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/.gitmodules#L1-L3) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```text
[submodule "submodules/lm-evaluation-harness"]
	path = submodules/lm-evaluation-harness
	url = git@github.com:ChengZhang-98/lm-evaluation-harness.git
```

[`src/lm_eval` · L1](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/lm_eval#L1) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```text
../submodules/lm-evaluation-harness/lm_eval
```

[`src/qera/ptq_pipeline.py` · L410](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L410) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if not disable_perplexity_eval:
```

[`src/qera/ptq_pipeline.py` · L445-L453](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L445-L453) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if not disable_lm_eval:
        logger.info("🚀 Evaluating lm-eval downstream tasks...")
        lm_eval_results = evaluate_harness_downstream(
            model,
            tasks=lm_eval_tasks,
            num_fewshot=lm_eval_num_fewshot,
            use_cache=None,
            batch_size=lm_eval_batch_size,
        )
```

[`src/qera/evaluate/harness_evaluate.py` · L13-L15](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/evaluate/harness_evaluate.py#L13-L15) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
@torch.no_grad()
def evaluate_harness_downstream(
    model,
```

[`src/qera/evaluate/harness_evaluate.py` · L38-L59](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/evaluate/harness_evaluate.py#L38-L59) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    random_seed: int = 0,
    numpy_random_seed: int = 1234,
    torch_random_seed: int = 1234,
    fewshot_random_seed: int = 1234,
):
    model.eval()
    model = HFLM(model)
    if task_manager is None:
        QERA_HARNESS_TASK_DIR = QERA_SRC_DIR.parent.joinpath("qera_harness_tasks")
        task_manager = TaskManager(
            verbosity=verbosity,
            include_path=QERA_HARNESS_TASK_DIR.absolute().as_posix(),
            include_defaults=True,
        )
    results = _simple_evaluate(
        model,
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        max_batch_size=max_batch_size,
        device=device,
        use_cache=use_cache,
```

[`src/qera/evaluate/harness_evaluate.py` · L70-L80](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/evaluate/harness_evaluate.py#L70-L80) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        apply_chat_template=apply_chat_template,
        fewshot_as_multiturn=fewshot_as_multiturn,
        gen_kwargs=gen_kwargs,
        task_manager=task_manager,
        verbosity=verbosity,
        predict_only=predict_only,
        random_seed=random_seed,
        numpy_random_seed=numpy_random_seed,
        torch_random_seed=torch_random_seed,
        fewshot_random_seed=fewshot_random_seed,
    )
```

The command disables the separate post-quantization loss loop and leaves the harness call enabled. Its wrapper enters `no_grad`, sets evaluation mode, constructs `HFLM(model)` and passes the task manager, requested zero-shot setting, automatic batch size and evaluation seeds to the harness. Its `use_cache=None` argument belongs to the evaluator. Decoder cache handling is separate. A direct caller must also disable gradients for the first in-place copy into a leaf weight. Calling `eval()` alone leaves gradient tracking unchanged.

**Comparison** This wrapper is a release choice. The `src/lm_eval` block is the Git symlink target. The pinned submodule is empty locally. Without a separate compatible installation the eager import can fail before argument parsing. Harness-internal calls and the eventual save are unverified.

### 31 · Decode a weight once and add the two-stage correction

**Main body** §3.1, Eq. (5), gives $\widetilde y=x(\widetilde W+AB)$. By distributivity this is $x\widetilde W+(xA)B$ for unchanged $x,A,B$ in exact arithmetic.

**Code**

[`src/qera/quantize/quantized_layers/linear.py` · L70-L87](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_layers/linear.py#L70-L87) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def forward(self, x):
        if self.bypass:
            return F.linear(x, self.weight, self.bias)
        else:
            if self.is_ptq:
                x = self.x_quantizer(x)
                if not self._w_is_quantized:
                    self.weight.copy_(self.w_quantizer(self.weight))
                    if self.bias is not None:
                        self.bias.copy_(self.b_quantizer(self.bias))
                    self._w_is_quantized = True
                out = F.linear(x, self.weight, self.bias)
                if self.A is not None and self.B is not None:
                    xA = self.A_out_quantizer(torch.matmul(x, self.A))
                    xAB = self.B_out_quantizer(torch.matmul(xA, self.B))
                    return out + xAB
                else:
                    return out
```

Every invocation first applies the input bypass on the PTQ branch. On the first call only, quantize the current weight with steps 17–19, overwrite it by `copy_`, do the same for a present bias with its bypass, and set the flag. Later forwards reuse the decoded weight. Compute `F.linear` on that weight and optional bias. If both factors exist, multiply the same input by $A$, pass through the first output bypass, multiply by $B$, pass through the second bypass, then add. Otherwise return just the base result.

**Comparison** Matches Eq. (5) with a single optional bias in real arithmetic. The distinct BF16 products and final addition preserve a specific rounding order. Folding $AB$ into the weight first, requantizing the sum or replacing the input between paths can change the result.

### 32 · Normalize the block input, project Q/K/V and position the heads

**Main body** §3.1, Eq. (5), specifies the corrected projections. The main body supplies no decoder-level equations for pre-normalization, reshaping, positional phases or cache updates.

**Code**

[`src/qera/models/llama_decoder.py` · L266-L281](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L266-L281) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
```

[`src/qera/models/llama_decoder.py` · L110-L151](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L110-L151) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            raise NotImplementedError("Pretraining with TP > 1 is not supported yet.")
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.45 `position_ids` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
```

Keep a residual copy and apply the input RMS norm. Feed the common normalized tensor into three instances of step 31. Reshape and transpose to $[\text{batch},H,T,D]$ for queries and $[\text{batch},H_v,T,D]$ for keys and values. Reject `pretraining_tp > 1`. Use the supplied cosine/sine tuple when available. Otherwise generate it from values and position IDs. Rotate queries and keys. If a cache object exists, update it at the layer index with rotated keys and unrotated values before repeating each KV head $H/H_v$ times.

**Comparison** The three projections use exactly the shared input assumed in calibration. Cache update is conditional on the object’s presence. The release adds no KV quantization. Transformers supplies the external RoPE and cache routines.

### 33 · Resolve the two attention products

**Main body** §3.1, Eq. (5), corrects weights. The main body does not say how to quantize the two activation-by-activation attention products in this script.

**Code**

[`experiments/configs/w-only-uniform-rank.yaml` · L59-L64](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/configs/w-only-uniform-rank.yaml#L59-L64) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```yaml
  default-matmul:
    name: flexible
    x_quantizer:
      name: bypass
    w_quantizer:
      name: bypass
```

[`src/qera/quantize/quantized_functions/__init__.py` · L3-L6](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_functions/__init__.py#L3-L6) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
QUANTIZED_FUNCTION_MAP = {
    "matmul": {
        "flexible": matmul_flexible,
    },
```

[`src/qera/quantize/quantized_functions/__init__.py` · L13-L16](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_functions/__init__.py#L13-L16) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_quantized_func(op: str, q_config: str):
    assert op in QUANTIZED_FUNCTION_MAP, f"Unsupported quantized op: {op}"
    assert q_config["name"] in QUANTIZED_FUNCTION_MAP[op], f"Unsupported quantized config: {q_config}"
    return QUANTIZED_FUNCTION_MAP[op][q_config["name"]]
```

[`src/qera/quantize/quantized_functions/matmul.py` · L9-L29](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/quantize/quantized_functions/matmul.py#L9-L29) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
MATMUL_MAP = {"matmul": torch.matmul, "bmm": torch.bmm}


def generic_matmul_flexible(x, y, q_config, style="matmul"):
    matmul = MATMUL_MAP[style]

    x_quantizer_config = deepcopy(q_config["x_quantizer"])
    w_quantizer_config = deepcopy(q_config["w_quantizer"])

    x_quantizer = partial(get_quantizer(x_quantizer_config.pop("name")), **x_quantizer_config)
    w_quantizer = partial(get_quantizer(w_quantizer_config.pop("name")), **w_quantizer_config)

    x = x_quantizer(x)
    y = w_quantizer(y)

    product = matmul(x, y)
    return product


def matmul_flexible(x, y, q_config):
    return generic_matmul_flexible(x, y, q_config, style="matmul")
```

The two synthetic names from step 27 both resolve to `default-matmul`. Each builds two operand quantizers, applies them independently, then calls `torch.matmul`. Both are bypasses. The key `w_quantizer` on this operation names the second operand, even though that operand is a key or value activation.

**Comparison** The release leaves both products unquantized apart from their tensor dtypes. Applying the projection’s MXINT grid to the second operand here would change attention.

### 34 · Form attention scores and normalize over keys

**Main body** §3.1, Eq. (5), determines the projection outputs only. The main body leaves score scaling, mask slicing, softmax precision and dropout to the model.

**Code**

[`src/qera/models/llama_decoder.py` · L156-L175](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L156-L175) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        kv_seq_len = key_states.size(2)
        query_states = query_states.reshape(bsz * self.num_heads, q_len, self.head_dim)
        key_states = key_states.reshape(bsz * self.num_heads, kv_seq_len, self.head_dim)
        attn_weights = get_quantized_func("matmul", q_config=self.qera_config["matmul_0"])(
            query_states, key_states.transpose(1, 2), q_config=self.qera_config["matmul_0"]
        ) / math.sqrt(self.head_dim)
        attn_weights = attn_weights.reshape(bsz, self.num_heads, q_len, kv_seq_len)
        # fmt: on

        if attention_mask is not None:  # no matter the length, we just slice it
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        attn_weights = nn.functional.dropout(
            attn_weights, p=self.attention_dropout, training=self.training
        )
```

Flatten batch and head axes. Multiply $Q$ by $K^\top$ on the last two axes, divide by $\sqrt D$ and restore $[\text{batch},H,T,T_{\rm kv}]$. If provided, slice the additive mask to the actual key length and add it. Softmax over the last axis in FP32, then cast to the query dtype. Dropout follows the module’s training flag and is inactive during evaluation.

**Comparison** These are release choices. This block consumes the supplied mask. It does not generate a second causal mask from the projected values.

### 35 · Combine values and apply the output correction

**Main body** §3.1, Eq. (5), applies again at the attention output projection. The main body does not specify the exact layout of its input or the optional attention return.

**Code**

[`src/qera/models/llama_decoder.py` · L178-L185](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L178-L185) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        attn_weights = attn_weights.reshape(bsz * self.num_heads, q_len, kv_seq_len)
        value_states = value_states.reshape(
            bsz * self.num_heads, kv_seq_len, self.head_dim
        )
        attn_output = get_quantized_func(
            "matmul", q_config=self.qera_config["matmul_1"]
        )(attn_weights, value_states, q_config=self.qera_config["matmul_1"])
        attn_output = attn_output.reshape(bsz, self.num_heads, q_len, self.head_dim)
```

[`src/qera/models/llama_decoder.py` · L193-L205](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L193-L205) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(bsz, q_len, -1)

        if self.config.pretraining_tp > 1:
            raise NotImplementedError("Pretraining with TP > 1 is not supported yet.")
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
```

Flatten batch and head axes again, multiply the probabilities by the repeated values, restore the head axis and transpose token and head axes. Make the result contiguous, concatenate the heads and send that tensor through the corrected output projection. If attention weights are requested, they remain in flattened $[\text{batch}\cdot H,T,T_{\rm kv}]$ form here. Otherwise the module returns `None` for them.

**Comparison** The output projection follows Eq. (5). Its input depends on all three preceding corrected projections. Its separately measured scale describes that site in the original network.

### 36 · Finish the attention residual, gated MLP and block return

**Main body** §3.1, Eqs. (5) and (9), describe each local map. They impose no recurrence for refitting when earlier quantized projections change its input.

**Code**

[`src/qera/models/llama_decoder.py` · L282-L298](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L282-L298) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs
```

[`src/qera/models/llama_decoder.py` · L42-L48](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/llama_decoder.py#L42-L48) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def forward(self, x):
        if self.config.pretraining_tp > 1:
            raise NotImplementedError("Pretraining with TP > 1 is not supported yet.")
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj
```

Add the first residual, save the sum as the second residual, normalize and send the same normalized input to gate and up. Activate the corrected gate output, multiply pointwise by the corrected up output and apply the corrected down projection. Add the second residual. Return hidden states, then optional attention weights and optional cache in that order. Pass the hidden states on through the remaining blocks and the original final normalization and model head.

**Comparison** This explains the gate/up sharing and the separate down scale. A later projection sees the propagated result of earlier corrections. It receives no new fit for that changed input. Eq. (9) is a local same-input objective.

### 37 · Persist the fitted tensors and reconstruct them on reuse

**Main body** §3.2, Eq. (20), and §3.3, Eq. (22), specify the factors’ mathematical role. The main body defines no serialization format, save point or reload protocol.

**Code**

[`src/qera/ptq_pipeline.py` · L456-L468](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L456-L468) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if output_dir is not None:
        logger.info(f"🚀 Saving results to {output_dir}")

        output_dir.mkdir(parents=True, exist_ok=True)

        if not disable_qera and mse_df is not None:
            # save approximation results
            mse_df.to_csv(output_dir / "approximation_error.csv", index=False)
            # save AB_dict
            AB_dict_path = output_dir / "AB_dict.pt"
            AB_dict = {k: v.cpu() for k, v in AB_dict.items()}
            torch.save(AB_dict, AB_dict_path)
            config["AB_dict"] = AB_dict_path.resolve().as_posix()
```

[`src/qera/ptq_pipeline.py` · L480-L482](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L480-L482) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        # save config
        with open(output_dir / "config.yaml", "w") as f:
            yaml.dump(config, f)
```

[`src/qera/ptq_pipeline.py` · L383-L388](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/ptq_pipeline.py#L383-L388) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        else:
            logger.info(
                "🚀 QERA is enabled and AB_dict is specified. Attaching A & B..."
            )
            AB_dict = torch.load(AB_dict)
            mse_df = None
```

With an output directory, the save block runs after the enabled evaluation calls return. A fresh fit writes the layer diagnostic CSV, then the CPU dictionary to `AB_dict.pt`, and records its absolute path in the configuration saved as `config.yaml`. This PTQ path saves neither the scale matrices nor the decoded base, runtime flags or a merged model. A loaded dictionary sets `mse_df=None` and skips the fresh-fit writes.

**Comparison** Release-only behavior. To consume saved factors, step 04 selects the dictionary and steps 26–36 reconstruct the base and attach casts. The original model and matching quantizer configuration remain necessary. The first forward rebuilds the decoded weight.

## Adapter initialization

### A1 · Select the separate QERA adapter route

**Main body** §2, Eqs. (1)–(3), use a frozen base plus a trainable low-rank update. §4.1 applies Theorem 2 to initialize adapters for both sequence classification and causal language modeling. This is a second use of the solution, outside the PTQ command. The main body does not give the full script argument lists.

**Code**

[`experiments/qpeft/glue/qera.sh` · L8-L16](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/glue/qera.sh#L8-L16) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
task_list=("mrpc" "mnli" "qnli" "rte" "sst2" "cola" "qqp" "stsb")
rank=8
quant_type=fp
quant_bits=4
seed=42
for task in ${task_list[@]}; do
    bash ./adapt_and_glue_train.sh Anonymous-Pineapple/roberta-base $task qera $rank $quant_type $quant_bits $seed
    check_return_value "qera $task"
done
```

[`experiments/qpeft/gsm8k/qera.sh` · L1-L16](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/gsm8k/qera.sh#L1-L16) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
model_name=meta-llama/Llama-2-7b-hf
adapt_init=qera
lora_rank=128
quant_type=fp
quant_bits=4
seed=1
mxint_block_size=32

bash adapt_and_gsm8k_train.sh \
    $model_name \
    $adapt_init \
    $lora_rank \
    $quant_type \
    $quant_bits \
    $seed \
    $mxint_block_size
```

[`experiments/qpeft/slimpajama/qera.sh` · L1-L8](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/slimpajama/qera.sh#L1-L8) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
model_name=meta-llama/Llama-2-7b-hf
task="slim_pajama_100m"
adapter_init="qera"
lora_rank=8
quant_type="fp"
quant_bits=4
seed=42
mxint_block_size=32
```

[`experiments/qpeft/slimpajama/qera.sh` · L12-L18](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/slimpajama/qera.sh#L12-L18) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
bash adapt_and_clm_train.sh $model_name \
    $task \
    $adapter_init \
    $lora_rank \
    $quant_type $quant_bits \
    $seed \
    $mxint_block_size
```

[`adapt_and_save.py` · L4-L12](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/adapt_and_save.py#L4-L12) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
sys.path.append(Path(__file__).parents[0].joinpath("src").as_posix())


from qera.peft_pipeline import adapt_and_save_pipeline
from qera.logging import set_logging_verbosity

if __name__ == "__main__":
    set_logging_verbosity("info")
    adapt_and_save_pipeline()
```

[`src/qera/peft_pipeline.py` · L635-L642](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L635-L642) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    args = parser.parse_args()
    logger.info(f"Arguments\n{pformat(vars(args), sort_dicts=True)}")
    transformers.set_seed(args.seed)

    if args.model_type == "clm":
        adapt_and_save_clm_model(
            args.model_name_or_path,
            adapter_init=args.adapter_init,
```

[`src/qera/peft_pipeline.py` · L664-L668](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L664-L668) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif args.model_type == "cls":
        adapt_and_save_cls_model(
            args.model_name_or_path,
            adapter_init=args.adapter_init,
            output_dir=args.output_dir,
```

The three QERA launchers pass `fp` and four bits. The RoBERTa classification launcher requests rank 8 and seed 42. The two Llama-2-7B launchers request rank 128 with seed 1 for GSM8K and rank 8 with seed 42 for SlimPajama. The separate entry point seeds Transformers and dispatches by model type. The wrappers below invoke it for a fresh adaptation. An existing adaptation directory can cause the wrapper to reuse its earlier files.

**Comparison** Matches §4.1’s use of QERA as initialization. These are script settings. They do not choose the grid, rank or files for steps 01–37.

### A2 · Resolve the calibration and adapter arguments

**Main body** §3.1, after Eq. (9), allows calibration on a pretraining sample. §4.1 specifies QERA-approx for initialization. §5 discusses pretraining versus downstream calibration for the classifier. The main body gives no complete loader recipe.

**Code**

[`experiments/qpeft/glue/adapt_and_glue_train.sh` · L74-L84](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/glue/adapt_and_glue_train.sh#L74-L84) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
if [[ $task_name == "mnli" ]]; then
    num_labels=3
elif [[ $task_name == "stsb" ]]; then
    num_labels=1
else
    num_labels=2
fi
overwrite_adapt_dir=false

max_seq_len=256
lora_alpha=$((lora_rank * 2)) # alpha = 2 * rank
```

[`experiments/qpeft/glue/adapt_and_glue_train.sh` · L89-L108](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/glue/adapt_and_glue_train.sh#L89-L108) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
# qera
qera_num_calibration_samples=256
qera_calibration_batch_size=2
if [[ $quant_bits == 2 ]]; then
    qera_scaling_mode=rxx
else
    qera_scaling_mode=diag
fi
qera_calibration_set_type=pretrain
if [[ $qera_calibration_set_type == "pretrain" ]]; then
    qera_calibration_seq_len=512
else
    qera_calibration_seq_len=$max_seq_len
fi

if [[ $qera_calibration_set_type == "downstream" ]]; then
    task_name_for_calibration=glue,${task_name}_peft
else
    task_name_for_calibration=wikitext2_mlm
fi
```

[`experiments/qpeft/glue/adapt_and_glue_train.sh` · L153-L174](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/glue/adapt_and_glue_train.sh#L153-L174) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
if [[ $adapter_init != "full-finetune" ]]; then
    # if output_dir not exists, create adapted model
    if [[ $overwrite_adapt_dir == "true" || ! -d $adapt_output_dir ]]; then
        conda run -n $env_name --no-capture-output python adapt_and_save.py \
            cls $model_name $adapter_init $adapt_output_dir \
            --qera-calibration-set $task_name_for_calibration \
            --qera-num-calibration-samples $qera_num_calibration_samples \
            --qera-calibration-batch-size $qera_calibration_batch_size \
            --qera-calibration-set-type $qera_calibration_set_type \
            --qera-max-seq-length $qera_calibration_seq_len \
            --qera-scaling-mode $qera_scaling_mode \
            --loftq-num-iters $loftq_num_iters \
            --quant-type $quant_type \
            --quant-bits $quant_bits \
            --device-map cuda \
            --lora-rank $lora_rank \
            --lora-alpha $lora_alpha \
            --num-workers 8 \
            --seed $seed \
            --num-labels $num_labels \
            --mxint-block-size $mxint_block_size \
            --peek-post-init-metrics -ow $other_flags # overwrite the output directory if it exists
```

[`experiments/qpeft/gsm8k/adapt_and_gsm8k_train.sh` · L66-L69](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/gsm8k/adapt_and_gsm8k_train.sh#L66-L69) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
overwrite_adapt_dir=false

max_seq_len=1024
lora_alpha=$((lora_rank * 2))
```

[`experiments/qpeft/gsm8k/adapt_and_gsm8k_train.sh` · L74-L84](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/gsm8k/adapt_and_gsm8k_train.sh#L74-L84) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
# qera
qera_num_calibration_samples=512
qera_calibration_batch_size=2
if [[ $quant_bits == 2 ]]; then
    qera_scaling_mode=rxx
else
    qera_scaling_mode=diag
fi

qera_calibration_seq_len=$max_seq_len
task_name_for_calibration="slim_pajama_100m_peft"
```

[`experiments/qpeft/gsm8k/adapt_and_gsm8k_train.sh` · L120-L140](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/gsm8k/adapt_and_gsm8k_train.sh#L120-L140) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
if [[ $adapter_init != "full-finetune" ]]; then
    # if output_dir not exists, create adapted model
    if [[ $overwrite_adapt_dir == "true" || ! -d $adapt_output_dir ]]; then
        conda run -n $env_name --no-capture-output python adapt_and_save.py \
            clm $model_name $adapter_init $adapt_output_dir \
            --qera-calibration-set $task_name_for_calibration \
            --qera-num-calibration-samples $qera_num_calibration_samples \
            --qera-calibration-batch-size $qera_calibration_batch_size \
            --qera-max-seq-length $qera_calibration_seq_len \
            --qera-scaling-mode $qera_scaling_mode \
            --loftq-num-iters $loftq_num_iters \
            --quant-type $quant_type \
            --quant-bits $quant_bits \
            --device-map auto-balanced \
            --lora-rank $lora_rank \
            --lora-alpha $lora_alpha \
            --lora-dropout 0 \
            --num-workers 16 \
            --seed $seed \
            --mxint-block-size $mxint_block_size \
            -ow # --peek-post-init-metrics # overwrite the output directory if it exists
```

[`experiments/qpeft/slimpajama/adapt_and_clm_train.sh` · L73-L76](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/slimpajama/adapt_and_clm_train.sh#L73-L76) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
overwrite_adapt_dir=false

max_seq_len=1024
lora_alpha=$((lora_rank * 2))
```

[`experiments/qpeft/slimpajama/adapt_and_clm_train.sh` · L81-L90](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/slimpajama/adapt_and_clm_train.sh#L81-L90) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
# qera
qera_num_calibration_samples=512
qera_calibration_batch_size=2
if [[ $quant_bits == 2 ]]; then
    qera_scaling_mode=rxx
else
    qera_scaling_mode=diag
fi

qera_calibration_seq_len=$max_seq_len
```

[`experiments/qpeft/slimpajama/adapt_and_clm_train.sh` · L104-L106](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/slimpajama/adapt_and_clm_train.sh#L104-L106) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
elif [[ $task_name == "slim_pajama_100m" ]]; then
    task_name_for_calibration="slim_pajama_100m_peft"
    dataset_flags_for_train="--dataset_name iankur/SlimPajama-100M"
```

[`experiments/qpeft/slimpajama/adapt_and_clm_train.sh` · L149-L168](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/experiments/qpeft/slimpajama/adapt_and_clm_train.sh#L149-L168) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```bash
if [[ $adapter_init != "full-finetune" ]]; then
    # if output_dir not exists, create adapted model
    if [[ $overwrite_adapt_dir == "true" || ! -d $adapt_output_dir ]]; then
        conda run -n $env_name --no-capture-output python adapt_and_save.py \
            clm $model_name $adapter_init $adapt_output_dir \
            --qera-calibration-set $task_name_for_calibration \
            --qera-num-calibration-samples $qera_num_calibration_samples \
            --qera-calibration-batch-size $qera_calibration_batch_size \
            --qera-max-seq-length $qera_calibration_seq_len \
            --qera-scaling-mode $qera_scaling_mode \
            --loftq-num-iters $loftq_num_iters \
            --quant-type $quant_type \
            --quant-bits $quant_bits \
            --device-map auto-balanced \
            --lora-rank $lora_rank \
            --lora-alpha $lora_alpha \
            --num-workers 16 \
            --seed $seed \
            --mxint-block-size $mxint_block_size \
            -ow # overwrite the output directory if it exists
```

[`src/qera/peft_pipeline.py` · L608](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L608) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    parser.add_argument("--lora-dropout", type=float, default=0.1, help="Default: 0.1")
```

All three set $\alpha=2k$ and select `diag` at four bits. The classification script uses WikiText-2 masked-language-model inputs, 256 blocks of 512, batches of two, eight workers, and one, three or two classifier outputs for STS-B, MNLI or other tasks respectively. Both causal scripts use the 100M SlimPajama subset, 512 blocks of 1,024, batches of two and 16 workers. GSM8K overrides LoRA dropout to zero. The SlimPajama command leaves the 0.1 default. The wrappers’ two-bit `rxx` switch is inactive here.

**Comparison** Matches the Theorem 2 choice for the three shown invocations. The identifiers, block counts, seeds and adapter settings are release choices. No PTQ factor dictionary crosses into this route.

### A3 · Build the two calibration streams

**Main body** §3.1, Eq. (9), leaves tokenization, masking and grouping unspecified. §5’s discussion of calibration for QPEFT supplies no algorithm for batching these inputs.

**Code**

[`src/qera/datasets/__init__.py` · L33-L36](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/__init__.py#L33-L36) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif name == "slim_pajama_100m_peft":
        return get_raw_data_module_slimpajama_6b_peft("iankur/SlimPajama-100M")
    elif name == "wikitext2_mlm":
        return get_raw_data_module_wikitext2_mlm()
```

[`src/qera/datasets/__init__.py` · L128-L135](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/__init__.py#L128-L135) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif name in ["slim_pajama_6b_peft", "slim_pajama_1b_peft", "slim_pajama_600m_peft", "slim_pajama_100m_peft"]:
        return preprocess_data_module_slimpajama_6b_peft(
            raw_dataset_dict,
            tokenizer=tokenizer,
            max_length=max_length,
            num_proc=num_proc,
            overwrite_cache=overwrite_cache,
        )
```

[`src/qera/datasets/__init__.py` · L147-L154](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/__init__.py#L147-L154) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif name == "wikitext2_mlm":
        return preprocess_data_module_wikitext2_mlm(
            raw_dataset_dict,
            tokenizer=tokenizer,
            max_length=max_length,
            num_proc=num_proc,
            overwrite_cache=overwrite_cache,
        )
```

[`src/qera/datasets/__init__.py` · L168-L179](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/__init__.py#L168-L179) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    raw_data_module = get_raw_data_module(name)
    data_module = preprocess_data_module_for_peft(
        raw_data_module,
        name=name,
        tokenizer=tokenizer,
        pad_to_max_length=pad_to_max_length,
        max_length=max_length,
        num_proc=num_workers,
        model_config=model_config,
        overwrite_cache=overwrite_cache,
    )
    return data_module
```

[`src/qera/datasets/wikitext2_mlm.py` · L5-L7](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/wikitext2_mlm.py#L5-L7) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_raw_data_module_wikitext2_mlm() -> hf_datasets.DatasetDict:
    dataset_dict = hf_datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    return dataset_dict
```

[`src/qera/datasets/wikitext2_mlm.py` · L17-L30](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/wikitext2_mlm.py#L17-L30) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    column_names = raw_dataset_dict["train"].column_names
    text_column_name = "text" if "text" in column_names else column_names[0]

    def tokenize_function(examples):
        return tokenizer(examples[text_column_name], return_special_tokens_mask=True)

    tokenized_datasets = raw_dataset_dict.map(
        tokenize_function,
        batched=True,
        num_proc=num_proc,
        remove_columns=column_names,
        load_from_cache_file=not overwrite_cache,
        desc="Running tokenizer on every text in dataset",
    )
```

[`src/qera/datasets/wikitext2_mlm.py` · L32-L35](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/wikitext2_mlm.py#L32-L35) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
```

[`src/qera/datasets/wikitext2_mlm.py` · L38-L44](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/wikitext2_mlm.py#L38-L44) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        total_length = (total_length // max_length) * max_length
        # Split by chunks of max_len.
        result = {
            k: [t[i : i + max_length] for i in range(0, total_length, max_length)]
            for k, t in concatenated_examples.items()
        }
        return result
```

[`src/qera/datasets/wikitext2_mlm.py` · L46-L54](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/wikitext2_mlm.py#L46-L54) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    tokenized_datasets = tokenized_datasets.map(
        group_texts,
        batched=True,
        num_proc=num_proc,
        load_from_cache_file=not overwrite_cache,
        desc=f"Grouping texts in chunks of {max_length}",
    )

    return tokenized_datasets
```

[`src/qera/datasets/slim_pajama_6b_peft.py` · L5-L7](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama_6b_peft.py#L5-L7) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def get_raw_data_module_slimpajama_6b_peft(dataset_name) -> hf_datasets.DatasetDict:
    dataset_dict = hf_datasets.load_dataset(dataset_name)
    return dataset_dict
```

[`src/qera/datasets/slim_pajama_6b_peft.py` · L18-L29](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama_6b_peft.py#L18-L29) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def tokenizer_function(examples):
        return tokenizer(examples["text"])

    tokenized_dataset_dict = raw_dataset_dict.map(
        tokenizer_function,
        batched=True,
        num_proc=num_proc,
        remove_columns=raw_dataset_dict["train"].column_names,
        load_from_cache_file=not overwrite_cache,
        desc="Tokenizing dataset",
    )
    block_size = max_length
```

[`src/qera/datasets/slim_pajama_6b_peft.py` · L31-L34](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama_6b_peft.py#L31-L34) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
```

[`src/qera/datasets/slim_pajama_6b_peft.py` · L37-L44](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama_6b_peft.py#L37-L44) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result
```

[`src/qera/datasets/slim_pajama_6b_peft.py` · L46-L54](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/datasets/slim_pajama_6b_peft.py#L46-L54) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    preprocessed_dataset_dict = tokenized_dataset_dict.map(
        group_texts,
        batched=True,
        num_proc=num_proc,
        load_from_cache_file=not overwrite_cache,
        desc="Grouping texts",
    )

    return preprocessed_dataset_dict
```

The adapter loader preprocesses the dataset without the PTQ prefix cut. Tokenize each text separately and concatenate token lists per map batch. Keep only complete blocks, including dropping a whole group if shorter than one block. For classification, request a special-token mask for the masking collator. The causal stream copies input IDs to labels. Dataset mapping permits cache reuse unless explicitly overridden.

**Comparison** Release-only choices. These streams differ from the double-newline join before tokenization in step 08. They determine the input moments even when the downstream task and model are held fixed.

### A4 · Collect the input RMS for causal adapters

**Main body** §3.3, Eq. (23), uses the same uncentered channel RMS. §4.1 specifies decoder-only adapter initialization without fixing the exact model call or collator.

**Code**

[`src/qera/peft_pipeline.py` · L89-L104](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L89-L104) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if adapter_init == "qera" or (peek_post_init_metrics and adapter_init != "lora"):
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name_or_path, _attn_implementation="eager"
        )
        model.eval()
        if "cuda" in device_map:
            model.to(device_map)
        else:
            if hasattr(model, "tie_weights"):
                model.tie_weights()
            device_map = create_device_map(model, device_map)
            model = dispatch_model(model, device_map)
```

[`src/qera/peft_pipeline.py` · L107-L139](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L107-L139) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        data_collator = transformers.default_data_collator
        if adapter_init == "qera":
            layers_to_register_and_share = find_layers_to_register_scale_hook(model)
            profiler_factory = register_scale_hooks(
                model,
                layers_to_register_and_share,
                mode=qera_scaling_mode,
                torch_dtype=torch.float32,
            )
        calibration_datamodule = get_data_module_for_peft(
            qera_calibration_set,
            tokenizer=tokenizer,
            model_config=None,
            pad_to_max_length=None,
            max_length=qera_max_seq_length,
            num_workers=num_workers,
            overwrite_cache=overwrite_dataset_cache,
        )
        calibration_dataloader = DataLoader(
            calibration_datamodule["train"],
            batch_size=qera_calibration_batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=data_collator,
        )
        start = time.time()
        profile_outputs = evaluate_perplexity(
            model,
            eval_dataloader=calibration_dataloader,
            num_samples=qera_num_calibration_samples,
            progress_bar=True,
            description="Pretrained model profiling",
        )
```

[`src/qera/peft_pipeline.py` · L141-L144](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L141-L144) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        if adapter_init == "qera":
            profiler_factory.remove_all_hooks()
            scale_dict = profiler_factory.get_scale_dict(progress_bar=True)
            share_scales(scale_dict, layers_to_register_and_share)
```

Load the original causal LM with eager attention and library-default loading dtype. Supply EOS if the tokenizer has no pad ID. With the selected balanced map, tie weights when available and dispatch. Use the default collator and unshuffled train loader. Reuse the Llama sharing groups, FP32 diagonal hook, no-gradient forward loop and scale finalization of steps 06, 09, 10, 12 and 14. A full run of this loader would make 256 calibration forwards.

**Comparison** The same estimator is used. The adapter route changes the calibration data and model loader. Its hooks explicitly request FP32 even though model loading omits a dtype argument.

### A5 · Collect the input RMS for classification adapters

**Main body** §3.3, Eq. (23), and §4.1 cover the diagonal statistic and encoder use. The main body does not specify hook sharing, random masking or how labels are removed.

**Code**

[`src/qera/peft_pipeline.py` · L312-L313](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L312-L313) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    PAD_TO_MAX_LENGTH = True
    MLM_PROBABILITY = 0.15
```

[`src/qera/peft_pipeline.py` · L351-L362](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L351-L362) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if adapter_init == "qera" or (peek_post_init_metrics and adapter_init != "lora"):
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name_or_path, use_fast=False
        )

        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, _attn_implementation="eager"
        )
        model.eval()

        if "cuda" in device_map:
            model.to(device_map)
```

[`src/qera/peft_pipeline.py` · L369-L398](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L369-L398) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        if qera_calibration_set_type == "downstream":
            data_collator = transformers.default_data_collator
        else:
            data_collator = transformers.DataCollatorForLanguageModeling(
                tokenizer=tokenizer, mlm=True, mlm_probability=MLM_PROBABILITY
            )
        if adapter_init == "qera":
            layers_to_register_and_share = find_layers_to_register_scale_hook(model)
            profiler_factory = register_scale_hooks(
                model,
                layers_to_register_and_share,
                mode=qera_scaling_mode,
                torch_dtype=torch.float32,
            )
        calibration_datamodule = get_data_module_for_peft(
            qera_calibration_set,
            tokenizer=tokenizer,
            model_config=model.config,
            pad_to_max_length=PAD_TO_MAX_LENGTH,
            max_length=qera_max_seq_length,
            num_workers=num_workers,
            overwrite_cache=overwrite_dataset_cache,
        )
        calibration_dataloader = DataLoader(
            calibration_datamodule["train"],
            batch_size=qera_calibration_batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=data_collator,
        )
```

[`src/qera/peft_pipeline.py` · L400-L416](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L400-L416) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        num_samples = 0
        input_device = next(model.parameters()).device
        for i, batch in enumerate(calibration_dataloader):
            with torch.no_grad():
                batch = {
                    k: v.to(input_device) for k, v in batch.items() if k != "labels"
                }
                outputs = model(**batch, output_hidden_states=True)
            last_hidden_states = outputs.hidden_states[-1]
            output_ref.append(last_hidden_states.cpu())
            num_samples += qera_calibration_batch_size
            if num_samples >= qera_num_calibration_samples:
                break
        if adapter_init == "qera":
            profiler_factory.remove_all_hooks()
            scale_dict = profiler_factory.get_scale_dict(progress_bar=True)
            share_scales(scale_dict, layers_to_register_and_share)
```

[`src/qera/models/roberta.py` · L67-L90](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/models/roberta.py#L67-L90) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
def find_layers_to_register_scale_hook_roberta(model: RobertaForSequenceClassification):
    assert isinstance(model, (RobertaForSequenceClassification, RobertaForMaskedLM))
    assert model.config._attn_implementation == "eager"
    layers_to_register = []

    decoder_layer: RobertaLayer
    for decoder_layer in model.roberta.encoder.layer:
        k_name = get_layer_name(model, decoder_layer.attention.self.key)
        q_name = get_layer_name(model, decoder_layer.attention.self.query)
        v_name = get_layer_name(model, decoder_layer.attention.self.value)
        layers_to_register.append(
            dict(target_layer=k_name, layers_sharing_scale=[q_name, v_name])
        )

        o_name = get_layer_name(model, decoder_layer.attention.output.dense)
        layers_to_register.append(dict(target_layer=o_name, layers_sharing_scale=[]))

        fc1_name = get_layer_name(model, decoder_layer.intermediate.dense)
        layers_to_register.append(dict(target_layer=fc1_name, layers_sharing_scale=[]))

        fc2_name = get_layer_name(model, decoder_layer.output.dense)
        layers_to_register.append(dict(target_layer=fc2_name, layers_sharing_scale=[]))

    return layers_to_register
```

Load the slow tokenizer and original eager classifier on CUDA. In pretraining mode use the language-modeling collator with random masking probability 0.15. Send the corrupted inputs to the model without labels. Count by nominal batch size, stopping at 256 or exhaustion. The captured final hidden states are separate from the hook statistics. In each encoder layer share the key-input scale with query and value. Give the attention output dense, intermediate dense and final output dense layers their own scales.

**Comparison** The diagonal formula matches Eq. (23). The samples are the actual masked-input activations. Random masking and the seed can therefore change the stored initialization.

### A6 · Construct the four-bit base and adapter modules

**Main body** §2, Eqs. (2)–(3), and §4.1 require a quantized base paired with an adapter. §3.2, after Eq. (20), permits the chosen quantizer. The main body does not prescribe this serialization dtype, target pattern or library configuration.

**Code**

[`requirements.txt` · L21](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/requirements.txt#L21) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```text
peft>=0.2.0
```

[`requirements.txt` · L31](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/requirements.txt#L31) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```text
bitsandbytes==0.43.2
```

[`src/qera/peft_pipeline.py` · L66-L74](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L66-L74) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if lora_target_modules is None:
        lora_target_modules = "all-linear"
        logger.warning(
            f" ⚠️ Defaulting lora_target_modules to {lora_target_modules}, which automatically selects all linear layers except for lm_head"
        )
    if lora_modules_to_save is None:
        logger.warning(
            f" ⚠️ Defaulting lora_modules_to_save to 'None'. LM head will not be quantized."
        )
```

[`src/qera/peft_pipeline.py` · L148-L164](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L148-L164) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    bnb_config = None
    if adapter_init in ["qlora", "loftq", "qera"] and (
        quant_type in ["nf", "fp"] and quant_bits == 4
    ):
        bnb_4bit_use_double_quant = quant_bits == 4
        bnb_quant_type_4bit = "nf4" if quant_type == "nf" else "fp4"
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=bnb_quant_type_4bit,
            # bnb_4bit_quant_storage=torch.bfloat16,  # !: uint8 will not work with qLoRA + FSDP; However, BitsAndBytes save_pretrained and load_pretrained do not work with storage_type=torch.bfloat16
            bnb_4bit_quant_storage=torch.uint8,
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name_or_path, quantization_config=bnb_config
        )
```

[`src/qera/peft_pipeline.py` · L172-L190](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L172-L190) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    model.eval()
    lora_target_modules_ = lora_target_modules
    # fmt: off
    if isinstance(lora_target_modules, (list, tuple)) and len(lora_target_modules) == 1 and lora_target_modules[0] == "all-linear":
        lora_target_modules_ = "all-linear"
    # fmt: on

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=True,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules_,
        init_lora_weights=True,
        modules_to_save=lora_modules_to_save,
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.eval()
```

[`src/qera/peft_pipeline.py` · L211-L217](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L211-L217) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif adapter_init == "qera":
        if quant_bits == 4 and quant_type in ["nf", "fp"]:
            start = time.time()
            error_dict = replace_lora_weights_qera_4bit(
                peft_model, scale_dict=scale_dict
            )
            elapsed = time.time() - start + calibration_time
```

[`src/qera/peft_pipeline.py` · L318-L319](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L318-L319) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        elif "roberta" in model_name_or_path.lower():
            lora_target_modules = r"roberta\.encoder\.layer\.\d+\.(attention\.self\.(query|key|value)|(attention\.output\.dense)|(intermediate\.dense)|(output\.dense))"
```

[`src/qera/peft_pipeline.py` · L327-L331](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L327-L331) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if lora_modules_to_save is None:
        if "deberta" in model_name_or_path.lower():
            lora_modules_to_save = ["pooler.dense", "classifier"]
        elif "roberta" in model_name_or_path.lower():
            lora_modules_to_save = ["classifier"]
```

[`src/qera/peft_pipeline.py` · L419-L436](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L419-L436) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    bnb_config = None
    if adapter_init in ["qlora", "loftq", "qera"] and (
        quant_type in ["nf", "fp"] and quant_bits == 4
    ):
        bnb_4bit_use_double_quant = quant_bits == 4
        bnb_quant_type_4bit = "nf4" if quant_type == "nf" else "fp4"
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=bnb_quant_type_4bit,
            # bnb_4bit_quant_storage=torch.bfloat16,  # !: uint8 will not work with qLoRA + FSDP; However, BitsAndBytes save_pretrained and load_pretrained do not work with storage_type=torch.bfloat16
            bnb_4bit_quant_storage=torch.uint8,
            llm_int8_skip_modules=lora_modules_to_save,  # https://github.com/huggingface/peft/issues/1720
        )
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path, quantization_config=bnb_config, num_labels=num_labels
        )
```

[`src/qera/peft_pipeline.py` · L452-L463](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L452-L463) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=True,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        target_modules=lora_target_modules_,
        init_lora_weights=True,
        modules_to_save=lora_modules_to_save,
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.eval()
```

[`src/qera/peft_pipeline.py` · L484-L490](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L484-L490) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    elif adapter_init == "qera":
        if quant_bits == 4 and quant_type in ["nf", "fp"]:
            start = time.time()
            error_dict = replace_lora_weights_qera_4bit(
                peft_model, scale_dict=scale_dict
            )
            elapsed = time.time() - start + calibration_time
```

The `fp` argument selects bitsandbytes FP4. Use double quantization, BF16 compute and unsigned byte storage. The causal model selects `all-linear` with the language head excluded by the intended PEFT convention. The RoBERTa regex limits adapters to encoder attention Q/K/V and the three dense modules. Keep its classifier out of quantization and in `modules_to_save`. Build initially populated LoRA modules in inference mode, with task-specific rank, alpha and dropout. Set evaluation mode and call the QERA four-bit replacement function.

**Comparison** This realizes the paper’s decoded base through a different backend. Bitsandbytes supplies the actual FP4 format and quantization state. The explicit MXINT decoder in steps 17–19 does not enter these calls.

### A7 · Pair each packed layer with its original tensor

**Main body** §3.2, Eq. (12), and §3.3, Eq. (24), require the difference between the source and the decoded base. The main body does not specify how to retrieve them from a PEFT model.

**Code**

[`src/qera/fine_tuning/initialization.py` · L3-L5](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/fine_tuning/initialization.py#L3-L5) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
import bitsandbytes as bnb
from peft.utils.loftq_utils import _SafetensorLoader, NFQuantizer
from peft.tuners.lora import Linear4bit
```

[`src/qera/fine_tuning/initialization.py` · L358-L395](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/fine_tuning/initialization.py#L358-L395) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
@torch.no_grad()
def replace_lora_weights_qera_4bit(
    peft_model,
    scale_dict: dict[str, torch.Tensor],
    model_path=None,
    adapter_name="default",
    compute_device=None,
):
    prefix = "base_model.model."
    safetensor_loader = _SafetensorLoader(peft_model, model_path)

    named_modules = {name: module for name, module in peft_model.named_modules()}

    error_dict = {}

    for name, module in tqdm.tqdm(
        named_modules.items(), desc="Replacing LoRA adapter (QERA+)"
    ):
        if not isinstance(module, Linear4bit):
            continue
        if not name.startswith(prefix):
            raise TypeError(f"Not peft model")

        name = name[len(prefix) :]
        ori_weight = safetensor_loader.get_tensor(name + ".weight")
        scale = scale_dict[name]
        reduced_rank = module.r[adapter_name]
        lora_layer_scaling = module.scaling[adapter_name]

        lora_A, lora_B, qweight, error_f_norm = init_lora_qera_4bit(
            qweight=module.weight,
            weight=ori_weight,
            scale=scale,
            reduced_rank=reduced_rank,
            compute_device=(
                module.weight.device if compute_device is None else compute_device
            ),
        )
```

[`src/qera/fine_tuning/initialization.py` · L328-L345](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/fine_tuning/initialization.py#L328-L345) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    assert scale.ndim in [1, 2]
    assert scale.shape[0] == weight.shape[1]
    compute_device = qweight.data.device if compute_device is None else compute_device

    if scale.ndim == 1:
        scale = torch.diag(scale)

    quant_state = qweight.quant_state
    dequantized_weight = bnb.functional.dequantize_4bit(qweight.data, quant_state)

    dequantized_weight = dequantized_weight.to(
        device=compute_device, dtype=torch.float32
    )
    weight = weight.to(device=compute_device, dtype=torch.float32)
    scale = scale.to(device=compute_device, dtype=torch.float32)

    residual = weight - dequantized_weight
    residual_scaled = residual @ scale
```

Iterate over PEFT `Linear4bit` modules only. Require and strip the `base_model.model.` prefix. Use the suffix to fetch the original safetensor weight and the calibration scale. Read the adapter’s rank and multiplier. Convert the scale vector to a diagonal matrix. Decode the **existing** packed tensor with its own quantization state. Move the decoded and original weights and the scale to the compute device in FP32. In PyTorch layout form $(W^\top-\widetilde W^\top)S$.

**Comparison** For diagonal $S$, this is exactly the transpose of Eq. (24)’s $S(W-\widetilde W)$. No second quantization of the original weight is needed to estimate the adapter residual.

### A8 · Decompose the transposed residual and undo scaling

**Main body** §3.3, Eqs. (22)–(24), retain the top $k$ singular terms and remove the input scale. Transposing the displayed product for symmetric $S$ gives $C_k^\top=V_k\Sigma_k U_k^\top S^{-1}$.

**Code**

[`src/qera/fine_tuning/initialization.py` · L316-L321](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/fine_tuning/initialization.py#L316-L321) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    U, S, Vh = svd(residual_scaled)
    L = U @ sqrt(S)[:, :rank]  # L.shape = (out_dim, rank)
    R = sqrt(S)[:rank, :] @ Vh @ scale^-1 # R.shape = (rank, in_dim)

    lora_A = R # lora_A.shape = (rank, in_dim)
    lora_B = L # lora_B.shape = (out_dim, rank)
```

[`src/qera/fine_tuning/initialization.py` · L288-L300](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/fine_tuning/initialization.py#L288-L300) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
@torch.no_grad()
def _low_rank_decomposition_qera(x: torch.Tensor, reduced_rank: int):
    assert x.ndim == 2
    # U, S, Vh = torch.linalg.svd(x, full_matrices=True)
    # L = U[:, :reduced_rank] @ torch.diag(S[:reduced_rank])
    # R = Vh[:reduced_rank, :]

    # it seems full_matrices=False is more accurate
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    L = U @ torch.diag(S)[:, :reduced_rank]
    R = Vh[:reduced_rank, :]

    return L, R
```

[`src/qera/fine_tuning/initialization.py` · L347-L355](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/fine_tuning/initialization.py#L347-L355) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    torch.cuda.empty_cache()
    L, R_ = _low_rank_decomposition_qera(residual_scaled, reduced_rank)

    R = torch.linalg.solve(scale, R_.T).T

    error_f_norm = torch.linalg.norm(residual - L @ R_, ord="fro").cpu().item()

    lora_A, lora_B = R, L
    return lora_A, lora_B, qweight, error_f_norm
```

Here the helper uses a reduced SVD. It computes $L=U'\operatorname{diag}(\sigma')_{:,1:k}$ and $R'=(V'^\top)_{1:k,:}$ from the transposed scaled matrix, then solves $SR^\top=R'^\top$. Return $R$ as the LoRA A weight and $L$ as the unscaled LoRA B weight. The executable split puts the singular values in $L$ despite the calling function’s square-root split in its docstring. No PTQ epsilon fallback is called. The separate diagnostic uses $LR'$ before scale removal and does not set either weight.

**Comparison** For invertible diagonal $S$, $LR$ implements Eq. (22) transposed, up to the SVD basis. A singular solve can fail directly here. The factors have shapes $[k,m]$ and $[n,k]$ in this storage convention.

### A9 · Remove the adapter multiplier and save initialization

**Main body** §2, Eqs. (1)–(3), and §4.1 use $AB$ as the effective initial correction. The main body does not specify how PEFT’s scaling or two-directory storage affects this assignment.

**Code**

[`src/qera/fine_tuning/initialization.py` · L398-L402](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/fine_tuning/initialization.py#L398-L402) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
        module.lora_A[adapter_name].weight.data = lora_A
        module.lora_B[adapter_name].weight.data = lora_B / lora_layer_scaling
        module.weight.data = qweight

    return error_dict
```

[`src/qera/peft_pipeline.py` · L259-L265](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L259-L265) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(output_dir / "adapter")
    logger.info(f"Adapter saved to {output_dir / 'adapter'}")

    base_model = peft_model.unload()
    base_model.save_pretrained(output_dir / "base_model")
    logger.info(f"Base model saved to {output_dir / 'base_model'}")
```

[`src/qera/peft_pipeline.py` · L519-L528](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L519-L528) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    if peek_post_init_metrics and adapter_init != "lora":
        num_samples = 0
        peft_model.eval()
        post_init_outputs = []
        input_device = next(peft_model.parameters()).device
        for i, batch in enumerate(calibration_dataloader):
            batch = {k: v.to(input_device) for k, v in batch.items() if k != "labels"}
            with torch.no_grad():
                outputs = peft_model(**batch, output_hidden_states=True)
            last_hidden_states = outputs.hidden_states[-1]
```

[`src/qera/peft_pipeline.py` · L538-L544](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L538-L544) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(output_dir / "adapter")
    logger.info(f"Adapter saved to {output_dir / 'adapter'}")

    base_model = peft_model.unload()
    base_model.save_pretrained(output_dir / "base_model")
    logger.info(f"Base model saved to {output_dir / 'base_model'}")
```

[`src/qera/peft_pipeline.py` · L691-L693](https://github.com/ChengZhang-98/QERA/blob/bd7fc86a2e44d41f95b9b0421f27f5624dd37064/src/qera/peft_pipeline.py#L691-L693) · `bd7fc86a2e44d41f95b9b0421f27f5624dd37064`

```python
    args_dict = vars(args)
    with open(Path(args.output_dir) / "adapt_and_save_args.yaml", "w") as f:
        yaml.safe_dump(args_dict, f)
```

Assign $R$ to the adapter A weight, $L/c$ to the adapter B weight for the module’s own multiplier $c$, and keep the packed base. The effective update in stored orientation is $c(L/c)R=LR$. Save the adapter first, unload it without merging and save the base separately, then record the arguments. The classifier wrapper also requests a diagnostic forward pass before saving. No diagnostic is used to select the assigned tensors.

**Comparison** Matches the intended initial product when PEFT applies its multiplier. These are initialization files. Subsequent task-specific optimization is outside QERA’s analytical construction and the PTQ inference path.

## Verification and gaps

- **Paper.** The local [ICLR text](https://openreview.net/pdf?id=LB5cKhgOTu) has damaged math glyphs and displaced equation numbers. The formulae and the transpose discrepancy in step 24 were checked against [§3 of the authors’ HTML v2](https://arxiv.org/html/2410.06040v2#S3). The OpenReview PDF endpoint returned a browser challenge. No paper-side claim relies on an appendix.
- **Source.** The tracked files used for these steps were read from the commit above. The trace covers the supplied unchunked TinyLlama command, its full-matrix alternative, the separate 3-bit configuration and the QERA initializers selected by the three four-bit adapter scripts. Other architecture ports, the chunk scheduler, baseline methods and downstream training loops are outside these paths.
- **Local checks.** Isolated functions from this commit were exercised on synthetic CPU tensors with PyTorch 2.8.0, using a pass-through progress iterator. Checks covered diagonal and full moment accumulation, the SciPy square-root helper, scaled rank truncation, both singular-solve branches, group padding, ties and saturation at three and four bits, factor casts, first and repeated forwards, and the transposed adapter product. The full-matrix check called the single-matrix helper directly. The adapter check used a supplied residual. Neither check ran the multiprocessing pool or the external FP4 backend.
- **Execution gaps.** Git pins `submodules/lm-evaluation-harness` to `3823cfec41c016378acbcc8616dd1ac92c15edd4`, but its directory is empty. Transformers and `lm_eval` are also unavailable in the local Python environment. The release pins PyTorch 2.3.0 and Transformers 4.44.2. It does not pin every dependency or the remote model, tokenizer and dataset revisions. Actual token IDs, resolved model configuration, harness behavior, GPU arithmetic, end-to-end saves and exact checkpoint bytes remain unverified.
