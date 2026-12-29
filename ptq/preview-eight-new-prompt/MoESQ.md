# MoESQ · Joint support and value learning for routed experts

**Objective.** Replace each expert’s gate, up and down matrices with paired 4:8 NVFP4 weights. Fit all three against the output of the original expert on the same routed tokens. The router stays fixed. Once a block is compressed, its output determines which inputs the next block must reconstruct.

| Steps | Computation |
|---|---|
| 1–3 | [Objective and input model](#objective-and-input-model) |
| 4–8 | [Calibration sequences and expert ownership](#calibration-sequences-and-expert-ownership) |
| 9–12 | [Block inputs and routing](#block-inputs-and-routing) |
| 13–21 | [SGPTQ initialization](#sgptq-initialization) |
| 22–33 | [Joint refinement](#joint-refinement) |
| 34–37 | [Hard selection and prefix replay](#hard-selection-and-prefix-replay) |
| 38–41 | [Portable checkpoint](#portable-checkpoint) |
| 42–47 | [Serving setup and weight conversion](#serving-setup-and-weight-conversion) |
| 48–54 | [Routed inference](#routed-inference) |

**Sources.** [Hardware-Native Joint Sparse-Quantization for Trillion-Scale Mixture-of-Experts](https://openreview.net/pdf?id=6PlfDcC0PM), ICLR manuscript `6PlfDcC0PM`, main body, especially pp. 3–6. Algorithm 1 is on p. 5, following §3.3. The paper statements use only the main body of the local text at `tmp/ptq_papers/6PlfDcC0PM.txt`. Settings deferred to appendices are identified as unspecified there. The code is from [IST-DASLab/MoESQ](https://github.com/IST-DASLab/MoESQ/tree/584d78c3d24905c24a2574c29317c985328c9fef), local HEAD `584d78c3d24905c24a2574c29317c985328c9fef` ([Apache 2.0](https://github.com/IST-DASLab/MoESQ/blob/584d78c3d24905c24a2574c29317c985328c9fef/LICENSE)). Line numbers refer to Git blobs. In diff excerpts, leading `+` signs belong to the checked-in patch. The added vLLM files credit the vLLM project contributors.

**Scope.** The Qwen3-30B-A3B gate-weighted recipe is the default of `scripts/run_local.sh`. This trace assumes a fresh full run with unmodified YAML and no environment or sweep overrides. It follows the Qwen3 wrapper and its fused-layout variant. Other architectures, baselines and ablations have different paths. Code inspection establishes the calls below. No model run or native kernel trace is available.

**Notation.** Token rows form $X\in\mathbb R^{n\times d}$. A linear layer uses $XW^\top$ with $W\in\mathbb R^{M\times K}$. The intermediate width is $h$, so gate and up each have shape $h\times d$ and down has shape $d\times h$. The token’s router coefficient $w_{te}$ is distinct from the expert’s gate projection. Use $P$ for the number of processes and $\rho_p$ for one of six support patterns.

## Objective and input model

### 1. Choose the reconstruction problem and run

**Main body.** §3.1, Eq. (1), minimizes $\|f(X;W)-f(X;\widetilde W)\|_F^2$ subject to $\widetilde W\in\mathcal S\cap\mathcal Q$. §3.3, Eq. (4), specializes $f$ to a whole expert. §3.4 freezes the router and non-expert parameters. §4.1 identifies Qwen3-30B-A3B and paired 4:8 W4A4 as one target.

**Release code**

`scripts/run_local.sh` · L11–L16 · `584d78c3d24905c24a2574c29317c985328c9fef`

```bash
CONFIG="${CONFIG:-configs/qwen3_30b/ours_gw2.yaml}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false

IFS="," read -r -a _gpus <<< "${CUDA_VISIBLE_DEVICES}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${#_gpus[@]}}"
```

`scripts/run_local.sh` · L21–L24 · `584d78c3d24905c24a2574c29317c985328c9fef`

```bash
torchrun --nnodes=1 --nproc-per-node="${NPROC_PER_NODE}" --master-port="${MASTER_PORT}" \
  main.py --config "${CONFIG}" "$@"

python save_model.py --config "${CONFIG}"
```

`configs/qwen3_30b/ours_gw2.yaml` · L4–L8 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
model:
  name: Qwen/Qwen3-30B-A3B
  device: cuda
  dtype: bfloat16
  dummy: false
```

`configs/qwen3_30b/ours_gw2.yaml` · L24–L30 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
compression:
  prunen: 4
  prunem: 8
  quant_type: nvfp4
  groupsize: 16
  learn_weight_values: true
  fake_quantize_activations: true
```

`configs/qwen3_30b/ours_gw2.yaml` · L40–L43 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
refine:
  enabled: true
  start_layer: 0
  self_attn: false
```

`main.py` · L167–L173 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                else:
                    if GLOBAL_RANK == 0:
                        model.save_prefixes_to_disc(model._layer_prefixes(current_layer)['non_mlp'])

                trainer = CompressionTrainer(model, config, dtype)
                gptq_start = time.time()
                model.get_layer_initialization(trainer, gpt_all, config, logger)
```

`main.py` · L195–L197 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                    train_start = time.time()
                    trainer.train_layer(current_layer, train_all, val_all, logger,
                                        layer_idx=layer_idx, num_layers=num_layers)
```

`src/models/qwen3_moe.py` · L61–L71 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            non_mlp = [
                f"{base}.input_layernorm",
                f"{base}.self_attn",
                f"{base}.mlp.gate",
                f"{base}.post_attention_layernorm"
            ]
            local_expert = [
                f"{base}.mlp.experts.{e}"
                for e in range(self.num_experts)
                if self.sharder.owner(e) == self.rank
            ]
```

`src/models/qwen3_moe.py` · L758–L766 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        for pfx in prefixes:
            module = self.model.get_submodule(pfx)

            sd = module.state_dict(keep_vars=True)
            to_save = {}

            for local_name, tensor in sd.items():
                if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                    if ".expert" in pfx:
```

`src/models/qwen3_moe.py` · L795–L800 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                    else:
                        to_save[f"{pfx}.{local_name}"] = tensor.detach().cpu()

            safe = pfx.replace('.', '_')
            path = os.path.join(self.save_dir, f"{safe}.safetensors")
            safe_save_file(to_save, path)
```

**Computation.** The shell runs one worker on GPU 0 by default, then invokes the exporter separately. Only the routed expert matrices enter the compressor. The saved non-MLP prefixes retain their ordinary tensor values. The fixed path includes attention, normalization, embeddings, output head and router. The student uses fake-quantized activations as well as weights. Step 31 gives the exact local loss.

**Comparison** · *Match.* The target and trainable tensors agree. The main body gives no launcher or device count for this compression run.

### 2. Resolve the model, tokenizer and attention implementation

**Main body.** Algorithm 1, inputs and line 1, takes a model and uses its embedding. §4.1 identifies the source Qwen checkpoint as BF16. The main body does not specify the tokenizer revision, attention backend or framework layout.

**Release code**

`main.py` · L38 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    parser.add_argument('--config', type=str, default='configs/p48_nvfp4_refine_actq.yaml',
```

`main.py` · L341–L359 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    args = parse_args()
    config = load_config(args.config)
    config_dict = normalize_raw_config_dict(yaml.safe_load(open(args.config, 'r')) or {})

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = resolve_device()
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))

    if not dist.is_initialized():
        if world_size > 1:
            dist.init_process_group(backend="nccl", timeout=timedelta(hours=config.distributed.timeout_hours))
            GLOBAL_RANK = dist.get_rank()
        else:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29501")
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            dist.init_process_group(backend="gloo", rank=0, world_size=1)
```

`configs/qwen3_30b/ours_gw2.yaml` · L82–L85 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
wandb:
  enabled: true
  project: moe-sq
  entity: ''
```

`main.py` · L396–L413 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    merged_config_dict = config_dict
    config_source = "local config"
    if config.wandb.enabled and GLOBAL_RANK == 0:
        wandb_kwargs = dict(
            project=config.wandb.project,
            config=config_dict,
        )
        if config.wandb.entity:
            wandb_kwargs["entity"] = config.wandb.entity
        if saved_wandb_id is not None:
            wandb_kwargs["id"] = saved_wandb_id
            wandb_kwargs["resume"] = "must"
        wandb.init(**wandb_kwargs)
        raw_wandb_config = to_plain_data(wandb.config)
        wandb_overrides = {
            k: v for k, v in raw_wandb_config.items()
            if is_known_config_key(config, k)
        }
```

`main.py` · L419–L430 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        merged_config_dict = normalize_raw_config_dict(
            deep_merge_dicts(config_dict, wandb_overrides)
        )
        config_source = "wandb overrides + local config"

    if world_size > 1:
        cfg_list = [merged_config_dict] if GLOBAL_RANK == 0 else [None]
        dist.broadcast_object_list(cfg_list, src=0)
        merged_config_dict = normalize_raw_config_dict(cfg_list[0])

    apply_config_dict(config, merged_config_dict)
    validate_config(config)
```

`main.py` · L469–L471 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    tokenizer = AutoTokenizer.from_pretrained(config.model.name, use_fast=True, trust_remote_code=True)
    per_rank_batch = max(1, config.data.batch_size // world_size)
    model = get_model_wrapper(config.model.name, tokenizer, per_rank_batch, config.data.max_length, device, config.model.dtype, world_size, dummy=config.model.dummy)
```

`src/models/base.py` · L152–L155 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            from huggingface_hub import snapshot_download

            local_dir = snapshot_download(repo_id=model_name, ignore_patterns=["*.bin", "*.pth"])
            return str(Path(local_dir).resolve())
```

`pyproject.toml` · L28–L34 · `584d78c3d24905c24a2574c29317c985328c9fef`

```toml
    "transformers==5.17.0",
    "accelerate>=0.33",
    "datasets>=2.20",
    "safetensors>=0.4",
    "compressed-tensors==0.19.0",
    # Optimizer
    "lion-pytorch>=0.2",
```

`src/utils/utils.py` · L112–L120 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    elif model_type.startswith('qwen3_moe') or 'qwen3' in name_lower:
        # transformers >= 5 fuses Qwen3-MoE experts into 3D params; 4.x keeps a
        # per-expert ModuleList. The layout, not the version string, picks the wrapper.
        from src.models.qwen3_moe_fused import uses_fused_experts
        if uses_fused_experts():
            from src.models.qwen3_moe_fused import Qwen3MoeFusedWrapper
            return Qwen3MoeFusedWrapper(model_name, tokenizer, batch_size, seqlen, device, dtype)
        from src.models.qwen3_moe import Qwen3MoeWrapper
        return Qwen3MoeWrapper(model_name, tokenizer, batch_size, seqlen, device, dtype)
```

`src/models/qwen3_moe_fused.py` · L42–L48 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def uses_fused_experts():
    """True when the installed transformers builds Qwen3-MoE with fused experts."""
    try:
        from transformers.models.qwen3_moe import modeling_qwen3_moe as m
    except ImportError:
        return False
    return hasattr(m, "Qwen3MoeExperts")
```

`src/models/qwen3_moe_fused.py` · L85 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
class Qwen3MoeFusedWrapper(Qwen3MoeWrapper):
```

`src/models/qwen3_moe_fused.py` · L122–L126 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        from transformers.utils import is_flash_attn_2_available
        attn = "flash_attention_2" if is_flash_attn_2_available() else "sdpa"
        return AutoModelForCausalLM.from_config(
            cfg, attn_implementation=attn, trust_remote_code=True
        ).eval()
```

`src/models/qwen3_moe.py` · L78–L88 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _router_logits(self, layer, hidden):
        return layer.mlp.gate(hidden)

    def _router_config(self, layer):
        """(top_k, norm_topk_prob) of an MoE layer's router."""
        return layer.mlp.top_k, layer.mlp.norm_topk_prob

    def _expert_module(self, layer, eid):
        """Module computing expert `eid` as down_proj(silu(gate_proj(x)) * up_proj(x)),
        with gate_proj / up_proj / down_proj as its nn.Linear children."""
        return layer.mlp.experts[eid]
```

`src/models/base.py` · L138–L141 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _build_empty_model(self, cfg):
        return AutoModelForCausalLM.from_config(
            cfg, attn_implementation="flash_attention_2", trust_remote_code=True
        ).eval()
```

**Computation.** A bare `main.py` selects a different file. The launcher initializes Gloo at one process and NCCL above one. Tracking is enabled. Rank 0 can merge recognized W&B overrides and the ranks use the merged config. The fast tokenizer and model refer to a name without a revision. With the pinned Transformers package, the expected layout is fused if the module exposes `Qwen3MoeExperts`. That wrapper chooses FlashAttention 2 when available and SDPA otherwise. The fallback wrapper selects FlashAttention 2 explicitly and reads a per-expert module list and router attributes directly from the MLP.

**Comparison** · *Release choice.* Both wrappers share the Qwen compression logic. The installed class, checkpoint snapshot and numerical attention backend were not observed.

### 3. Define legal supports and scale blocks

**Main body.** §3.2, immediately before Eq. (2), uses $m=8$, six patterns and two surviving pairs per group. §3.4, after Eq. (5), specifies one UE4M3 scale per 32 logical weights. The main body leaves the pattern index order open.

**Release code**

`src/compression/builders.py` · L171–L173 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def _select_sparsity(device, dtype, prunen, prunem):
    if (prunen, prunem) == (4, 8):
        return Paired48(device, dtype)
```

`src/compression/sparsity/paired_4_8.py` · L6–L13 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
PAIRED_4_8_PATTERNS = (
    (1, 1, 1, 1, 0, 0, 0, 0),
    (1, 1, 0, 0, 1, 1, 0, 0),
    (1, 1, 0, 0, 0, 0, 1, 1),
    (0, 0, 1, 1, 1, 1, 0, 0),
    (0, 0, 1, 1, 0, 0, 1, 1),
    (0, 0, 0, 0, 1, 1, 1, 1),
)
```

`src/compression/sparsity/paired_4_8.py` · L29–L35 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def num_blocks(self, weight_shape):
        rows, cols = weight_shape
        if cols % self.block_size != 0:
            raise ValueError(
                f"Paired48 expects weight width divisible by {self.block_size}, got {cols}."
            )
        return rows * cols // self.block_size
```

`src/compression/quant/nvfp4.py` · L6–L7 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
NVFP4_GROUPSIZE = 16  # FP8 scale block on the *compressed* weight (kernel/format constant)
FP4_E2M1_MAX = 6.0
```

`src/compression/quant/nvfp4.py` · L10–L28 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def dense_scale_groupsize(prunen, prunem, base=NVFP4_GROUPSIZE):
    # The sparse NVFP4 kernel applies one FP8 scale per `base` (=16) elements of the
    # *compressed* weight. With N:M sparsity the compressed weight keeps prunen/prunem of
    # the columns, so one compressed block of `base` spans base*prunem//prunen *dense*
    # columns. Pruned positions are zero and don't change the per-block amax, so a
    # per-(base*prunem//prunen) dense scale equals the per-base compressed scale the kernel
    # expects (e.g. 32 dense for both 2:4 and paired-4:8 at 50% sparsity).
    if not prunen or not prunem:
        return base
    if (base * prunem) % prunen != 0:
        raise ValueError(
            f"dense scale groupsize {base}*{prunem}/{prunen} is not integral."
        )
    return base * prunem // prunen
SCALE_EPS = 1e-12
FP8_E4M3_MIN_POSITIVE = float(torch.finfo(torch.float8_e4m3fn).tiny) / 8.0
FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
FP4_E2M1_VALUES = (-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5,
                   0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
```

`src/models/base.py` · L181–L189 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            if self.is_nvfp4:
                self.groupsize = dense_scale_groupsize(
                    self.prunen, self.prunem, config.compression.groupsize
                )
            else:
                self.groupsize = config.compression.groupsize
            self._init_wbits = config.init.wbits
            self.gate_weight_exponent = getattr(config.refine, "gate_weight_exponent", 0.0)
            self.token_weight_clip_k = getattr(config.refine, "token_weight_clip_k", 0.0)
```

**Computation.** Group each row along its input axis $K$. One row of logits corresponds to eight consecutive entries. The pattern order enumerates pairs $(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)$ using zero-based pair indices. A legal mask can retain positions 0, 1, 4, 5. Retaining 0, 2, 4, 6 violates pairing. Four groups share a scale because $16\cdot8/4=32$. The configured 16 counts retained slots, including slots that round to zero.

**Comparison** · *Match.* The logical support and scale span agree. The enumeration determines which mask a tied hard maximum returns.

## Calibration sequences and expert ownership

### 4. Allocate the calibration pool

**Main body.** §3.4 and Algorithm 1, input $\mathcal D$ and line 1, require calibration data. §3.4 refers optimization settings to an appendix. The main body does not give these sources, counts or allocation rules.

**Release code**

`configs/qwen3_30b/ours_gw2.yaml` · L9–L23 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
data:
  dataset_name: mixed
  num_samples: 8192
  val_samples: 128
  batch_size: 64
  max_length: 4096
  num_workers: 8
  seed: 0
  shuffle_seed: 1234
  shuffle_buffer_size: 100000
  open_thoughts_max_samples: 10000
  mixed_source_weights:
  - 0.1
  - 0.45
  - 0.45
```

`configs/qwen3_30b/ours_gw2.yaml` · L31–L34 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
init:
  method: gptq
  wbits: 4
  nsamples: 512
```

`main.py` · L486–L500 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    train_loader, val_loader, gpt_loader = create_dataloader(
        config.data.dataset_name,
        tokenizer,
        batch_size=per_rank_batch,
        train_samples=config.data.num_samples,
        val_samples=config.data.val_samples,
        gpt_samples=config.init.nsamples,
        num_workers=config.data.num_workers,
        max_length=config.data.max_length,
        seed=config.data.seed,
        shuffle_seed=config.data.shuffle_seed,
        shuffle_buffer_size=config.data.shuffle_buffer_size,
        open_thoughts_max_samples=config.data.open_thoughts_max_samples,
        mixed_source_weights=config.data.mixed_source_weights,
    )
```

`src/data/dataset.py` · L263–L264 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def create_dataloader(dataset_name, tokenizer, batch_size, train_samples, val_samples, gpt_samples, num_workers, max_length, **kwargs):
    return globals()[dataset_name](tokenizer, batch_size, train_samples, val_samples, gpt_samples, num_workers, max_length, **kwargs)
```

`src/data/dataset.py` · L283–L293 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    raw_counts = [total_needed * weight / weight_sum for weight in weights]
    counts = [int(count) for count in raw_counts]
    remainder = total_needed - sum(counts)
    by_fraction = sorted(
        range(len(raw_counts)),
        key=lambda idx: raw_counts[idx] - counts[idx],
        reverse=True,
    )
    for idx in by_fraction[:remainder]:
        counts[idx] += 1
    return counts
```

`src/data/dataset.py` · L299–L301 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    rank, world_size = _get_dist_info()
    total_needed = train_samples + val_samples + gpt_samples
    llm_c_count, ot_count, fw_count = _allocate_mixed_counts(total_needed, mixed_source_weights)
```

**Computation.** Pool $8192+128+512=8832$ complete sequences of 4096 tokens. Normalize the three weights, floor their quotas and give residual slots to the largest fractional parts, preserving source order on ties. This requests 883, 3975 and 3974 chunks respectively. The proportions govern the pool, with no separate quota for each split.

**Comparison** · *Release choice.* The pool supplies different samples to initialization, refinement and validation.

### 5. Render messages and concatenate tokens

**Main body.** Algorithm 1, line 1, starts at embedding. The main body does not define text rendering, boundary tokens or truncation.

**Release code**

`src/data/dataset.py` · L11–L18 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def split_thought_solution(text: str):
    thought_re = re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", re.DOTALL)
    solution_re = re.compile(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", re.DOTALL)

    thought = thought_re.search(text).group(1).strip()
    solution = solution_re.search(text).group(1).strip()

    return thought, solution
```

`src/data/dataset.py` · L163–L177 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def _patch_reasoning_chat_template(tokenizer):
    tmpl = getattr(tokenizer, "chat_template", None)
    if not tmpl:
        return False
    tokenizer.chat_template = tmpl.replace(
        "<think></think>{{render_content(message)}}",
        "{%- set rc = message.get('reasoning_content', '') -%}"
        "<think>{{rc}}</think>{{render_content(message)}}"
    )
    return True

def _open_thoughts_renderer(tokenizer):
    if _patch_reasoning_chat_template(tokenizer):
        return "chat_template", None
    return "plain_text", None
```

`src/data/dataset.py` · L180–L193 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def _render_messages_as_text(messages, tokenizer):
    rendered = []
    for message in messages:
        role = message["role"]
        content = message.get("content", "")
        if role == "assistant":
            reasoning = message.get("reasoning_content", "")
            if reasoning:
                content = f"<think>{reasoning}</think>{content}"
        rendered.append(f"{role.capitalize()}: {content}")

    eos = getattr(tokenizer, "eos_token", None)
    text = "\n\n".join(rendered)
    return text + (eos or "")
```

`src/data/dataset.py` · L196–L202 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def _render_open_thoughts_messages(messages, tokenizer, renderer):
    renderer_name, _ = renderer
    if renderer_name == "chat_template":
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    return _render_messages_as_text(messages, tokenizer)
```

`src/data/dataset.py` · L64–L74 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def make_message_or_text_chunks(data, tokenizer, max_length, num_samples, seed=0, add_eos=False):
    renderer = _open_thoughts_renderer(tokenizer)

    def examples():
        for ex in data:
            if ex.get("messages") and renderer[0] != "plain_text":
                yield {"text": _render_open_thoughts_messages(ex["messages"], tokenizer, renderer)}
            else:
                yield {"text": ex["text"]}

    return make_concat_chunks(examples(), tokenizer, max_length, num_samples, seed=seed, add_eos=add_eos)
```

`src/data/dataset.py` · L41–L59 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def make_concat_chunks(data, tokenizer, max_length, num_samples, seed=0, add_eos=False):
    if num_samples <= 0:
        return []

    eos_id = tokenizer.eos_token_id
    token_buffer = []
    chunks = []
    for ex in data:
        ids = tokenizer(ex["text"], return_tensors=None)["input_ids"]
        if add_eos and eos_id is not None:
            ids = ids + [eos_id]
        token_buffer.extend(ids)

        while len(token_buffer) >= max_length:
            chunk = token_buffer[:max_length]
            del token_buffer[:max_length]
            chunks.append(torch.tensor(chunk, dtype=torch.long))
            if len(chunks) >= num_samples:
                return chunks
```

**Computation.** For a nonempty chat template the literal replacement runs even if the template contains no matching substring. Render without a generation prompt. For calibration examples with messages, use the template when available and otherwise the text field. OpenThoughts uses the role-based renderer if a template is absent. Tokenize each rendered string separately with tokenizer defaults, concatenate within each source, consume nonoverlapping full chunks and discard any tail. The chunker leaves `add_eos=False`. The plain OpenThoughts renderer itself still appends the tokenizer’s EOS string when available.

**Comparison** · *Release choice.* Template contents, tokenizer special-token defaults and document order all affect which rows reach each expert.

### 6. Load the three sources and fill shortages

**Main body.** Algorithm 1, input $\mathcal D$. The main body does not select documents or specify how to replace missing chunks.

**Release code**

`src/data/dataset.py` · L313–L316 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if llm_c_count > 0:
            ds = load_dataset("neuralmagic/LLM_compression_calibration", split="train")
            ds = ds.shuffle(seed=seed)
            llm_c_tokens = make_message_or_text_chunks(ds, tokenizer, max_length, llm_c_count, seed=shuffle_seed)
```

`src/data/dataset.py` · L324–L348 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        ot_requested = ot_count + max(0, llm_c_count - len(llm_c_tokens))
        if ot_requested > 0:
            ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train")
            ds = ds.shuffle(seed=seed).select(range(min(open_thoughts_max_samples, len(ds))))
            renderer = _open_thoughts_renderer(tokenizer)

            def preprocess(example):
                messages = []
                for msg in example["conversations"]:
                    role = msg["from"]
                    if role == "user":
                        messages.append({"role": "user", "content": msg["value"]})
                    else:
                        thought, solution = split_thought_solution(msg["value"])
                        messages.append({
                            "role": "assistant",
                            "content": solution,
                            "reasoning_content": thought,
                        })
                return {
                    "text": _render_open_thoughts_messages(messages, tokenizer, renderer)
                }

            ds = ds.map(preprocess, remove_columns=ds.column_names, num_proc=min(8, os.cpu_count() or 1))
            ot_tokens = make_concat_chunks(ds, tokenizer, max_length, ot_requested, seed=shuffle_seed)
```

`src/data/dataset.py` · L356–L360 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        fw_requested = total_needed - len(llm_c_tokens) - len(ot_tokens)
        if fw_requested > 0:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split='train', streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=30000)
            fw_tokens = make_concat_chunks(ds, tokenizer, max_length, fw_requested, seed=shuffle_seed)
```

**Computation.** Shuffle each source with seed 0. Any shortfall in the first source increases the OpenThoughts request. Read at most 10,000 shuffled OpenThoughts examples, split non-user turns into stripped reasoning and solution fields, and render the resulting conversation without prepending a system message. The streamed FineWeb-Edu sample fills every slot still open. Its buffer is hard-coded to 30,000 despite the YAML value of 100,000.

**Comparison** · *Release choice.* The actual mixture depends on source lengths, template behavior and the unpinned dataset snapshots.

### 7. Shuffle, split and shard the completed sequences

**Main body.** Algorithm 1, lines 1–4, leaves the order and partition of $\mathcal D$ unspecified. §3.4 specifies expert sharding separately.

**Release code**

`src/data/dataset.py` · L368–L375 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        all_chunks = llm_c_tokens + ot_tokens + fw_tokens
        if len(all_chunks) < total_needed:
            raise ValueError(
                f"Mixed dataset produced only {len(all_chunks)} chunks, "
                f"but {total_needed} are required."
            )
        random.Random(shuffle_seed).shuffle(all_chunks)
        all_chunks = all_chunks[:total_needed]
```

`src/data/dataset.py` · L379–L391 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    if world_size > 1:
        all_chunks = _broadcast_chunks(all_chunks, rank, world_size)
    if rank == 0:
        print("Mixed dataset ready.", flush=True)
    train_tokens = all_chunks[:train_samples]
    val_tokens = all_chunks[train_samples:train_samples + val_samples]
    gpt_tokens = all_chunks[train_samples + val_samples:total_needed]
    train_split = _maybe_shard(train_tokens)
    val_split = _maybe_shard(val_tokens)
    gpt_split = _maybe_shard(gpt_tokens)
    train_loader = DataLoader(train_split, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    val_loader = DataLoader(val_split, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    gpt_loader = DataLoader(gpt_split, batch_size=batch_size, shuffle=False, num_workers=num_workers)
```

`src/data/dataset.py` · L29–L39 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def _shard_list_contiguous(xs, rank, world_size):
    n = len(xs)
    start = (n * rank) // world_size
    end = (n * (rank + 1)) // world_size
    return xs[start:end]

def _maybe_shard(xs, dont_shard=False):
    rank, world_size = _get_dist_info()
    if world_size <= 1 or dont_shard:
        return xs
    return _shard_list_contiguous(xs, rank, world_size)
```

**Computation.** Rank 0 shuffles the concatenated chunks using a separate Python generator seeded with 1234. A shortage after FineWeb raises an error. Broadcast before taking the first 8192 for training, the next 128 for validation and the final 512 for initialization. Rank $r$ receives $[\lfloor nr/P\rfloor,\lfloor n(r+1)/P\rfloor)$ of each split. Loader order is fixed here. Epoch permutations occur later.

**Comparison** · *Release choice.* A rank owns both a shard of sequences and a separate set of experts. Routing can send a sequence’s tokens to any owner.

### 8. Assign experts and expose their three projections

**Main body.** §3.3, Eq. (4), treats $\theta_{\ell,e}=(W_{\rm gate},W_{\rm up},W_{\rm down})$ as a unit. Algorithm 1, lines 4 and 8, processes experts in parallel and the three projections per expert. §3.4 does not specify the owner map or physical layout.

**Release code**

`src/models/qwen3_moe.py` · L33–L41 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.sharder = ExpertSharder(num_experts=self.num_experts, world_size=self.world_size)
        self.groupsize = 32

        self._owner_lut = torch.tensor(
            [self.sharder.owner(e) for e in range(self.num_experts)],
            dtype=torch.long
        )
```

`src/models/qwen3_moe.py` · L43–L46 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _is_moe_layer(self, layer_idx):
        if layer_idx in self.mlp_only_layers:
            return False
        return self.num_experts > 0 and (layer_idx + 1) % self.decoder_sparse_step == 0
```

`src/moe/placement.py` · L4–L6 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def __init__(self, num_experts, world_size, mapping=None, random_assign=True, seed=42):
        self.num_experts = num_experts
        self.world_size = world_size
```

`src/moe/placement.py` · L11–L23 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            if random_assign:
                rng = random.Random(seed)
                base = []
                full_rounds, remainder = divmod(num_experts, world_size)

                for _ in range(full_rounds):
                    base.extend(range(world_size))

                base.extend(range(remainder))

                rng.shuffle(base)

                self._owner = {e: base[e] for e in range(num_experts)}
```

`src/models/qwen3_moe_fused.py` · L111–L113 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self._local_eids = sorted(self.sharder.local_experts(self.rank))
        self._eid_to_local = {int(e): i for i, e in enumerate(self._local_eids)}
        self.num_local_experts = len(self._local_eids)
```

`src/models/qwen3_moe_fused.py` · L255–L273 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            tensors = safe_load_file(shard, device=self.device)
            for n in names:
                if n.endswith("inv_freq"):
                    continue
                t = tensors[n]
                mf = self._FUSED_EXPERT_WEIGHT_RE.match(n)
                if mf is not None:
                    self._ensure_fused_expert_params(mf.group("experts"))
                    self._write_fused_expert_rows(mf, t)
                    continue
                m = self._EXPERT_WEIGHT_RE.match(n)
                if m is not None:
                    self._write_expert_weight(
                        m.group("experts")[: -len(".mlp.experts")],
                        int(m.group("eid")), m.group("proj"), t,
                    )
                    continue
                t = t.to(dtype=self.dtype, copy=False)
                set_module_tensor_to_device(self.model, n, self.device, value=t, dtype=self.dtype)
```

`src/models/qwen3_moe_fused.py` · L215–L224 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        row = self._local_expert_index(eid)
        inter = self.moe_intermediate_size
        with torch.no_grad():
            w = weight.to(experts.gate_up_proj.device).to(self.dtype)
            if proj == "gate_proj":
                experts.gate_up_proj[row, :inter].copy_(w)
            elif proj == "up_proj":
                experts.gate_up_proj[row, inter:].copy_(w)
            else:
                experts.down_proj[row].copy_(w)
```

`src/models/qwen3_moe_fused.py` · L246–L248 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        idx = torch.as_tensor(self._local_eids, dtype=torch.long, device=w.device)
        with torch.no_grad():
            param.copy_(w.index_select(0, idx))
```

`src/models/qwen3_moe_fused.py` · L59–L62 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    out_f, in_f = weight.shape
    lin = torch.nn.Linear(in_f, out_f, bias=False, device="meta")
    lin.weight = torch.nn.Parameter(weight, requires_grad=False)
    return lin
```

`src/models/qwen3_moe_fused.py` · L75–L82 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def __init__(self, gate_up_row, down_row, intermediate):
        super().__init__()
        self.gate_proj = _linear_view(gate_up_row[:intermediate])
        self.up_proj = _linear_view(gate_up_row[intermediate:])
        self.down_proj = _linear_view(down_row)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

**Computation.** For an MoE block, the index must be outside `mlp_only_layers` and its one-based number divisible by `decoder_sparse_step`. Repeat the rank range, append the first remainder ranks, then shuffle with an independent Python generator seeded by 42. The release (`README.md`, line 26) lists 128 experts and eight active per token for this model family. Effective counts come from the loaded model. Fused storage orders local rows by ascending global expert ID. A pre-fused source is gathered on dimension zero. Per-projection weights are written to the indicated slices, gate first. Views expose separate bias-free matrix multiplies, and down receives the SiLU-gated product.

**Comparison** · *Match.* The mathematical unit agrees. The owner permutation, slice order and separate gate/up reductions are release choices.

## Block inputs and routing

### 9. Capture the first-block inputs

**Main body.** Algorithm 1, line 1, sets $H_1=\operatorname{Embed}(\mathcal D)$. Lines 2 and 20 iterate over the model blocks.

**Release code**

`src/models/base.py` · L71–L76 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.model.seqlen = seqlen
        self.model.config.use_cache = False

        self.current_layer_idx = 0
```

`main.py` · L69–L72 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    elif config.refine.start_layer == 0 or first_k_dense_replace > 0:
        if GLOBAL_RANK == 0:
            logger.logger.info(f"Loading weights for layer: {current_layer}")
        model.move_layer_to_gpu(current_layer)
```

`main.py` · L77 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    model.move_embed_to(device)
```

`main.py` · L88–L102 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    train_all = create_act_cache(train_n, model.model.seqlen, hidden_size, dtype, mmap_dir, mmap_threshold)
    val_all = create_act_cache(val_n, model.model.seqlen, hidden_size, dtype, mmap_dir, mmap_threshold)
    gpt_all = create_act_cache(len(gpt_loader.dataset), model.model.seqlen, hidden_size, dtype, mmap_dir, mmap_threshold)

    try:
        if GLOBAL_RANK == 0:
            logger.logger.info(f"Capturing GPTQ inputs ({len(gpt_loader.dataset)} samples)")
        model.get_inputs(gpt_all, gpt_loader)
        if refine_enabled:
            if GLOBAL_RANK == 0:
                logger.logger.info(f"Capturing train inputs ({len(train_loader.dataset)} samples)")
            model.get_inputs(train_all, train_loader)
            if GLOBAL_RANK == 0:
                logger.logger.info(f"Capturing val inputs ({len(val_loader.dataset)} samples)")
            model.get_inputs(val_all, val_loader)
```

`src/models/base.py` · L455–L479 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def get_inputs(self, data_dict, data_loader):
        current_layer = self.get_layer_module(self.current_layer_idx)
        cache = {'index': 0}
        def store_input_hook(_, args, kwargs):
            start = cache['index'] * self.batch_size
            end = min(start + self.batch_size, data_dict['input'].shape[0])
            if isinstance(args, tuple):
                args = args[0]
            data_dict['input'][start:end] = args
            cache['index'] += 1
            for k, v in kwargs.items():
                if k == "attention_mask":
                    if v is not None:
                        self._attention_mask_1 = v[:1].detach().cpu()
                elif k not in ("hidden_states", "past_key_values", "past_key_value"):
                    self.kwargs[k] = v
            raise ValueError
            
        total_batches = len(data_loader)
        handle = current_layer.register_forward_pre_hook(store_input_hook, with_kwargs=True)
        for batch_idx, batch in enumerate(data_loader):
            try:
                self.model(batch.to(self.device))
            except ValueError:
                pass
```

`main.py` · L133–L141 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        while current_layer is not None:
            count += 1
            layer_idx = count - 1
            is_already_done = layer_idx <= resume_from_layer

            needs_training = (count > first_k_dense_replace
                              and count > config.refine.start_layer)

            if needs_training and not is_already_done:
```

**Computation.** Disable key/value caching and intercept the first decoder layer before it runs. Save its positional input by batch in model dtype, retain non-cache keyword arguments and exit the forward via an exception. The model captures initialization, training and validation in that order. The hook puts a nonempty attention mask in a separate field. The Qwen attention calls below pass `attention_mask=None` and reuse the other cached arguments.

**Comparison** · *Match.* The captured states implement the input of the first block. The three distinct mutable buffers are specific to the release.

### 10. Form the state that the router sees

**Main body.** §3.3 and Algorithm 1, lines 2–3, abbreviate the operation as $\operatorname{Route}_\ell(H_\ell)$. §3.4 keeps non-expert weights fixed. The main body does not expand Qwen’s residual ordering.

**Release code**

`main.py` · L182–L185 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if refine_enabled:
                    if model.is_moe:
                        model.get_mlp_input_all(train_all)
                        model.get_mlp_input_all(val_all)
```

`src/models/base.py` · L506–L512 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    @torch.no_grad()
    def get_mlp_input_all(self, data_all):
        num_samples = data_all['input'].shape[0]
        num_batches = (num_samples + self.batch_size - 1) // self.batch_size
        for batch_idx in range(num_batches):
            start_idx, end_idx = batch_idx * self.batch_size, min((batch_idx + 1) * self.batch_size, num_samples)
            data_all['input'][start_idx:end_idx] = self.get_mlp_input(data_all['input'][start_idx:end_idx].to(self.device)).detach().cpu()
```

`src/models/qwen3_moe.py` · L106–L115 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def get_mlp_input(self, batch):
        current_layer = self.get_layer_module(self.current_layer_idx)

        additional_layer_inputs = {"attention_mask": None}
        for k, v in self.kwargs.items():
            additional_layer_inputs[k] = v

        hidden_states = current_layer.input_layernorm(batch)
        hidden_states, _ = current_layer.self_attn(hidden_states, **additional_layer_inputs)
        return hidden_states + batch
```

`src/models/qwen3_moe.py` · L183–L185 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        B, T, H = mlp_input_batch.shape
        hidden = layer.post_attention_layernorm(mlp_input_batch)
        x_flat = hidden.reshape(B * T, H)
```

**Computation.** For training and validation, overwrite each block-input row with $U=H_\ell+\operatorname{Attention}(\operatorname{LN}_{\rm in}(H_\ell))$ once, after the SGPTQ pass described in steps 13–21. The initialization pass computes the same expression one sequence at a time without replacing its buffer. Dispatch uses $X=\operatorname{LN}_{\rm post}(U)$ flattened in batch, position order. Preserve $U$ for the residual connection.

**Comparison** · *Match with a cache distinction.* The code stores $U$. The routing decisions, dispatched expert rows and teacher outputs described as cached in §3.4 will be recomputed.

### 11. Select experts and dispatch each token copy

**Main body.** §2 and §3.3 define $k$ active experts and aligned coefficients $w_{\ell,e}$. Algorithm 1, lines 3–4, supplies $(X_{\ell,e},w_{\ell,e})$ to their owners. The main body gives no softmax dtype or ordering rule.

**Release code**

`src/models/qwen3_moe_fused.py` · L130–L136 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _router_logits(self, layer, hidden):
        # Qwen3MoeTopKRouter.forward also does softmax/top-k, but the inherited
        # routing does that itself; only the logits (a bias-free linear) are needed.
        return F.linear(hidden, layer.mlp.gate.weight)

    def _router_config(self, layer):
        return layer.mlp.gate.top_k, layer.mlp.gate.norm_topk_prob
```

`src/models/qwen3_moe.py` · L187–L217 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        top_k, norm_topk_prob = self._router_config(layer)
        router_logits = self._router_logits(layer, hidden)
        routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float)
        topw, topi = torch.topk(routing_weights, top_k, dim=-1)
        if norm_topk_prob:
            topw = topw / topw.sum(dim=-1, keepdim=True)

        tok_idx_flat = torch.arange(B * T, device=device, dtype=torch.long).repeat_interleave(top_k)
        eid_flat = topi.reshape(-1).to(torch.long)
        w_flat = topw.reshape(-1).to(self.dtype)

        owner_lut = self._owner_lut.to(device)
        owners_flat = owner_lut[eid_flat]
        perm = torch.argsort(owners_flat, stable=True)
        owners_flat = owners_flat.index_select(0, perm)
        send_idx_flat = tok_idx_flat.index_select(0, perm)
        send_eid_flat = eid_flat.index_select(0, perm)
        send_w_flat = w_flat.index_select(0, perm)
        send_x_flat = x_flat.index_select(0, send_idx_flat)

        world_size = self.world_size
        in_sizes_tensor = torch.bincount(owners_flat, minlength=world_size).to(torch.long)
        all_sizes = [torch.empty_like(in_sizes_tensor) for _ in range(world_size)]
        dist.all_gather(all_sizes, in_sizes_tensor, group=pg)
        recv_sizes = torch.stack(all_sizes)[:, self.rank]
        out_split_sizes = recv_sizes.tolist()
        in_split_sizes = in_sizes_tensor.tolist()

        xin = AllToAllTokens.apply(send_x_flat, out_split_sizes, in_split_sizes, pg)
        win = AllToAllTokens.apply(send_w_flat.unsqueeze(1), out_split_sizes, in_split_sizes, pg).to(self.dtype)
        eids = AllToAllTokens.apply(send_eid_flat.unsqueeze(1), out_split_sizes, in_split_sizes, pg).squeeze(1)
```

`src/moe/autograd_ops.py` · L10–L15 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        y = x.new_empty((sum(out_split_sizes), x.shape[-1]))
        dist.all_to_all_single(y, x, 
                               output_split_sizes=out_split_sizes, 
                               input_split_sizes=in_split_sizes, 
                               group=pg)
        return y
```

**Computation.** The fused wrapper reads the gate matrix directly. Apply FP32 softmax over all experts before top-$k$. Divide by the selected sum only when the checkpoint requests it. Repeat each token index $k$ times, flatten the IDs and round the coefficients to BF16. Stably sort by owner and gather the same permutation of rows, expert IDs and coefficients. Exchange counts, then use all-to-all with the receiver’s column of the count matrix. Retain source token indices and split sizes for the inverse exchange.

**Comparison** · *Match.* The code constructs the required row–gate pairs. Neither a uniform gate nor a fresh softmax over only the selected logits describes every configuration.

### 12. Group received rows and evaluate the uncompressed expert

**Main body.** §3.3, Eq. (4), and Algorithm 1, line 5, require $Y_{\ell,e}=f_{\ell,e}(X_{\ell,e};\theta_{\ell,e})$. §3.4 says to cache that tensor for refinement.

**Release code**

`src/models/qwen3_moe.py` · L221–L232 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _batched_expert_forward(self, xin, eids, compressed_weights=None, fake_act_quant=False):
        """Process all local experts in a single batched pass."""
        layer = self.get_layer_module(self.current_layer_idx)
        layer_key = self.get_current_layer()

        eids_long = eids.to(torch.long)
        unique_eids, inverse, counts = torch.unique(eids_long, sorted=True, return_inverse=True, return_counts=True)

        sort_idx = torch.argsort(inverse, stable=True)
        sorted_x = xin.index_select(0, sort_idx)

        out_buf = torch.empty_like(sorted_x)
```

`src/models/qwen3_moe.py` · L239–L242 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        offset = 0
        for i, eid_val in enumerate(unique_eids.tolist()):
            n = counts[i].item()
            inp_e = sorted_x[offset:offset + n]
```

`src/models/qwen3_moe.py` · L251–L258 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            else:
                out_e = self._expert_module(layer, eid_val)(inp_e)

            out_buf[offset:offset + n] = out_e
            offset += n

        unsort_idx = torch.argsort(sort_idx)
        return out_buf.index_select(0, unsort_idx)
```

`src/models/qwen3_moe_fused.py` · L81–L82 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

`src/models/qwen3_moe.py` · L416–L418 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        with torch.no_grad():
            out_fp = self._batched_expert_forward(xin, eids, compressed_weights=None)
        out_q = self._batched_expert_forward(xin, eids, compressed_weights=compressed_weights, fake_act_quant=fake_act_quant)
```

**Computation.** Order only the received expert IDs, stably group their rows, run each nonempty slice and invert the permutation. For each slice the teacher is $\operatorname{down}(\operatorname{SiLU}(\operatorname{gate}(X))\odot\operatorname{up}(X))$ with original BF16 weights. It has no activation fake quantization, gate multiplier, residual addition or gradient. During initialization the same calls expose inputs to the linear hooks. The refinement loss invokes the teacher after dispatch on each microbatch.

**Comparison** · *Partial match.* The target function and input pairing agree. The teacher is evaluated again for each batch of routed rows instead of being retrieved from a per-expert target cache.

## SGPTQ initialization

### 13. Collect SGPTQ statistics from the dense block

**Main body.** §3.4 initializes $A,V$ from SGPTQ at Algorithm 1, line 6. The main body does not specify hook placement, sample grouping or statistics for individual projections.

**Release code**

`configs/qwen3_30b/ours_gw2.yaml` · L31–L39 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
init:
  method: gptq
  wbits: 4
  nsamples: 512
  sym: true
  trits: false
  percdamp: 0.01
  blocksize: 128
  static_groups: false
```

`src/models/qwen3_moe.py` · L454–L462 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        owned_experts = [e for e in range(self.num_experts) if self.sharder.owner(e) == rank]
        subset = {}

        for e in owned_experts:
            expert = self._expert_module(layer, e)
            base_prefix = f"{self.get_current_layer()}.mlp.experts.{e}"
            for name, module in expert.named_modules():
                if isinstance(module, torch.nn.Linear):
                    subset[f"{base_prefix}.{name}"] = module
```

`src/models/qwen3_moe.py` · L483–L493 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if init_method in ("gptq", "obr", "jsq"):
            gpts = {}
            for name in subset:
                gpts[name] = make_initializer(config, subset[name], name, self.device, self.dtype)
                if config.compression.quant_type == "nvfp4" or config.init.wbits < 16:
                    gpts[name].quantizer = make_quantizer(config)

            def _add_batch(full_key, **kw):
                def _hook(_, inp, out):
                    gpts[full_key].add_batch(inp[0].data, out.data, **kw)
                return _hook
```

`src/models/qwen3_moe.py` · L495–L498 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            handles = []
            n_hessian = config.init.nsamples // self.world_size
            try:
                for full_name, module in subset.items():
```

`src/models/qwen3_moe.py` · L504–L509 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                    if "up_proj" in full_name:
                        if init_method != "jsq":
                            continue
                        handles.append(module.register_forward_hook(_add_batch(full_name, h=False)))
                        continue
                    handles.append(module.register_forward_hook(_add_batch(full_name)))
```

`src/models/qwen3_moe.py` · L513–L525 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                with torch.no_grad():
                    for j in range(n_hessian):
                        x = gpt_all['input'][j].unsqueeze(0).to(self.device, non_blocking=True)

                        additional_layer_inputs = {"attention_mask": None}
                        for k, v in self.kwargs.items():
                            additional_layer_inputs[k] = v

                        hidden_states = layer.input_layernorm(x)
                        attn_out, _ = layer.self_attn(hidden_states, **additional_layer_inputs)
                        x = x + attn_out

                        _ = self.run_expert_parallel(x, compressed_weights=None)
```

`src/models/qwen3_moe.py` · L528–L530 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            finally:
                for h in handles:
                    h.remove()
```

`src/compression/initialization/__init__.py` · L7–L12 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def make_initializer(config, layer, name, device, dtype):
    if config.init.method == "obr":
        return OBR(layer, name, config, device, dtype)
    if config.init.method == "jsq":
        return JSQ(layer, name, config, device, dtype)
    return GPTQ(layer, name, config, device, dtype)
```

`src/compression/initialization/gptq.py` · L19–L22 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def make_quantizer(config):
    if config.compression.quant_type == "nvfp4":
        q = NvFp4Quantizer()
        q.configure(mse=True)
```

**Computation.** Build initializers for each owned expert’s linears in gate, up, down order. Hook only gate and down. For each of $\lfloor512/P\rfloor$ iterations, process one local sequence and dispatch across all ranks. The gate hook sees post-normalized routed inputs. The down hook sees the original expert’s intermediate activation. Up shares gate’s inputs. Remove hooks before refinement. The NVFP4 branch explicitly enables the grid search irrespective of the generic integer quantizer flags.

**Comparison** · *Release choice.* The sufficient statistics come from unquantized current-block projections and previously compressed blocks. Gate weights do not multiply the hook inputs.

### 14. Accumulate the input Gram matrix

**Main body.** §3.4, SGPTQ initialization for Algorithm 1, line 6. The main body gives no curvature estimator or normalization.

**Release code**

`src/compression/initialization/gptq.py` · L122–L124 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self.H = None
        self.dead = None
        self.nsamples = 0
```

`src/compression/initialization/gptq.py` · L141–L157 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        if self.H is None:
            self.H = torch.zeros((self.columns, self.columns), device=self.dev, dtype=torch.float32)
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        alpha = 2.0 / self.nsamples          # sqrt(2/n) applied to both factors == 2/n on the product
        num_tokens = inp.shape[1]
        step = chunk_tokens if chunk_tokens and chunk_tokens > 0 else num_tokens
        for start in range(0, num_tokens, step):
            block = inp[:, start:start + step].float()
            self.H.addmm_(block, block.t(), alpha=alpha)   # in-place: no [C, C] temporary
```

**Computation.** For each nonempty expert call, a 2-D tensor with $n$ rows is unsqueezed so `tmp` is 1. Flatten leading dimensions and transpose to $D\in\mathbb R^{K\times n}$. With $c$ previous calls, the update is $H\leftarrow \frac{c}{c+1}H+\frac{2}{c+1}DD^\top$ in FP32. Each call contributes a sum over routed tokens. The counter tracks calls, and all incoming ranks are already represented in $D$.

**Comparison** · *Release choice.* Normalizing each call by its token count would change the relative contributions of busy and quiet dispatches.

### 15. Repair dead columns, damp and factor

**Main body.** §3.4 names SGPTQ for Algorithm 1, line 6. The main body does not specify empty experts, damping, precision or factor orientation.

**Release code**

`src/compression/initialization/gptq.py` · L160–L175 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def cholesky(self, percdamp=.01):
        if self.H is None:
            logging.getLogger(__name__).warning(
                "GPTQ %s: no calibration batches (H is None); using identity Hessian fallback", self.name
            )
            self.H = torch.eye(self.columns, device=self.dev, dtype=torch.float32)
        else:
            self.H = self.H.float()
        self.dead = torch.diag(self.H) == 0
        self.H[self.dead, self.dead] = 1

        damp = percdamp * torch.mean(torch.diag(self.H))
        diag = torch.arange(self.columns, device=self.dev)
        self.H[diag, diag] += damp
        self.H = torch.linalg.cholesky(self.H)
        self.H = self.H.to(self.dtype)
```

`src/compression/initialization/gptq.py` · L187–L195 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()
        if calculate_cholesky:
            self.cholesky(percdamp)
        W[:, self.dead] = 0
```

`src/compression/initialization/gptq.py` · L244–L246 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            H = torch.cholesky_inverse(self.H.float())
            H = torch.linalg.cholesky(H, upper=True)
            Hinv = H
```

`src/models/qwen3_moe.py` · L551–L563 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            gptq_losses = []
            for name in gpts:
                if "up_proj" in name:
                    continue
                Q, scales = gpts[name].fasterquant(
                    logging,
                    percdamp=config.init.percdamp,
                    blocksize=config.init.blocksize,
                    groupsize=config.compression.groupsize,
                    static_groups=config.init.static_groups,
                    prunen=config.compression.prunen,
                    prunem=config.compression.prunem
                )
```

`src/models/qwen3_moe.py` · L576–L590 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if "gate_proj" in name:
                    base = name[: -len(".gate_proj")]
                    new_name = f"{base}.up_proj"
                    gpts[new_name].H = gpts[name].H
                    gpts[new_name].dead = gpts[name].dead
                    Q, scales = gpts[new_name].fasterquant(
                        logging,
                        percdamp=config.init.percdamp,
                        blocksize=config.init.blocksize,
                        groupsize=config.compression.groupsize,
                        static_groups=config.init.static_groups,
                        calculate_cholesky=False,
                        prunen=config.compression.prunen,
                        prunem=config.compression.prunem
                    )
```

**Computation.** Use identity for an expert with no calls. Otherwise mark exactly zero diagonal entries as dead, set those diagonals to one, then add $0.01\operatorname{mean}(\operatorname{diag}H)$ to every diagonal. Zero the dead columns of the FP32 weight copy. Compute the lower Cholesky factor $L$, round it to BF16, promote it to FP32 and form $R=\operatorname{chol}_{\rm upper}((LL^\top)^{-1})$. The name `Hinv` refers to $R$. Up inherits gate’s rounded lower factor and dead mask, skips refactorizing the Gram matrix and computes its own inverse and upper factor. Down uses its own statistics.

**Comparison** · *Release choice.* An unrouted expert starts from a damped identity, while an observed all-zero input marks every column dead. Skipping the intermediate BF16 cast can change pair scores.

### 16. Open a 128-column panel and choose its scale inputs

**Main body.** §3.4 specifies SGPTQ at Algorithm 1, line 6. Eq. (5) describes refinement scales. The main body gives no SGPTQ panel or group update rule.

**Release code**

`src/compression/initialization/gptq.py` · L199–L200 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if self.quantizer and not self.quantizer.ready():
            self.quantizer.find_params(W, weight=True)
```

`src/compression/initialization/gptq.py` · L218–L225 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if is_nvfp4:
            groupsize = dense_scale_groupsize(prunen, prunem, NVFP4_BLOCK_SIZE)
        if groupsize == -1:
            n_groups = 1
        else:
            n_groups = (self.columns + groupsize - 1) // groupsize
        group_scales = torch.zeros(rows, n_groups, device=W.device, dtype=W.dtype)
        group_zeros  = torch.zeros(rows, n_groups, device=W.device, dtype=W.dtype)
```

`src/compression/initialization/gptq.py` · L240–L258 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            Q = torch.zeros_like(W)
            Q_dense = torch.zeros_like(W) if track_dense_support else None
            support_mask = torch.zeros_like(W, dtype=torch.bool) if track_dense_support else None

            H = torch.cholesky_inverse(self.H.float())
            H = torch.linalg.cholesky(H, upper=True)
            Hinv = H

            for i1 in range(0, self.columns, blocksize):
                i2 = min(i1 + blocksize, self.columns)
                count = i2 - i1

                W1 = W[:, i1:i2].clone()
                Q1 = torch.zeros_like(W1)
                Q1_dense = torch.zeros_like(W1) if track_dense_support else None
                Err1 = torch.zeros_like(W1)
                Losses1 = torch.zeros_like(W1)
                Hinv1 = Hinv[i1:i2, i1:i2]
                hdiag1 = torch.diag(Hinv1)
```

`src/compression/initialization/gptq.py` · L260–L279 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if prunen > 0:
                    mask1 = torch.zeros_like(W1, dtype=torch.bool)
                else:
                    mask1 = None
                support1 = torch.zeros_like(W1, dtype=torch.bool) if track_dense_support else None

                for i in range(count):
                    w = W1[:, i]
                    d = hdiag1[i]

                    if self.quantizer and groupsize != -1:
                        if not static_groups:
                            if (i1 + i) % groupsize == 0:
                                self.quantizer.find_params(
                                    W[:, (i1 + i):(i1 + i + groupsize)],
                                    weight=True
                                )
                                g = (i1 + i) // groupsize
                                group_scales[:, g] = self.quantizer.scale.view(rows)
                                group_zeros[:, g] = self.quantizer.zero.view(rows)
```

`src/compression/initialization/quant.py` · L152 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
NVFP4_BLOCK_SIZE = 16
```

**Computation.** Work left to right with no activation-order permutation. Fit once on the full repaired matrix when the quantizer is unready. The first group fit immediately replaces that scale. For each panel copy `W1` from the outer `W`. At every 32-column boundary fit a fresh scale per row using an unmasked slice of **`W`**. It includes feedback from completed panels. Corrections made so far within the current panel live only in **`W1`**. They affect rounding and pair selection, but do not feed this group’s scale fit.

**Comparison** · *Release choice.* Fitting scales from the live panel or only the retained entries gives a different initializer. Keep the 128-column panel, 32-column scale group and eight-column mask group distinct.

### 17. Search an FP4 scale for each row of the group

**Main body.** §3.4 and Algorithm 1, line 6, do not define the initializer’s rounding grid, clipping criterion or tie handling. Eq. (3) describes nearest projection for the later refinement.

**Release code**

`src/compression/initialization/quant.py` · L5–L9 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
FP4_CODEBOOK = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
     0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
)
FP4_MAX = 6.0
```

`src/compression/initialization/quant.py` · L144–L149 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def quantize_nvfp4(x, scale):
    codebook = FP4_CODEBOOK.to(x.device)
    x_scaled = x / scale
    dist = (x_scaled.unsqueeze(-1) - codebook).abs()
    q_scaled = codebook[dist.argmin(dim=-1)]
    return q_scaled * scale
```

`src/compression/initialization/quant.py` · L167–L204 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def configure(self, mse=False, norm=2.4, grid=100, maxshrink=0.8):
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink

    def find_params(self, x, weight=False):
        dev = x.device
        shape = x.shape
        if weight:
            x_flat = x.flatten(1)
        else:
            x_flat = x.flatten().unsqueeze(0)

        amax = x_flat.abs().amax(dim=1).clamp(min=1e-12)
        scale = amax / FP4_MAX

        if self.mse:
            codebook = self.codebook.to(dev)
            best = torch.full_like(scale, float("inf"))
            best_scale = scale.clone()
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                s = (p * scale).unsqueeze(1)
                x_scaled = x_flat / s
                dist = (x_scaled.unsqueeze(-1) - codebook).abs()
                q_scaled = codebook[dist.argmin(dim=-1)]
                q = q_scaled * s
                err = (q - x_flat).abs().pow(self.norm).sum(1)
                better = err < best
                if torch.any(better):
                    best[better] = err[better]
                    best_scale[better] = s.squeeze(1)[better]
            scale = best_scale

        if weight:
            reshape = [-1] + [1] * (len(shape) - 1)
            self.scale = scale.reshape(reshape)
```

`src/compression/initialization/quant.py` · L209–L214 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self.zero = torch.zeros_like(self.scale)

    def quantize(self, x):
        if self.ready():
            return quantize_nvfp4(x, self.scale)
        return x
```

`src/compression/initialization/quant.py` · L219–L220 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def ready(self):
        return torch.all(self.scale != 0)
```

**Computation.** Flatten each row of the fit slice. First divide to obtain $s_{\rm base}=\max(\max_j|x_j|,10^{-12})/6$ in FP32. Then try $s_i=(1-i/100)s_{\rm base}$ for $i=0,\ldots,79$. Choose the nearest normalized signed entry by first minimum in ascending codebook order, reconstruct by multiplication, and minimize $\sum_j|q_j-x_j|^{2.4}$. Strict improvement preserves the first scale in a tie. The stored zero buffer is zero. These scales stay in FP32.

**Comparison** · *Release choice.* Despite the `mse` flag, the exponent is 2.4. Normalized $+0.75$ maps to $+0.5$ here. The later FP4 projector maps it to $+1$. The initializer has no FP8 scale projection.

### 18. Choose the two pairs to prune

**Main body.** §3.2, before Eq. (2), constrains the final support. §3.4 and Algorithm 1, line 6, do not give SGPTQ’s pair score.

**Release code**

`src/compression/initialization/gptq.py` · L284–L285 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                    if prunen > 0:
                        if (i1 + i) % prunem == 0:
```

`src/compression/initialization/gptq.py` · L287–L299 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                                elem_count = min(prunem, count - i)
                                pair_count = elem_count // 2
                                if pair_count > 0:
                                    elem_count = pair_count * 2
                                    block_scores = (W1[:, i:(i + elem_count)] ** 2) / (
                                        hdiag1[i:(i + elem_count)].reshape((1, -1)) ** 2
                                    )
                                    pair_scores = block_scores.reshape(block_scores.shape[0], pair_count, 2).sum(dim=-1)
                                    prune_pairs = min(prunen // 2, pair_count)
                                    idx = torch.topk(pair_scores, prune_pairs, dim=1, largest=False).indices
                                    pair_mask = torch.zeros_like(pair_scores, dtype=torch.bool)
                                    pair_mask.scatter_(1, idx, True)
                                    mask1[:, i:(i + elem_count)] = pair_mask.repeat_interleave(2, dim=1)
```

**Computation.** At the start of each eight-column group compute the score of pair $p$ in each output row as $\sum_{j\in\{2p,2p+1\}} W_{1,r,i+j}^2/R_{i_1+i+j,i_1+i+j}^2$. Drop the two smallest sums. `True` in `mask1` means prune. The group decision uses the updated panel before its first column is rounded and stays fixed while the eight columns are processed. Equal scores go to the framework’s `topk` implementation.

**Comparison** · *Match on structure.* The selected complement is a legal paired mask. The live scores, low-score selection and tie behavior are implementation details.

### 19. Quantize every candidate and feed back the masked error

**Main body.** §3.4 calls the initialization SGPTQ. Algorithm 1, line 6, does not specify a candidate under an initially pruned coordinate or the correction order.

**Release code**

`src/compression/initialization/gptq.py` · L310–L316 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                        if self.quantizer:
                            q_dense = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                        else:
                            q_dense = w.clone()
                        q = q_dense.clone()
                        if mask1 is not None:
                            q[mask1[:, i]] = 0
```

`src/compression/initialization/gptq.py` · L324–L343 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                    Q1[:, i] = q
                    if track_dense_support:
                        Q1_dense[:, i] = q_dense
                        support1[:, i] = ~mask1[:, i]
                    Losses1[:, i] = (w - q) ** 2 / (d ** 2)

                    err1 = (w - q) / d
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                    Err1[:, i] = err1

                W[:, i1:i2] = Q1
                if track_dense_support:
                    Q_dense[:, i1:i2] = Q1_dense
                    support_mask[:, i1:i2] = support1
                total_loss += Losses1.sum() / 2
                W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
            
            Q = W.clone()
            if track_dense_support:
                _validate_sparse_support(support_mask, prunen, prunem, self.name)
```

`src/compression/initialization/gptq.py` · L358–L362 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if track_dense_support:
            self.last_init_dense_weight = Q_dense
            self.last_init_support_mask = support_mask

        return Q, group_scales
```

`src/compression/initialization/gptq.py` · L47–L57 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    expected_nnz = prunem - prunen
    block_mask = support_mask.reshape(support_mask.shape[0], -1, prunem)
    block_nnz = block_mask.sum(dim=-1)
    valid = block_nnz == expected_nnz

    if prunen == 4 and prunem == 8:
        pair_view = block_mask.reshape(support_mask.shape[0], -1, 4, 2)
        pair_nnz = pair_view.sum(dim=-1)
        valid_pairs = ((pair_nnz == 0) | (pair_nnz == 2)).all(dim=-1)
        kept_pairs = (pair_nnz == 2).sum(dim=-1) == 2
        valid = valid & valid_pairs & kept_pairs
```

**Computation.** For each column, quantize the current corrected `w` even at discarded positions. Save this dense candidate separately. Zero the masked copy to obtain $q$, then set $e=(w-q)/R_{jj}$. Subtract its outer product with the diagonal-and-right segment of row $j$ of $R$ from the live panel, **including** the current column. At panel end, write masked values, keep the dense candidates and Boolean keep mask, and subtract the accumulated matrix product from the trailing columns of `W`. Validate exactly two complete kept pairs per group by support bits, independent of numerical zeros.

**Comparison** · *Release choice.* Feedback uses the error after pruning. Saving only the sparse output would lose the compensated starting values for pairs that can be restored later.

### 20. Create the trainable latent matrices

**Main body.** §3.2, Eqs. (2)–(3), uses a full-precision $V\in\mathbb R^{M\times K}$ and $A\in\mathbb R^{(MK/8)\times6}$ for each projection. §3.4 and Algorithm 1, line 6, initialize both from SGPTQ.

**Release code**

`src/models/qwen3_moe.py` · L566–L573 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if scales is not None and refine_enabled:
                    trainer.setup_layer_training(
                        name,
                        Q,
                        scales,
                        init_dense_weight=gpts[name].last_init_dense_weight,
                        init_support_mask=gpts[name].last_init_support_mask,
                    )
```

`src/models/qwen3_moe.py` · L593–L600 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                    if scales is not None and refine_enabled:
                        trainer.setup_layer_training(
                            new_name,
                            Q,
                            scales,
                            init_dense_weight=gpts[new_name].last_init_dense_weight,
                            init_support_mask=gpts[new_name].last_init_support_mask,
                        )
```

`src/trainer.py` · L78–L91 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        compressor = build_compressor(
            self.config, self.device, self.dtype,
            init_compressed_weight=init_compressed_weight,
            init_scales=init_scales,
            init_dense_weight=init_dense_weight,
            init_support_mask=init_support_mask,
        )

        if self.use_dist and not self.model.is_moe:
            for p in compressor.parameters():
                dist.broadcast(p.data, src=0)

        self.compressors[tensor_name] = compressor
        self._append_param_groups(compressor)
```

`src/compression/builders.py` · L49–L60 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    if quant_type == "nvfp4":
        if not (learn_masks or learn_weight_values):
            raise ValueError(
                "compression.learn_weight_values=False with refine.learn_masks=False leaves "
                "nothing to train; use refine.enabled=false for the initialization-only arm."
            )
        return _build_sparse_quantized(
            config, device, dtype,
            init_compressed_weight, init_dense_weight, init_support_mask, init_scales,
            prunen, prunem, groupsize, std, strength, logits_dtype,
            learn_masks, learn_weight_values,
        )
```

`src/compression/builders.py` · L71–L84 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    if init_dense_weight is None or init_support_mask is None:
        raise ValueError("Sparse+quantized fake-quantized learning requires both init_dense_weight and init_support_mask.")
    weight_shape = tuple(init_compressed_weight.shape)
    _check_init_consistency(device, init_compressed_weight, init_dense_weight, init_support_mask)

    sparsity = _select_sparsity(device, dtype, prunen, prunem)

    dense_groupsize = dense_scale_groupsize(prunen, prunem, groupsize)
    _check_nvfp4_init_shapes(weight_shape, init_scales, groupsize, dense_groupsize)
    quant = NVFP4Quant(
        weight_shape, dense_groupsize, device, dtype,
        scale_grad_p=config.refine.scale_grad_p,
        coupling_stats=getattr(config.refine, "_coupling_stats", None),
    )
```

`src/compression/builders.py` · L96–L108 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    dense = init_dense_weight.to(device=device)
    return ExpertCompressor(
        weight_shape=weight_shape,
        sparsity=sparsity,
        quant=quant,
        weight_buffer=None if learn_weights else dense,
        weight_master_init=dense if learn_weights else None,
        learn_weights=learn_weights,
        mask_logits_init=mask_logits_init,
        device=device,
        dtype=dtype,
        logits_dtype=logits_dtype,
        fixed_mask=None if learn_masks else init_support_mask,
```

`src/compression/builders.py` · L185–L195 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    if weight_shape[1] % dense_groupsize != 0:
        raise ValueError(
            f"NVFP4 requires weight width divisible by {dense_groupsize}, got {weight_shape[1]}."
        )
    expected_scale_shape = (weight_shape[0], weight_shape[1] // dense_groupsize)
    if tuple(init_scales.shape) != expected_scale_shape:
        raise ValueError(
            f"NVFP4 expects init_scales with shape {expected_scale_shape}, got {tuple(init_scales.shape)}."
        )
    if not torch.isfinite(init_scales).all() or torch.any(init_scales <= 0):
        raise ValueError("NVFP4 requires finite positive init_scales.")
```

`src/compression/builders.py` · L198–L203 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def _check_init_consistency(device, init_compressed_weight, init_dense_weight, init_support_mask):
    support = init_support_mask.to(device=device, dtype=torch.bool)
    dense = init_dense_weight.to(device=device)
    q_expected = dense.masked_fill(~support, 0)
    if not torch.allclose(init_compressed_weight.to(device=device, dtype=dense.dtype), q_expected):
        raise ValueError("init_compressed_weight must equal init_dense_weight with masked positions zeroed.")
```

`src/compression/expert_compressor.py` · L59–L63 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if self.learn_weights:
            if weight_master_init is None:
                raise ValueError("learn_weights=True requires weight_master_init.")
            self.weight_master = nn.Parameter(weight_master_init.float().detach())
            self.register_buffer("W", None)
```

**Computation.** The builder verifies that the sparse tensor agrees with the dense candidates zeroed outside the saved support. Width must be divisible by 32 and initial scales must be finite, positive and shaped $[M,K/32]$. Make a fresh quantizer and initialize a detached, trainable FP32 master from the dense candidates. The initial scales pass validation but are not copied into trainable scale parameters. The teacher retains its original weights.

**Comparison** · *Match.* $V$ is a full-precision auxiliary variable. Its initial values include the rounded SGPTQ candidates at every position. The main body leaves that choice open.

### 21. Initialize the six pattern logits from mask overlap

**Main body.** §3.2 defines the scores $A_{r,p}$ and §3.4 says the starting point comes from SGPTQ. Algorithm 1, line 6, gives no conversion formula or dtype for $A$.

**Release code**

`configs/qwen3_30b/ours_gw2.yaml` · L61–L63 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
  strength: 4
  std: 0.01
  logits_dtype: bfloat16
```

`src/config.py` · L83 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    learn_masks: bool = True
```

`src/compression/builders.py` · L25–L32 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    groupsize = config.compression.groupsize
    std = config.refine.std
    strength = config.refine.strength
    prunen = config.compression.prunen
    prunem = config.compression.prunem
    learn_weight_values = bool(config.compression.learn_weight_values)
    learn_masks = bool(config.refine.learn_masks)
    logits_dtype = torch.float32 if config.refine.logits_dtype == "float32" else dtype
```

`src/compression/builders.py` · L90–L91 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    mask_logits_init = (sparsity.init_mask_logits(init_support_mask, std, strength)
                        if learn_masks else None)
```

`src/compression/sparsity/paired_4_8.py` · L37–L42 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def init_mask_logits(self, init_support_mask, std, strength):
        init_support_mask = init_support_mask.to(device=self.device, dtype=torch.bool)
        init_masks = self._extract_init_mask(init_support_mask)
        logits = torch.matmul(init_masks.float(), self.possible_masks.T.float())
        logits = logits - logits.mean(dim=-1, keepdim=True)
        return std * (torch.randn_like(logits) + logits * strength)
```

`src/compression/sparsity/paired_4_8.py` · L57–L73 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        block_mask = init_support_mask.reshape(-1, self.block_size)
        pair_view = block_mask.reshape(-1, 4, 2)

        pair_zero = (~pair_view).all(dim=-1)
        pair_nonzero = pair_view.all(dim=-1)
        valid_pairs = (pair_zero | pair_nonzero).all(dim=-1)
        valid_zero_count = pair_zero.sum(dim=-1) == 2

        matches = (block_mask.unsqueeze(1) == self.possible_masks.unsqueeze(0).bool()).all(dim=-1)
        valid_pattern = matches.sum(dim=-1) == 1
        valid = valid_pairs & valid_zero_count & valid_pattern
        if not valid.all():
            bad = (~valid).nonzero(as_tuple=False).flatten()[:8].tolist()
            raise ValueError(f"Support mask is not valid paired 4:8 sparsity; bad block ids: {bad}")

        matched_idx = matches.to(torch.int64).argmax(dim=-1)
        return self.possible_masks[matched_idx]
```

`src/compression/expert_compressor.py` · L47–L49 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if self.learn_masks:
            self.mask_logits = nn.Parameter(mask_logits_init.to(self.logits_dtype).detach())
            self.register_buffer("fixed_mask", None)
```

**Computation.** Check that every eight-bit keep mask matches exactly one pattern. Compute its dot product with each candidate in FP32. The six overlaps are 4 for itself, 2 for each of four one-pair alternatives and 0 for the complement. Their mean is 2. Draw independent entries with `randn_like` and set $A=0.01[\epsilon+4(\mathrm{overlap}-2)]$, then store as BF16 parameters. The pre-cast means are $0.08,0,-0.08$ for these three cases.

**Comparison** · *Release choice.* Noise and centering precede the BF16 cast. The initializer biases the support toward SGPTQ without freezing it.

## Joint refinement

### 22. Set the block’s optimizer and batch order

**Main body.** Algorithm 1, lines 7–15, repeats $T$ joint updates. §3.2 says gradients update both $A$ and $V$. The main body does not name the optimizer, batch sizes, learning rates or permutation.

**Release code**

`configs/qwen3_30b/ours_gw2.yaml` · L44–L54 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
  num_epochs: 10
  device_microbatch_size: 16
  warmup_steps: 0
  lr_decay_type: cosine
  scheduler_min_lr: 0.1
  masks_lr: 0.00025
  weights_lr: 5.0e-05
  weight_decay: 1
  lion_betas:
  - 0.9
  - 0.95
```

`src/config.py` · L91 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    mask_optimizer: str = "lion"
```

`src/config.py` · L97 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    mask_weight_decay: float = None
```

`src/config.py` · L106 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    sequential: str = None
```

`src/trainer.py` · L7 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
from lion_pytorch import Lion
```

`src/trainer.py` · L102–L118 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        weight_params = [p for n, p in named_params if n == 'weight_master']
        gsq_logit_params = [p for n, p in named_params if n == 'quant.logits']
        gsq_scale_params = [p for n, p in named_params if n == 'quant.scale']
        mask_params = [
            p for n, p in named_params
            if n not in ('weight_master', 'quant.logits', 'quant.scale')
        ]
        mask_wd = (refine.mask_weight_decay if refine.mask_weight_decay is not None
                   else refine.weight_decay)
        if mask_params:
            self.optimizer_params.append({
                'name': 'mask_logits',
                'params': mask_params,
                'lr': refine.masks_lr,
                'weight_decay': mask_wd,
                'lr_decay_tag': True,
            })
```

`src/trainer.py` · L135–L149 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if weight_params:
            self.optimizer_params.append({
                'name': 'weight_master',
                'params': weight_params,
                'lr': self.config.refine.weights_lr,
                'weight_decay': self.config.refine.weight_decay,
                'lr_decay_tag': True,
            })

    def _make_optimizer(self):
        """Lion over everything (default), or Adam on the mask logits and Lion on the rest."""
        betas = tuple(self.config.refine.lion_betas)
        which = (self.config.refine.mask_optimizer or 'lion').lower()
        if which == 'lion':
            return Lion(self.optimizer_params, betas=betas)
```

`src/trainer.py` · L197–L201 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        num_epochs = self.config.refine.num_epochs
        num_samples = train_all['input'].shape[0]
        batch_size = self.config.data.batch_size // self.world_size

        self.optimizer = self._make_optimizer()
```

`src/trainer.py` · L211–L223 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        num_training_steps = (num_samples + batch_size - 1) // batch_size * num_epochs
        steps_per_epoch = (num_samples + batch_size - 1) // batch_size
        self.scheduler = CustomLRScheduler(
            self.optimizer, num_training_steps,
            self.config.refine.warmup_steps,
            lr_decay_type=self.config.refine.lr_decay_type,
            min_lr=self.config.refine.scheduler_min_lr,
        )

        initial_temperature, final_temperature = self.config.refine.temperature
        initial_scale, final_scale = self.config.refine.scale

        step = 0
```

`src/trainer.py` · L227 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        micro = max(1, self.config.refine.device_microbatch_size)
```

`src/trainer.py` · L1195–L1202 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def get_random_batch_indices(self, num_samples, batch_size):
        perm = torch.randperm(num_samples)
        if self.use_dist:
            perm = perm.to(self.device)
            dist.broadcast(perm, src=0)
            perm = perm.cpu()
        for i in range(0, num_samples, batch_size):
            yield perm[i:i+batch_size]
```

**Computation.** Create a new Lion optimizer for each block. The parameter groups are BF16 logits at $2.5\times10^{-4}$ and FP32 masters at $5\times10^{-5}$, both with weight decay 1 and betas $(0.9,0.95)$. With $n$ local training sequences and $B=\lfloor64/P\rfloor$, use $S=10\lceil n/B\rceil$ updates. The default $P=1$ gives 128 batches per epoch and 1280 updates. Draw a CPU permutation each epoch. With multiple ranks broadcast rank 0’s permutation and apply it to each rank’s own contiguous shard.

**Comparison** · *Release choice.* Both variables train jointly. The trainer assumes a positive local batch and compatible shard lengths for collective calls. Changing the number of ranks can change both batches and the loss normalization.

### 23. Account for validation draws before and between epochs

**Main body.** Algorithm 1, lines 6–16, has no validation or checkpoint-selection step. The main body does not specify stochastic evaluation or a training RNG seed.

**Release code**

`src/trainer.py` · L261–L264 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            if epoch == 0:
                (_, init_val_hard, init_recon, init_block, init_sink,
                 init_blk_sink, init_blk_ord) = self._validate_epoch(
                    val_all, batch_size, temperature, scale, micro)
```

`src/trainer.py` · L320–L324 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                step += 1

            (avg_val_soft_loss, avg_val_hard_loss, avg_val_recon, avg_val_block, _,
             avg_val_blk_sink, avg_val_blk_ord) = \
                self._validate_epoch(val_all, batch_size, temperature, scale, micro)
```

`src/trainer.py` · L500–L506 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        num_batches = (val_all['input'].shape[0] + batch_size - 1) // batch_size
        with torch.no_grad():
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, val_all['input'].shape[0])
                s, h, r, b, k, bs, bo = self.validation_step(
                    val_all['input'][start_idx:end_idx], temperature, scale, microbatch_size)
```

`src/trainer.py` · L1108–L1114 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _build_weights(self, mode, temperature, scale):
        weights = {}
        for tensor_name, compressor in self.compressors.items():
            if mode == 'soft':
                w = compressor.forward(temperature, scale)
            else:
                w = hard_tensor(compressor)
```

`src/trainer.py` · L1132–L1138 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        soft_weights = self._build_weights('soft', temperature, scale)
        for i in range(accumulation_steps):
            micro_batch = batch[i*microbatch_size:(i+1)*microbatch_size].to(self.device)
            total_soft_loss += self.model.calculate_mse(micro_batch, soft_weights, self.train_attn, validation=True, fake_act_quant=self.config.compression.fake_quantize_activations) / accumulation_steps
        soft_weights.clear()

        hard_weights = self._build_weights('hard', temperature, scale)
```

`src/trainer.py` · L1146–L1152 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        for i in range(accumulation_steps):
            micro_batch = batch[i*microbatch_size:(i+1)*microbatch_size].to(self.device)
            total_hard_loss += self.model.calculate_mse(micro_batch, hard_weights, self.train_attn, validation=True, fake_act_quant=self.config.compression.fake_quantize_activations) / accumulation_steps
            if moe_layer:
                rse, rn, bse, bn, s8, stot, bs8, bs8n = self.model.moe_val_recon_metrics(
                    micro_batch, hard_weights,
                    fake_act_quant=self.config.compression.fake_quantize_activations)
```

`src/config.py` · L134 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    best_epoch_snapshot: bool = False
```

`src/config.py` · L139 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    scale_ft_epochs: int = 0
```

**Computation.** Before the first optimizer step and after every epoch, traverse the validation split under `no_grad`. Build one set of sampled weights per validation **batch**, reuse them across its microbatches, then build deterministic hard weights. The hard validation also checks the routed aggregate. With one process, 128 validation sequences give two soft draws per projection per pass. The calls consume random numbers even though the metrics select no parameters. No explicit training-time Torch seed was found in the entry path. Data seeds and the sharder seed do not fix the CPU permutation or CUDA noise.

**Comparison** · *Release choice.* Removing validation can change the future random stream. The default ships the last epoch without restoring a best snapshot or adding scale-only epochs.

### 24. Anneal the temperature and logit multiplier

**Main body.** §3.2, Eq. (2), and Algorithm 1, inputs and lines 7–9, supply a decreasing temperature $\tau_t$. The main body has no second logit multiplier schedule.

**Release code**

`configs/qwen3_30b/ours_gw2.yaml` · L55–L60 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
  temperature:
  - 2
  - 0.05
  scale:
  - 100
  - 500
```

`src/trainer.py` · L252–L259 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        for epoch in range(num_epochs):
            if seq_mode is not None and epoch == p1:
                self._switch_sequential_phase(
                    layer_name, (num_epochs - p1) * steps_per_epoch, logging)
            span = anneal_hi - anneal_lo
            t = min(1.0, max(0.0, (epoch - anneal_lo) / span)) if span > 0 else 0.0
            temperature = initial_temperature + (final_temperature - initial_temperature) * t
            scale = initial_scale + (final_scale - initial_scale) * t
```

`src/trainer.py` · L295–L304 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            for indices in self.get_random_batch_indices(num_samples, batch_size):
                temperature = initial_temperature + (final_temperature - initial_temperature) * step / (num_training_steps - 1)
                scale = initial_scale + (final_scale - initial_scale) * step / (num_training_steps - 1)
                loss = self.train_step(
                    train_all['input'][indices],
                    temperature,
                    scale,
                    micro
                )
                epoch_losses.append(loss)
```

`src/trainer.py` · L320 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                step += 1
```

**Computation.** Use the zero-based optimizer step $t$ within the block. The inner loop replaces the epoch-level settings for training. Set $u=t/(S-1)$, $\tau_t=2+(0.05-2)u$, $c_t=100+(500-100)u$. All microbatches of a step use these same scalars. The first validation uses the initial values, and each subsequent validation uses the epoch’s final step values.

**Comparison** · *Partial match.* Temperature annealing agrees. The added multiplier changes the logits relative to the noise, independently of the temperature.

### 25. Build fresh student weights inside each microbatch

**Main body.** Algorithm 1, lines 7–13, constructs one quantized triple for an expert at step $t$. The main body does not specify gradient accumulation or the lifetime of a draw within a step.

**Release code**

`src/trainer.py` · L977–L996 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def train_step(self, batch, temperature, scale, microbatch_size):
        self.optimizer.zero_grad(set_to_none=True)

        batch_size, seq_len, hidden_dim = batch.shape
        accumulation_steps = max(1, batch_size // microbatch_size)

        total_loss = 0.0

        for i in range(accumulation_steps):
            micro_batch = batch[i*microbatch_size:(i+1)*microbatch_size]

            compressed_weights = {}
            for tensor_name, compressor in self.compressors.items():
                # MoE always needs the per-expert grouped dict (_batched_expert_forward
                # keys on "...experts.{id}"); grouping is independent of world size.
                if self.model.is_moe:
                    prefix, leaf = tensor_name.rsplit(".", 1)
                    if prefix not in compressed_weights:
                        compressed_weights[prefix] = {}
                    compressed_weights[prefix][leaf] = compressor.forward(temperature, scale)
```

`src/trainer.py` · L1000–L1009 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            self.token_counter.arm_next_dispatch()
            try:
                soft_loss = self.model.calculate_mse(
                    micro_batch.to(self.device), compressed_weights, self.train_attn,
                    accumulation_steps=accumulation_steps,
                    fake_act_quant=self.config.compression.fake_quantize_activations,
                )
            finally:
                self.token_counter.disarm()
            total_loss += soft_loss / accumulation_steps
```

**Computation.** Clear gradients once. For actual local batch length $b$, run $m=\max(1,\lfloor b/16\rfloor)$ microbatches of at most 16 sequences. The default has four. A batch shorter than 16 runs once. A nonmultiple above 16 drops its tail. For each slice traverse all local compressors in insertion order and rebuild the nested dictionary keyed by expert and projection. This includes experts that will receive no rows. Dispatch and teacher evaluation happen inside `calculate_mse`, after sampling.

**Comparison** · *Release choice.* There are $m$ independent sets of relaxed weights per optimizer update. Sharing one draw across the entire batch changes its gradient.

### 26. Sample a relaxed mask and multiply the latent weights

**Main body.** §3.2, Eq. (2), and Algorithm 1, lines 8–10, draw independent $G_{t,r,p}\sim\operatorname{Gumbel}(0,1)$, set $\pi_{t,r,:}=\operatorname{softmax}((A_{r,:}+G_{t,r,:})/\tau_t)$, form $Z_{t,[r]}=\sum_p\pi_{t,r,p}\rho_p$ and compute $Y_t=Z_t\odot V$.

**Release code**

`src/compression/expert_compressor.py` · L91–L101 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _weight_source(self):
        return self.weight_master.float() if self.learn_weights else self.W

    def _sample_soft_mask(self, temperature, scale):
        eps = 1e-8
        u = torch.rand_like(self.mask_logits)
        noise = -torch.log(-torch.log(u + eps) + eps)
        return F.softmax(
            (self.mask_logits.float() * float(scale) + noise) / float(temperature),
            dim=-1,
        )
```

`src/compression/sparsity/paired_4_8.py` · L44–L45 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def apply_soft_mask(self, soft_mask, weight_shape):
        return torch.matmul(soft_mask, self.possible_masks.float()).reshape(weight_shape)
```

`src/compression/expert_compressor.py` · L120–L126 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def forward(self, temperature, scale=1.0):
        if self.learn_masks:
            soft_mask = self._sample_soft_mask(temperature, scale)
            mask_in_weight_shape = self.sparsity.apply_soft_mask(soft_mask, self.weight_shape)
        else:
            mask_in_weight_shape = self.fixed_mask.to(torch.float32)
        effective_weight = mask_in_weight_shape * self._weight_source()
```

`src/compression/expert_compressor.py` · L134 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        return self.quant.fake_quantize(effective_weight).to(self.dtype)
```

**Computation.** Draw uniforms like the BF16 logits. The nested logarithms use the BF16 uniform tensor with an additive $10^{-8}$ at each argument before addition to scaled FP32 logits. The softmax is over six patterns. Matrix multiplication with the FP32 pattern table expands each row of probabilities into eight mask entries. Equal pair coordinates and a sum of four per group follow from the convex combination. All four pairs can carry fractional mass. There is no hard sampling in this training forward.

**Comparison** · *Difference.* The release uses $(c_t A+G)/\tau_t$. A lower temperature sharpens a given noisy draw. Multiplying only $A$ also shifts the odds of which pattern wins against the noise.

### 27. Recompute the weight scales on the masked tensor

**Main body.** §3.2, Eq. (3), §3.4, Eq. (5), and Algorithm 1, line 11, use $a_b=\|Y_{t,[b]}\|_\infty/6$, $\gamma_t=448/\max_b a_b$ and $s_{t,b}=\Pi_{\mathrm{E4M3}}(\gamma_t a_b)/\gamma_t$. Scale gradients stop.

**Release code**

`src/config.py` · L104 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    scale_grad_p: float = None
```

`src/compression/quant/nvfp4.py` · L84–L89 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self.register_buffer("idx", torch.arange(cols, device=device) // groupsize)
        self.scale_grad_p = scale_grad_p
        self._coupling_stats = coupling_stats
        self.register_buffer("scale_eps", torch.tensor(SCALE_EPS, device=device, dtype=torch.float32))
        self.register_buffer("scale_min", torch.tensor(FP8_E4M3_MIN_POSITIVE, device=device, dtype=torch.float32))
        self.register_buffer("scale_max", torch.tensor(FP8_E4M3_MAX, device=device, dtype=torch.float32))
```

`src/compression/quant/nvfp4.py` · L170–L176 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _training_scale_per_col(self, effective_weight):
        # Scales are observer metadata only: recompute from current weights,
        # but do not flow gradients through the amax/FP8 projection path.
        with torch.no_grad():
            scales = self._compute_scales(effective_weight)
            hard_scales, global_scale = self._project_hard_scales(scales)
            return hard_scales[:, self.idx] / global_scale
```

`src/compression/quant/nvfp4.py` · L184–L199 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if not torch.isfinite(effective_weight).all():
            raise ValueError("NVFP4Quant effective weights must be finite.")

        blocks = effective_weight.float().reshape(self.weight_shape[0], -1, self.groupsize)
        scales = blocks.abs().amax(dim=-1) / FP4_E2M1_MAX
        if not torch.isfinite(scales).all():
            raise ValueError("NVFP4Quant recomputed scales must be finite.")
        return torch.clamp(scales, min=self.scale_eps)

    def _project_hard_scales(self, scales):
        global_scale = self._compute_global_scale(scales)
        scaled = torch.clamp(scales * global_scale, min=self.scale_min, max=self.scale_max)
        projected = fp8_project(scaled)
        if not torch.isfinite(projected).all() or torch.any(projected <= 0):
            raise ValueError("NVFP4Quant hard scales must be finite and positive.")
        return projected, global_scale
```

`src/compression/quant/nvfp4.py` · L201–L207 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _compute_global_scale(self, scales):
        if not torch.isfinite(scales).all() or torch.any(scales < 0):
            raise ValueError("NVFP4Quant scales must be finite and non-negative.")
        max_scale = scales.amax().to(torch.float32)
        if max_scale <= 0:
            return torch.ones(1, device=self.device, dtype=torch.float32)
        return (self.scale_max / max_scale).reshape(1).to(torch.float32)
```

`src/compression/quant/nvfp4.py` · L52–L53 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def fp8_project(x):
    return x.to(torch.float8_e4m3fn).to(torch.float32)
```

**Computation.** For one projection, reshape FP32 values to $[M,K/32,32]$ and reduce only the last axis. Clamp after dividing by six to at least $10^{-12}$. Reduce across **all** rows and groups of this projection to obtain the scalar multiplier. Clamp multiplied scales to $[2^{-9},448]$ before the float8 E4M3FN round-trip. Expand by column index $\lfloor j/32\rfloor$ and divide by the global multiplier. The nonpositive maximum fallback is one, but the earlier floor makes an all-zero matrix use positive raw scales. An invalid nonfinite input raises.

**Comparison** · *Match with guards.* Away from the clamps this is Eq. (5). A change in a single pair may move all four groups in its scale block and, through the global maximum, scales elsewhere in the matrix. The default has no learned or surrogate scale gradient.

### 28. Round weights to E2M1 and differentiate through the projection

**Main body.** §3.2, Eq. (3), defines $Q_w(Y)_{[b]}=s_b\Pi_{\mathcal G_w}(Y_{[b]}/s_b)$. The paragraph after Eq. (3) prescribes a straight-through estimator. Algorithm 1, lines 11–13, assembles the three projected matrices.

**Release code**

`src/compression/quant/nvfp4.py` · L31–L49 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def fp4_project(x):
    with torch.no_grad():
        sign = torch.sign(x)
        ax = x.abs()
        q = torch.empty_like(ax)
        q[ax <= 0.25] = 0.0
        q[(ax > 0.25) & (ax < 0.75)] = 0.5
        q[(ax >= 0.75) & (ax <= 1.25)] = 1.0
        q[(ax > 1.25) & (ax < 1.75)] = 1.5
        q[(ax >= 1.75) & (ax <= 2.5)] = 2.0
        q[(ax > 2.5) & (ax < 3.5)] = 3.0
        q[(ax >= 3.5) & (ax <= 5.0)] = 4.0
        q[ax > 5.0] = 6.0
        return q * sign


def fp4_ste(x):
    projected = fp4_project(x.float())
    return x + (projected.to(x.dtype) - x).detach()
```

`src/compression/quant/nvfp4.py` · L91–L98 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def fake_quantize(self, effective_weight):
        if self.scale_grad_p is None:
            scale_per_col = self._training_scale_per_col(effective_weight)
        else:
            scale_per_col = self._surrogate_scale_per_col(effective_weight)
        r = effective_weight / scale_per_col
        values = fp4_ste(r)
        out = values * scale_per_col
```

`src/compression/quant/nvfp4.py` · L103 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        return out
```

`src/compression/expert_compressor.py` · L134 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        return self.quant.fake_quantize(effective_weight).to(self.dtype)
```

**Computation.** Normalize by the expanded effective scale. The explicit intervals assign midpoint magnitudes $0.25,0.75,1.25,1.75,2.5,3.5,5$ to $0,1,1,2,2,4,4$, respectively. Restore sign, use the detached difference in the quoted order, rescale and cast to BF16. Holding $s$ constant makes the surrogate derivative of $s\,\mathrm{STE}(Y/s)$ with respect to $Y$ the identity even beyond the largest bin. Thus $V$ receives the upstream derivative multiplied by $Z$, and $Z$ receives it multiplied by $V$ before the pattern and softmax derivatives.

**Comparison** · *Match.* The forward implements nearest E2M1 projection and the backward follows the stated estimator. The main body leaves these midpoint inequalities and cast boundaries unspecified.

### 29. Recompute the routing and teacher for the current slice

**Main body.** §3.4 states that routing runs once, caches $X_{\ell,e},w_{\ell,e},Y_{\ell,e}$ and synchronizes only after finalization. Algorithm 1 puts lines 3–5 outside lines 7–15.

**Release code**

`src/models/qwen3_moe.py` · L374–L401 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        gate_p = getattr(self, "gate_weight_exponent", 0.0)
        gate_weighted = gate_p > 0
        B, T, H = mlp_input_batch.shape
        with torch.no_grad():
            hidden = layer.post_attention_layernorm(mlp_input_batch)
            x_flat = hidden.reshape(B * T, H)

            top_k, norm_topk_prob = self._router_config(layer)
            router_logits = self._router_logits(layer, hidden)
            routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float)
            topw, topi = torch.topk(routing_weights, top_k, dim=-1)
            if gate_weighted and norm_topk_prob:
                topw = topw / topw.sum(dim=-1, keepdim=True)

            tok_idx_flat = torch.arange(B * T, device=device, dtype=torch.long).repeat_interleave(top_k)
            eid_flat = topi.reshape(-1).to(torch.long)
            if gate_weighted:
                w_flat = topw.reshape(-1).to(self.dtype)

            owner_lut = self._owner_lut.to(device)
            owners_flat = owner_lut[eid_flat]
            perm = torch.argsort(owners_flat, stable=True)
            owners_flat = owners_flat.index_select(0, perm)
            send_idx_flat = tok_idx_flat.index_select(0, perm)
            send_eid_flat = eid_flat.index_select(0, perm)
            if gate_weighted:
                send_w_flat = w_flat.index_select(0, perm)
            send_x_flat = x_flat.index_select(0, send_idx_flat)
```

`src/models/qwen3_moe.py` · L403–L418 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            world_size = self.world_size
            in_sizes_tensor = torch.bincount(owners_flat, minlength=world_size).to(torch.long)
            all_sizes = [torch.empty_like(in_sizes_tensor) for _ in range(world_size)]
            dist.all_gather(all_sizes, in_sizes_tensor, group=pg)
            recv_sizes = torch.stack(all_sizes)[:, self.rank]
            out_split_sizes = recv_sizes.tolist()
            in_split_sizes = in_sizes_tensor.tolist()

            xin = AllToAllTokens.apply(send_x_flat, out_split_sizes, in_split_sizes, pg)
            eids = AllToAllTokens.apply(send_eid_flat.unsqueeze(1), out_split_sizes, in_split_sizes, pg).squeeze(1)
            if gate_weighted:
                w_local = AllToAllTokens.apply(send_w_flat.unsqueeze(1), out_split_sizes, in_split_sizes, pg)

        with torch.no_grad():
            out_fp = self._batched_expert_forward(xin, eids, compressed_weights=None)
        out_q = self._batched_expert_forward(xin, eids, compressed_weights=compressed_weights, fake_act_quant=fake_act_quant)
```

**Computation.** The loss routine independently repeats normalization, routing and dispatch under `no_grad`. The positive gate exponent enables both coefficient communication and the optional selected-sum normalization. On each owner, both forwards consume the same `xin` and `eids`. The teacher call has neither compressed weights nor fake activation quantization. Only the second call connects the loss to the current projections.

**Comparison** · *Difference.* The stored post-attention state avoids repeating attention. It does not eliminate top-$k$, cross-rank exchanges or teacher computation. With identical deterministic routes the paired examples are equivalent, but the synchronization schedule differs.

### 30. Fake-quantize expert activations and form the student

**Main body.** §3.3, Eq. (4), uses $\widetilde f^{Q_a}_{\ell,e}$. §3.4, following Eq. (5), calls for independent dynamic scales for the input and the intermediate SwiGLU activation. Its grouped execution paragraph specifies 32-element activation blocks.

**Release code**

`src/models/qwen3_moe.py` · L234–L252 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        def _q(x):
            # Activation scale block must align with the weight's dense scale group
            # (= self.groupsize) so the sparse NVFP4 microscale matmul factors per block.
            return fake_quantize_activation_nvfp4(x, groupsize=self.groupsize) if fake_act_quant else x

        offset = 0
        for i, eid_val in enumerate(unique_eids.tolist()):
            n = counts[i].item()
            inp_e = sorted_x[offset:offset + n]

            if compressed_weights is not None:
                key = f"{layer_key}.mlp.experts.{eid_val}"
                qw = compressed_weights[key]
                gate_out = F.linear(_q(inp_e), qw["gate_proj"][0] if isinstance(qw["gate_proj"], tuple) else qw["gate_proj"])
                up_out = F.linear(_q(inp_e), qw["up_proj"][0] if isinstance(qw["up_proj"], tuple) else qw["up_proj"])
                hidden = F.silu(gate_out) * up_out
                out_e = F.linear(_q(hidden), qw["down_proj"][0] if isinstance(qw["down_proj"], tuple) else qw["down_proj"])
            else:
                out_e = self._expert_module(layer, eid_val)(inp_e)
```

`src/compression/activation_quant.py` · L14 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
ACT_AMAX_EPS = 1e-8
```

`src/compression/activation_quant.py` · L32–L52 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def fake_quantize_activation_nvfp4(x, groupsize=NVFP4_GROUPSIZE):
    if x.shape[-1] % groupsize != 0:
        raise ValueError(
            f"fake_quantize_activation_nvfp4: last dim ({x.shape[-1]}) "
            f"must be divisible by groupsize ({groupsize})."
        )

    x32 = x.float()
    amax_t = x32.detach().abs().amax().clamp(min=ACT_AMAX_EPS)
    g = (FP8_E4M3_MAX * FP4_E2M1_MAX) / amax_t

    grouped = x32.reshape(*x32.shape[:-1], -1, groupsize)
    amax_g = grouped.detach().abs().amax(dim=-1, keepdim=True).clamp(min=ACT_AMAX_EPS)
    s_g_raw = (amax_g * g / FP4_E2M1_MAX).clamp(
        min=FP8_E4M3_MIN_POSITIVE, max=FP8_E4M3_MAX
    )
    s_g = fp8_project(s_g_raw)

    scale_per_elem = (s_g / g).expand_as(grouped).reshape_as(x32)
    x_q = fp4_ste(x32 / scale_per_elem) * scale_per_elem
    return x_q.to(x.dtype)
```

**Computation.** For a single expert’s received slice, let $g=2688/\max(\|x\|_\infty,10^{-8})$. This maximum spans all token rows and features in that call. Reshape only the last axis into 32s. Compute each block maximum with the same floor, multiply by $g$, divide by six, clamp, round through E4M3FN and divide by $g$. Both maxima are detached. Apply the previous FP4 STE in FP32 and return the input dtype. The wrapper passes 32 explicitly, overriding the standalone helper’s default of 16.

**Comparison** · *Match with extra detail.* Gate and up separately quantize the same input with identical deterministic arithmetic. Apply SiLU to gate only, multiply by up, quantize the product with a new tensor maximum, then apply down with no further output quantizer. The main body does not specify the reduction over the current expert’s rows or the floors.

### 31. Compute the gate-weighted loss and accumulate gradients

**Main body.** §3.3, Eq. (4), and Algorithm 1, line 14, use $\mathcal L^{\rm rw}_{\ell,e}=\|\operatorname{diag}(w_{\ell,e})(Y_{\ell,e}-\widetilde f_{\ell,e}^{Q_a})\|_F^2$. A token contributes in proportion to its squared router coefficient.

**Release code**

`configs/qwen3_30b/ours_gw2.yaml` · L64 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
  gate_weight_exponent: 2
```

`src/config.py` · L158 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    token_weight_clip_k: float = 0.0
```

`src/models/base.py` · L45–L46 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    if not k or k <= 0 or out_fp is None or out_fp.shape[0] == 0:
        return None
```

`src/models/qwen3_moe.py` · L422–L438 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        clip = token_clip_weights(out_fp, getattr(self, "token_weight_clip_k", 0.0))
        if gate_weighted or clip is not None:
            # weight each (token,expert) row by g^p (p = gate_weight_exponent):
            # p=1 is a Jensen upper bound on the block-output error ||sum_e g_e d_e||^2,
            # p=2 its exact diagonal. Weighted mean keeps the loss scale comparable across p.
            if gate_weighted:
                wp = w_local.float().pow(gate_p)
            else:
                wp = torch.ones(out_fp.shape[0], 1, device=out_fp.device, dtype=torch.float)
            if clip is not None:
                wp = wp * clip
            diff2 = (out_q - out_fp).float().pow(2)
            total_mse = (wp * diff2).sum() / (wp.sum().clamp_min(1e-8) * diff2.shape[-1])
        else:
            total_mse = self.loss_fn(out_q, out_fp)
        if not validation:
            (total_mse / accumulation_steps).backward()
```

**Computation.** Let $\delta_i$ be the BF16 student-minus-teacher difference promoted to FP32, and $w_i$ the dispatched BF16 coefficient promoted to FP32. Clipping is disabled. Within one owner’s microbatch, over **all** received token–expert rows, the scalar is

$$
L_{\rm local}=\frac{\sum_i w_i^2\sum_{j=1}^{d}\delta_{ij}^2}{d\,\max(10^{-8},\sum_i w_i^2)}.
$$

Backpropagate $L_{\rm local}/m$ immediately. Four default slices thus contribute four equally weighted means. A token sent to multiple experts contributes separate squared residuals. Cross terms between experts do not enter this loss.

**Comparison** · *Partial match.* Reversing the residual sign disappears on squaring. Gates 0.8 and 0.2 give a nominal 16-fold numerator ratio for equal errors, as in Eq. (4). The local normalization changes the relative importance of microbatches with unequal total gate mass. It is neither a per-expert normalization nor a single normalization over the full batch.

### 32. Update the learning rates and take one Lion step

**Main body.** §3.2, after Eq. (3), and Algorithm 1, lines 14–15, update $A,V$ from the reconstruction gradient. §3.4 places the expert optimizations on their owning devices. The main body does not give a learning-rate rule or optimizer recurrence.

**Release code**

`src/trainer.py` · L1219–L1236 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self.current_step = 0

        self.initial_lrs = [group['lr'] for group in self.optimizer.param_groups]

    def step(self):
        for i, group in enumerate(self.optimizer.param_groups):
            tag = group.get('lr_decay_tag')
            init_lr = self.initial_lrs[i]

            if tag:
                group['lr'] = self._compute_lr(init_lr)

        self.current_step += 1

    def _compute_lr(self, base_lr):
        step = self.current_step
        if step < self.warmup_steps:
            return base_lr * (self.min_lr + (1 - self.min_lr) * step / self.warmup_steps)
```

`src/trainer.py` · L1238–L1248 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        decay_step = step - self.warmup_steps
        decay_total = self.total_steps - 1 - self.warmup_steps
        if decay_total == 0:
            progress = 1
        else:
            progress = decay_step / decay_total

        if self.lr_decay_type == 'linear':
            return base_lr * (self.min_lr + (1 - self.min_lr) * (1 - progress))
        elif self.lr_decay_type == 'cosine':
            return base_lr * (self.min_lr + 0.5 * (1 - self.min_lr) * (1 + math.cos(math.pi * progress)))
```

`src/trainer.py` · L1011–L1027 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        self.scheduler.step()
        if not self.model.is_moe and self.use_dist:
            self.average_grads()
        if self.config.refine.logit_grad_diagnostics:
            self._probe_logit_gradients()
        self.optimizer.step()

        compressed_weights.clear()

        if self.use_dist:
            pg = dist.group.WORLD
            t = torch.tensor(total_loss, device=self.device, dtype=torch.float32)
            if self.model.is_moe:
                dist.all_reduce(t, op=dist.ReduceOp.SUM, group=pg)
            else:
                dist.all_reduce(t, op=dist.ReduceOp.AVG, group=pg)
            total_loss = t.item()
```

**Computation.** The scheduler writes rates **before** the step and increments its own counter. With zero warmup multiply each initial rate by $0.1+0.45[1+\cos(\pi t/(S-1))]$. The last rate is one tenth of the initial one. For the standard Lion interpretation, with parameter $\theta$, gradient $g$, rate $\eta$ and initially zero momentum $m_{\rm old}$, multiply $\theta$ by $1-\eta\lambda$, subtract $\eta\,\operatorname{sign}(0.9m_{\rm old}+0.1g)$, then set $m_{\rm new}=0.95m_{\rm old}+0.05g$. Here $\lambda=1$. The exact step is delegated to `lion_pytorch.Lion`. No gradient averaging runs for MoE. The distributed sum after the step operates on the reporting scalar.

**Comparison** · *Match on update scope, gap on arithmetic.* Only owned compressors change. The standard Lion recurrence explains the imported optimizer, whose version has a lower bound only. Its exact operation order, treatment of missing gradients and state rounding are outside this Git tree.

### 33. Distinguish the diagnostic routed sum from the fitted error

**Main body.** §3.3, Eq. (4), defines a separate loss for each expert. Algorithm 1 fits experts in parallel at line 4 and combines their outputs in the finalized block at line 19. The main body gives no alternate validation objective for selecting the checkpoint.

**Release code**

`src/models/qwen3_moe.py` · L289–L302 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        out_fp = self._batched_expert_forward(xin, eids, compressed_weights=None)
        out_q = self._batched_expert_forward(xin, eids, compressed_weights=compressed_weights,
                                             fake_act_quant=fake_act_quant)
        delta = (out_q - out_fp).float()

        recon_se = delta.pow(2).sum()
        recon_n = torch.tensor(float(delta.numel()), device=self.device)

        weighted = (win.float() * delta).to(self.dtype)
        returned = AllToAllTokens.apply(weighted, in_split_sizes, out_split_sizes, pg).float()
        y_flat = x_flat.new_zeros((B * T, H), dtype=torch.float)
        y_flat.index_add_(0, send_idx_flat, returned)
        block_se = y_flat.pow(2).sum()
        block_n = torch.tensor(float(y_flat.numel()), device=self.device)
```

`src/trainer.py` · L234 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        snapshot_on = self.config.refine.best_epoch_snapshot
```

`src/trainer.py` · L405–L407 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if snapshot_on:
            self._restore_best_epoch(layer_name, best_state, best_epoch, best_val_hard,
                                     last_val_hard, num_epochs, logging, best_metrics)
```

`src/trainer.py` · L417–L418 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if self.config.refine.scale_ft_epochs > 0:
            self._scale_finetune_layer(layer_name, train_all, val_all, batch_size, micro, logging)
```

**Computation.** Hard validation computes an unweighted squared sum over routed rows. It also weights each residual in FP32, casts to model dtype, sends it back to its source, accumulates by token in FP32 and squares **after** summing. This includes the off-diagonal terms $2w_{te}w_{tf}\langle\delta_{te},\delta_{tf}\rangle$ absent from the fit. Neither diagnostic replaces the training loss. The restoration and extra fitting branches are disabled by the defaults above.

**Comparison** · *Match.* These computations do not add a joint routed-output gradient or change the final epoch chosen for export.

## Hard selection and prefix replay

### 34. Select the hard mask and quantize again

**Main body.** §3.4 and Algorithm 1, lines 16–18, set $Z^\star_{[r]}=\rho_{\arg\max_p A_{r,p}}$ for each projection and return $Q_w(Z^\star\odot V)$.

**Release code**

`src/compression/expert_compressor.py` · L103–L106 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def hard_mask(self):
        if self.learn_masks:
            return self.sparsity.hard_mask(self.mask_logits, self.weight_shape)
        return self.fixed_mask
```

`src/compression/sparsity/paired_4_8.py` · L47–L49 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def hard_mask(self, mask_logits, weight_shape):
        idx = torch.argmax(mask_logits, dim=-1)
        return self.possible_masks[idx].reshape(weight_shape).bool()
```

`src/compression/expert_compressor.py` · L136–L144 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def get_hard_weights(self):
        hard_mask = self.hard_mask()
        if self.quant is None:
            output = hard_mask.to(self.dtype) * self._weight_source()
            return output.to(self.dtype), hard_mask

        effective_weight = hard_mask.to(torch.float32) * self._weight_source()
        output, scales, global_scale = self.quant.quantize_hard(effective_weight)
        return output.to(self.dtype), scales, global_scale, hard_mask
```

`src/compression/quant/nvfp4.py` · L153–L158 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def quantize_hard(self, effective_weight):
        scales = self._compute_scales(effective_weight)
        hard_scales, global_scale = self._project_hard_scales(scales)
        scale_per_col = hard_scales[:, self.idx] / global_scale
        values = fp4_ste(effective_weight / scale_per_col)
        return values * scale_per_col, hard_scales, global_scale
```

`src/compression/expert_compressor.py` · L213–L216 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def hard_pair(compressor):
    weight, scales, global_scale, mask = split_hard_output_full(compressor.get_hard_weights())
    if global_scale is not None:
        return weight, scales, global_scale, mask
```

`src/trainer.py` · L420–L435 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        for tensor_name, compressor in self.compressors.items():
            if self.train_attn:
                self.model.update_compressed_weights(tensor_name, hard_pair(compressor))
            else:
                if "gate_proj" in tensor_name:
                    base = tensor_name[: -len(".gate_proj")]
                    pairs = {
                        "gate_proj": hard_pair(compressor),
                        "up_proj": hard_pair(self.compressors[f"{base}.up_proj"]),
                        "down_proj": hard_pair(self.compressors[f"{base}.down_proj"])
                    }
                    if self.model.is_moe or self.global_rank == 0:
                        self.model.save_to_disc(base, pairs)

        if self.use_dist:
            dist.barrier()
```

**Computation.** Use the first maximum in the six-pattern table for a tie. No Gumbel noise, temperature or sampling multiplier enters. Multiply the FP32 master by the Boolean mask converted to FP32. Repeat the full scale calculation on this hard tensor, divide by the newly expanded scales, project and reconstruct. Return the BF16 numerical matrix, E4M3-projected scale values held in FP32, one FP32 global multiplier and the Boolean mask. The trainer emits a gate/up/down tuple set per expert and waits at a barrier when distributed.

**Comparison** · *Match.* The scale and codes come from the hard support. Simply zeroing positions in the last soft forward would retain the wrong scales and values.

### 35. Serialize the intermediate projection and expert shards

**Main body.** §3.4, following Eq. (5), calls for E2M1 values, sparse metadata and one UE4M3 scale per 32 logical weights. Algorithm 1, lines 17–19, leaves intermediate storage and reload unspecified.

**Release code**

`src/models/base.py` · L191–L203 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        weights = self.quantization_config.config_groups.group_0.weights
        weights.group_size = self.groupsize
        # default 16 bit (no quant) if no full-config call has run yet
        weights.num_bits = getattr(self, "_init_wbits", 16)
        if self.is_nvfp4:
            weights.num_bits = 4
            weights.type = QuantizationType.FLOAT
            weights.symmetric = True
            weights.strategy = QuantizationStrategy.TENSOR_GROUP
            weights.scale_dtype = FP8_E4M3_DATA.dtype
            weights.zp_dtype = FP8_E4M3_DATA.dtype
            weights.observer = "memoryless_minmax"
        return weights
```

`src/models/base.py` · L781–L793 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def save_to_disc(self, pfx, pairs):
        os.makedirs(self.save_dir, exist_ok=True)
        to_save = {}
        for name, pair in pairs.items():
            base = f'{pfx}.{name}'
            weight, scale, global_scale, mask = self._split_weight_payload(pair)
            if self._scale_is_sparse_only(scale):
                self._compress_and_store_sparse_weight(to_save, base, weight, mask)
            else:
                self._compress_and_store_weight(to_save, base, weight, scale, global_scale)
        safe = pfx.replace('.', '_')
        path = os.path.join(self.save_dir, f"{safe}.safetensors")
        safe_save_file(to_save, path)
```

`src/models/base.py` · L212–L223 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if global_scale is not None:
            global_scale = global_scale.to(torch.float32).reshape(1)
            compressed = NVFP4PackedCompressor().compress_weight(
                weight=weight,
                scale=scale,
                global_scale=global_scale,
                quantization_args=quantization_args,
            )
            to_save[base + ".weight_packed"] = compressed["weight_packed"]
            to_save[base + ".weight_scale"] = compressed["weight_scale"]
            to_save[base + ".weight_global_scale"] = global_scale
            return
```

`src/compression/ct_compat.py` · L72–L75 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
if not LEGACY_API:
    from compressed_tensors.compressors.nvfp4.base import (
        NVFP4PackedCompressor as _NVFP4,
    )
```

`src/compression/ct_compat.py` · L124–L127 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _eager():
        # Registered Triton backends run on CUDA inputs; 0.14 had only the eager
        # torch path, so pin that one for bit-for-bit reproducibility.
        return patch_attr(_impl_backend, "ENFORCE_EAGER", True)
```

`src/compression/ct_compat.py` · L134–L143 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            sd = {"weight": weight, "weight_scale": scale,
                  "weight_global_scale": global_scale}
            if zero_point is not None:
                sd["weight_zero_point"] = zero_point
            with _eager():
                out = _NVFP4.compress(sd, _scheme(quantization_args))
            packed = out["weight_packed"]
            if device is not None:
                packed = packed.to(device)
            return {"weight_packed": packed, "weight_scale": out["weight_scale"]}
```

**Computation.** Each `model.layers.L.mlp.experts.E` gets a safetensors shard with dots in the file stem replaced by underscores. The NVFP4 branch takes the numerical BF16 weight and both scales into the eager compressed-tensors adapter. It writes `weight_packed`, `weight_scale` and the reshaped one-element FP32 `weight_global_scale` per projection. The hard mask travels in the tuple but is omitted by this branch. The packed weight still spans all $K$ positions, including zero pairs.

**Comparison** · *Partial match and dependency gap.* This is the replay representation. The sparse disk metadata is constructed later from bytes. The external `compressed-tensors==0.19.0` implementation of `_NVFP4.compress` is not in the checkout, so exact re-encoding of the BF16 values cannot be certified from these lines.

### 36. Decode the just-written block into the model

**Main body.** Algorithm 1, lines 18–19, and §3.4 assemble the finalized experts for prefix propagation. The main body does not prescribe a codec round trip.

**Release code**

`main.py` · L269–L271 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if GLOBAL_RANK == 0:
                    logger.logger.info(f"Loading quantized weights for layer: {current_layer}")
                model.load_from_disc(current_layer)
```

`src/models/qwen3_moe_fused.py` · L376–L386 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if name.endswith(".weight_packed"):
                    base = name[: -len(".weight_packed")]
                    if f"{base}.weight_global_scale" in tensor_names:
                        compressed_data = {
                            "weight_packed": tensors[f"{base}.weight_packed"],
                            "weight_scale": tensors[f"{base}.weight_scale"],
                            "weight_global_scale": tensors[f"{base}.weight_global_scale"],
                        }
                        W_deq = NVFP4PackedCompressor().decompress_weight(
                            compressed_data, quantization_args
                        )
```

`src/models/qwen3_moe_fused.py` · L394 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                    self._write_weight(f"{base}.weight", W_deq)
```

`src/models/qwen3_moe_fused.py` · L333–L341 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _write_weight(self, name, value):
        """set_module_tensor_to_device(model, name, ...) that also reaches fused experts."""
        if name.endswith(".weight"):
            m = self._EXPERT_LINEAR_RE.match(name[: -len(".weight")])
            if m is not None:
                self._write_expert_weight(m.group("layer"), int(m.group("eid")),
                                          m.group("proj"), value)
                return
        set_module_tensor_to_device(self.model, name, self.device, value=value, dtype=self.dtype)
```

`src/compression/ct_compat.py` · L109–L112 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        args = _as_args(args)
        if scale.ndim == 2 and scale.shape[1] > 1:
            args = args.model_copy(update={"group_size": n_cols // scale.shape[1]})
        return QuantizationScheme(targets=["Linear"], weights=args)
```

`src/compression/ct_compat.py` · L145–L156 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        def decompress_weight(self, compressed_data, quantization_args=None):
            packed = compressed_data["weight_packed"]
            scale = compressed_data["weight_scale"]
            sd = {"weight_packed": packed, "weight_scale": scale,
                  "weight_global_scale": compressed_data["weight_global_scale"]}
            if quantization_args is None:
                quantization_args = QuantizationArgs(
                    num_bits=4, type="float", strategy="tensor_group", group_size=16,
                    symmetric=True)
            scheme = _scheme_from_shapes(quantization_args, packed.shape[1] * 2, scale)
            with _eager():
                return _NVFP4.decompress(sd, scheme)["weight"]
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L1118–L1119 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        scale_exp = scale.repeat_interleave(SF_BLOCK, dim=-1)
+        deq.append(fp4_vals * scale_exp / g)  # float32
```

**Computation.** Read the dense packed bytes, local scales and global multiplier. Infer logical width as twice the packed width, then divide by scale width when it exceeds one. For an E2M1 value $v_{r,j}$, the intended reconstruction is $v_{r,j}S_{r,\lfloor j/32\rfloor}/\gamma$. The adapter delegates decompression to the eager external library. Write into the same local fused slices described earlier with a cast to model dtype. The unfused wrapper has per-projection destinations. The final excerpt is the patch’s test decoder, included to make its numerical convention explicit.

**Comparison** · *Match at the block boundary.* Replay uses the serialized weight path. Exact round-trip rounding inside the dependency remains unverified.

### 37. Advance all three state buffers and repeat

**Main body.** §3.3 and §3.4, Algorithm 1, lines 19–21, require $H_{\ell+1}=\operatorname{Block}_{\ell}(H_\ell;\{\theta^\star_{\ell,e}\}_e)$ so later experts observe accumulated prefix error.

**Release code**

`configs/qwen3_30b/ours_gw2.yaml` · L70 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
  ppl_eval_every_n_layers: 6
```

`main.py` · L256–L257 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                _ppl_n = config.training.ppl_eval_every_n_layers
                _ppl_off = _ppl_n <= 0 or (num_layers and _ppl_n > num_layers)
```

`main.py` · L262–L263 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if not _ppl_off and (count - 1) % _ppl_n == 0:
                    dataset_ppl = model.ppl_evaluation(count - 1)
```

`src/models/qwen3_moe.py` · L622–L630 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        dataset = get_dataset("open_thoughts", self.tokenizer)
        testloader = prepare_test_dataloader(
                dataset=dataset["test"],
                tokenizer=self.tokenizer,
                seqlen=self.model.seqlen,
                batch_size=4,
                world_size=self.world_size,
                rank=self.rank
            )
```

`src/models/qwen3_moe.py` · L647 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        for batch in testloader:
```

`src/evaluation/wiki_eval.py` · L77–L81 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    test_ds = TestDataset(dataset, tokenizer, seqlen)
    n = len(test_ds)
    per_rank = n // world_size
    shard = Subset(test_ds, list(range(rank * per_rank, (rank + 1) * per_rank)))
    loader = DataLoader(shard, batch_size=batch_size)
```

`main.py` · L277–L280 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if refine_enabled:
                    if model.is_moe:
                        model.get_mlp_output_all(train_all)
                        model.get_mlp_output_all(val_all)
```

`main.py` · L306–L308 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            model.get_layer_activations(gpt_all)

            model.offload_to_meta(current_layer)
```

`main.py` · L316 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            current_layer = model.move_to_next_layer()
```

`main.py` · L326–L331 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if next_was_trained:
                    model.load_from_disc(current_layer)
                elif count >= config.refine.start_layer:
                    model.move_layer_to_gpu(current_layer)
                else:
                    model.load_from_disc(current_layer)
```

`src/models/base.py` · L515–L520 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def get_mlp_output_all(self, data_all):
        num_samples = data_all['input'].shape[0]
        num_batches = (num_samples + self.batch_size - 1) // self.batch_size
        for batch_idx in range(num_batches):
            start_idx, end_idx = batch_idx * self.batch_size, min((batch_idx + 1) * self.batch_size, num_samples)
            data_all['input'][start_idx:end_idx] = self.get_mlp_output(data_all['input'][start_idx:end_idx].to(self.device)).detach().cpu()
```

`src/models/qwen3_moe.py` · L166–L175 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    @torch.no_grad()
    def get_mlp_output(self, mlp_input_batch):
        if not self._is_moe_layer(self.current_layer_idx):
            current_layer = self.get_layer_module(self.current_layer_idx)
            hidden_states = current_layer.post_attention_layernorm(mlp_input_batch)
            hidden_states = current_layer.mlp(hidden_states)
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]
            return hidden_states + mlp_input_batch
        return self.run_expert_parallel(mlp_input_batch)
```

`src/models/qwen3_moe.py` · L152–L154 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            hidden_states = current_layer.input_layernorm(x)
            attn_out, _ = current_layer.self_attn(hidden_states, **additional_layer_inputs)
            mlp_input = x + attn_out
```

`src/models/qwen3_moe.py` · L161–L164 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            else:
                out = self.run_expert_parallel(mlp_input)

            data_all['input'][start_idx:end_idx] = out.detach().cpu()
```

`src/models/qwen3_moe.py` · L260–L275 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def run_expert_parallel(self, mlp_input_batch, compressed_weights=None):
        pg = dist.group.WORLD

        x_flat, hidden, send_idx_flat, in_split_sizes, out_split_sizes, xin, win, eids, B, T, H = \
            self._dispatch_tokens(mlp_input_batch)

        out_local = self._batched_expert_forward(xin, eids, compressed_weights)
        xin = out_local * win

        returned = AllToAllTokens.apply(xin, in_split_sizes, out_split_sizes, pg)

        y_flat = x_flat.new_zeros(x_flat.shape)
        y_flat.index_add_(0, send_idx_flat, returned)
        y = y_flat.view(B, T, H)

        return y + mlp_input_batch
```

`src/models/qwen3_moe.py` · L221 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    def _batched_expert_forward(self, xin, eids, compressed_weights=None, fake_act_quant=False):
```

`src/models/qwen3_moe.py` · L251–L252 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
            else:
                out_e = self._expert_module(layer, eid_val)(inp_e)
```

**Computation.** Before reload, the configured interval also triggers an evaluation loader at zero-based layer indices $0,6,12,\ldots$. The resulting scalar does not choose weights. Iterating the loader without a dedicated generator can advance the CPU random stream used by later permutations. Exact replay therefore needs RNG states as well as the dataset seeds.

Training and validation already hold $U$, so run the MLP portion on them. Initialization still holds the full input, so rerun attention first. Dispatch as before. Multiply the local outputs by the routed coefficients in model dtype, reverse the all-to-all splits, add repeated token contributions into a model-dtype zero tensor by source index, reshape and add $U$. Overwrite the buffers, offload the current layer, load the next source block and repeat until none remains.

**Comparison** · *Match on prefix propagation, distinction in activation arithmetic.* The replay call supplies no compressed-weight dictionary or activation flag. The reloaded expert runs with decoded weights and ordinary BF16 activations. The main body does not expand $Q_a$ inside line 19. A fully activation-quantized serving prefix need not produce these calibration states.

## Portable checkpoint

### 38. Assemble the run with the base model

**Main body.** Algorithm 1, line 21, returns the finalized experts for all blocks. §3.4 fixes everything outside those experts. The main body does not specify run selection or file assembly.

**Release code**

`scripts/run_local.sh` · L24 · `584d78c3d24905c24a2574c29317c985328c9fef`

```bash
python save_model.py --config "${CONFIG}"
```

`configs/qwen3_30b/ours_gw2.yaml` · L66–L67 · `584d78c3d24905c24a2574c29317c985328c9fef`

```yaml
training:
  checkpoint_dir: checkpoints/
```

`save_model.py` · L562 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    cfg = load_config(args.config)
```

`save_model.py` · L566–L570 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    sparse_storage_ok = (
        cfg.compression.quant_type == "nvfp4"
        and (cfg.compression.prunen, cfg.compression.prunem) == (4, 8)
        and dense_scale_groupsize(4, 8, cfg.compression.groupsize) == 32
    )
```

`save_model.py` · L577–L585 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    sparse_storage = sparse_storage_ok if args.sparse_storage is None else args.sparse_storage

    model_name = cfg.model.name
    checkpoint_dir = cfg.training.checkpoint_dir

    if args.run_id is not None:
        run_id = args.run_id
    else:
        run_id = find_latest_run(checkpoint_dir)
```

`save_model.py` · L100–L113 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def find_latest_run(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None
    candidates = []
    for name in os.listdir(checkpoint_dir):
        run_path = os.path.join(checkpoint_dir, name)
        prog_path = os.path.join(run_path, "progress.json")
        if os.path.isdir(run_path) and os.path.exists(prog_path):
            mtime = os.path.getmtime(prog_path)
            candidates.append((mtime, name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]
```

`save_model.py` · L595 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    out_dir = args.out_dir or os.path.join(run_dir, "assembled")
```

`save_model.py` · L235–L241 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
                if k.endswith(".weight_packed"):
                    base = k[: -len(".weight_packed")]
                    if f"{base}.weight_global_scale" in tensor_names:
                        compression_formats.add("nvfp4-pack-quantized")
                    else:
                        compression_formats.add("pack-quantized")
                    compressed_weight_keys.add(base + ".weight")
```

`save_model.py` · L288–L293 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    NEST = "model.language_model.layers."
    FLAT = "model.layers."
    base_nested = any(k.startswith(NEST) for k in base_entries)
    quant_flat = any(k.startswith(FLAT) for k in quantized_entries)
    if not (base_nested and quant_flat):
        return quantized_entries, compressed_weight_keys, set()
```

`save_model.py` · L644–L659 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    quantized_entries, compressed_weight_keys, superseded_fused = align_expert_namespace(
        base_entries, quantized_entries, compressed_weight_keys
    )

    filtered_base_entries = {
        k: v for k, v in base_entries.items()
        if k not in compressed_weight_keys and k not in superseded_fused
    }
    merged = {**filtered_base_entries, **quantized_entries}
    all_entries = list(merged.values())

    for e in all_entries:
        if e["layer_idx"] is None:
            e["shard_idx"] = 0
        else:
            e["shard_idx"] = e["layer_idx"] + 1
```

**Computation.** The launcher passes the config again without a run ID. Assembly reloads the YAML and chooses the greatest pair of progress-file modification time and run name, without checking the model name or layer completeness at selection. It assumes this is the intended run. For the flat Qwen namespace, identify replaced dense keys by stripping `.weight_packed` and appending `.weight`. Overlay the run on unreplaced base tensors. Non-layer tensors go to shard zero and layer $\ell$ to shard $\ell+1$ using zero-based layer indices. Sparse storage defaults on for this recipe.

**Comparison** · *Release choice.* The assembled directory and selection rule belong to the exporter. Concurrent runs or changed configuration overrides can cause a different run or metadata to be assembled.

### 39. Write the activation and weight scale contract

**Main body.** §3.4, after Eq. (5) and in the grouped execution paragraph, specifies 32 logical weights per scale and runtime activation scaling. The main body does not set a serialized input multiplier or specify the model configuration fields.

**Release code**

`save_model.py` · L708–L721 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        nvfp4_modules = set()
        for key in quantized_entries:
            if key.endswith(".weight_global_scale"):
                nvfp4_modules.add(key[: -len(".weight_global_scale")])
        print(f"  Injecting input_global_scale=1.0 for {len(nvfp4_modules)} NVFP4 Linears (fake_quantize_activations=True)")
        for module in nvfp4_modules:
            scale_key = f"{module}.input_global_scale"
            ref_key = f"{module}.weight_global_scale"
            ref_entry = quantized_entries[ref_key]
            shard_idx = ref_entry["layer_idx"] + 1 if ref_entry["layer_idx"] is not None else 0
            shard_name = make_shard_name(shard_idx)
            t = torch.tensor(1.0, dtype=torch.float32)
            shard_tensors[shard_idx][scale_key] = t
            weight_map[scale_key] = shard_name
```

`save_model.py` · L770–L772 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        groupsize = dense_scale_groupsize(
            cfg.compression.prunen, cfg.compression.prunem, cfg.compression.groupsize
        )
```

`save_model.py` · L354–L361 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    ignore = [
        "lm_head",
        "re:.*embed_tokens.*",
        "re:.*self_attn.*",
        "re:.*input_layernorm.*",
        "re:.*post_attention_layernorm.*",
        r"re:.*\.norm$",
    ]
```

`save_model.py` · L382–L385 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    is_moe = merged.get("num_experts", 0) > 0 or merged.get("n_routed_experts", 0) > 0
    if is_moe:
        ignore.append(r"re:.*mlp\.gate$")
        ignore.append(r"re:.*block_sparse_moe\.gate$")
```

`save_model.py` · L466–L504 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if fake_quantize_activations:
            input_activations = {
                "num_bits": 4,
                "type": "float",
                "strategy": "tensor_group",
                "group_size": groupsize,
                "symmetric": True,
                "dynamic": "local",
                "observer": "static_minmax",
                "observer_kwargs": {},
                "scale_dtype": "torch.float8_e4m3fn",
                "zp_dtype": "torch.float8_e4m3fn",
            }
        quantization_config = {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "input_activations": input_activations,
                    "output_activations": None,
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "strategy": "tensor_group",
                        "group_size": groupsize,
                        "symmetric": True,
                        "type": "float",
                        "dynamic": False,
                        "observer": "memoryless_minmax",
                        "observer_kwargs": {},
                        "scale_dtype": "torch.float8_e4m3fn",
                    },
                }
            },
            "format": "nvfp4-pack-quantized",
            "ignore": quant_ignore,
            "quantization_status": "compressed",
        }
        if paired48_sparse_storage:
            quantization_config[paired48_sparse.CONFIG_KEY] = paired48_sparse.make_marker()
```

`src/compression/paired48_sparse.py` · L38–L42 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
CONFIG_KEY = "paired48_sparse"
LAYOUT = "pair-bitmask"
VERSION = 1
PACKED_SUFFIX = "weight_sparse_packed"
MASK_SUFFIX = "weight_sparse_mask"
```

`src/compression/paired48_sparse.py` · L170–L171 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
def make_marker() -> dict[str, Any]:
    return {"layout": LAYOUT, "version": VERSION}
```

**Computation.** For every projection with `weight_global_scale`, insert an FP32 scalar `input_global_scale` of one in the same shard. Declare signed symmetric group-scaled 4-bit float weights with static block scales, dynamic-local 4-bit input activations, no output activation scheme and a logical group size of 32 for both operands. Skip the fixed Qwen modules in the ignore list. The `paired48_sparse` marker identifies layout `pair-bitmask`, version 1.

**Comparison** · *Partial match.* The group spans agree. The saved input multiplier is constant, while refinement used $2688/\max(\|x\|_\infty,10^{-8})$ for each activation tensor. FP8 rounding between multiplication and division makes cancellation inexact.

### 40. Pack two FP4 values per byte and two kept bytes per group

**Main body.** §3.2, paired supports, and §3.4, packing after Eq. (5), require E2M1 values and sparse metadata. The main body does not prescribe the disk nibble order or tell which zero pairs to mark.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L1059 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+_E2M1_MAGS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L1070–L1074 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    mags = torch.tensor(_E2M1_MAGS, device=vals.device)
+    code = (vals.abs().unsqueeze(-1) == mags).to(torch.uint8).argmax(-1)
+    nib = ((vals < 0).to(torch.uint8) * 8) | code  # [..., K] in 0..15
+    low, high = nib[..., 0::2], nib[..., 1::2]
+    return (low | (high << 4)).to(torch.uint8)
```

`src/compression/paired48_sparse.py` · L66–L91 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    assert w_packed.dtype == torch.uint8, w_packed.dtype
    *lead, kb = w_packed.shape
    _check_k(kb)
    b = w_packed.reshape(*lead, kb // 4, 4).unbind(-1)
    k = [bi != 0 for bi in b]
    nnz = sum(ki.to(torch.uint8) for ki in k)
    if bool((nnz > 2).any()):
        bad = int((nnz > 2).sum())
        raise ValueError(
            f"{bad} chunk(s) have more than 2 nonzero bytes out of 4: the weight "
            "is not paired-4:8 sparse"
        )
    # Top up chunks with <2 nonzero bytes using their lowest-index zero bytes.
    need = 2 - nnz
    seen = torch.zeros_like(nnz)
    for i in range(4):
        free = ~k[i]
        seen += free
        k[i] = k[i] | (free & (seen <= need))

    v0 = torch.where(k[0], b[0], torch.where(k[1], b[1], b[2]))
    v1 = torch.where(k[3], b[3], torch.where(k[2], b[2], b[1]))
    values = torch.stack((v0, v1), dim=-1).reshape(*lead, kb // 2)
    nib = sum(ki.to(torch.uint8) << i for i, ki in enumerate(k))
    mask = nib[..., 0::2] | (nib[..., 1::2] << 4)
    return values, mask.contiguous()
```

**Computation.** The first excerpt is the patch’s **test encoder** for already projected values. It documents the byte convention used by the sparse packer. Magnitude occupies the low three bits of a nibble, sign occupies bit 3 and the even column is in the lower nibble. The active exporter starts with the external codec’s packed bytes. For each four-byte group, mark bytes unequal to zero, reject more than two, then fill any missing marks with the lowest-index unmarked bytes. Write the selected bytes in increasing column order. Bit $i$ of the four-bit metadata identifies pair $i$. Combine two successive groups with the earlier group in the low nibble.

**Comparison** · *Match on representation.* Two bytes per group hold four values. A selected pair that encodes to byte zero can be replaced by a different zero pair in the metadata. Numerical reconstruction can preserve every byte even when the stored support differs from the optimizer’s argmax.

### 41. Verify and write the portable payload

**Main body.** §3.4, packing after Eq. (5), and Algorithm 1, line 21, identify the returned representation. The main body does not specify an exporter round trip or shard index.

**Release code**

`save_model.py` · L30 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
EXPERT_WEIGHT_PACKED_RE = re.compile(r"\.experts\.\d+\.[A-Za-z0-9_]+\.weight_packed$")
```

`save_model.py` · L85–L97 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    for key, t in tensors.items():
        if not EXPERT_WEIGHT_PACKED_RE.search(key):
            out[key] = t
            continue
        values, mask = paired48_sparse.compress_pair_bitmask(t)
        rebuilt, _ = paired48_sparse.decompress_pair_bitmask(values, mask, strict=True)
        if not torch.equal(rebuilt, t):
            raise RuntimeError(f"paired48 sparse round trip mismatch on {key}")
        base = key[: -len("weight_packed")]
        out[base + paired48_sparse.PACKED_SUFFIX] = values
        out[base + paired48_sparse.MASK_SUFFIX] = mask
        n_converted += 1
    return out, n_converted
```

`src/compression/paired48_sparse.py` · L97–L110 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    *lead, mb = mask.shape
    nib = torch.stack((mask & 0xF, mask >> 4), dim=-1).reshape(*lead, mb * 2)
    k = [((nib >> i) & 1).bool() for i in range(4)]
    pv = values.reshape(*lead, mb * 2, 2)
    v0, v1 = pv[..., 0], pv[..., 1]
    planes = (
        torch.where(k[0], v0, 0),
        torch.where(k[1], torch.where(k[0], v1, v0), 0),
        torch.where(k[2], torch.where(k[0] | k[1], v1, v0), 0),
        torch.where(k[3], v1, 0),
    )
    torch.stack(planes, dim=-1, out=out.view(*lead, mb * 2, 4))
    popcount = sum(ki.to(torch.uint8) for ki in k)
    return int((popcount != 2).sum())
```

`save_model.py` · L731–L743 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
        if sparse_storage:
            dense = shard_tensors[shard_idx]
            sparse, n = to_paired48_sparse_storage(dense)
            for key in dense.keys() - sparse.keys():
                del weight_map[key]
                total_size -= dense[key].numel() * dense[key].element_size()
            for key in sparse.keys() - dense.keys():
                weight_map[key] = shard_name
                total_size += sparse[key].numel() * sparse[key].element_size()
            shard_tensors[shard_idx] = sparse
            n_sparse += n
        print(f"  {shard_name}: {len(shard_tensors[shard_idx])} tensors")
        save_file(shard_tensors[shard_idx], shard_path)
```

`save_model.py` · L751–L757 · `584d78c3d24905c24a2574c29317c985328c9fef`

```python
    index = {
        "metadata": {"total_size": int(total_size)},
        "weight_map": weight_map,
    }
    index_path = os.path.join(out_dir, "model.safetensors.index.json")
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
```

**Computation.** Decode low and high mask nibbles, place the two retained bytes in increasing marked positions and fill all others with zero. The exporter requires the rebuilt byte tensor to equal the dense packed input exactly. Replace only matching expert projection keys, retain block and global scales, update the weight map and write the shards and index. Per 32 logical weights the arrays use eight value bytes, two mask bytes and one scale byte, before global scalars and file overhead. For example, a four-byte group $[0,0,x,0]$ with $x\ne0$ becomes values $[0,x]$ with nibble $0101_2$.

**Comparison** · *Release choice.* The check certifies the sparse transformation of a given packed tensor. It does not compare the external codec’s bytes to an independently quantized latent matrix.

## Serving setup and weight conversion

### 42. Select the patched serving backend

**Main body.** §3.4, grouped sparse GEMM execution on pp. 5–6, requires a grouped low-precision sparse path. The main body leaves the serving integration and exact native implementation to additional material.

**Release code**

`integrations/vllm/install.sh` · L27–L33 · `584d78c3d24905c24a2574c29317c985328c9fef`

```bash
KERNEL_DIR="$REPO_ROOT/third_party/grouped-sparse-GEMM"
# The kernel release the vLLM patch is pinned to (the submodule commit).
KERNEL_TAG=v0.14.0
KERNEL_COMMIT=39c1c826647c81a597dada79c0c337e3b985cdd3
PATCH="$HERE/moe-sq-v0.30.0.patch"
VLLM_TAG=v0.30.0
VLLM_COMMIT=ced6857afa0ea7b2e3f0846a62e1394e90f15607
```

`integrations/vllm/install.sh` · L54–L57 · `584d78c3d24905c24a2574c29317c985328c9fef`

```bash
[ -f "$KERNEL_DIR/setup.py" ] || die "kernel sources missing at $KERNEL_DIR"
[ "$(git -C "$KERNEL_DIR" rev-parse HEAD)" = "$KERNEL_COMMIT" ] \
    || die "$KERNEL_DIR is not at grouped-sparse-GEMM $KERNEL_TAG ($KERNEL_COMMIT);" \
        "run: git submodule update --init third_party/grouped-sparse-GEMM"
```

`integrations/vllm/install.sh` · L76–L83 · `584d78c3d24905c24a2574c29317c985328c9fef`

```bash
[ "$(git -C "$VLLM_DIR" rev-parse HEAD)" = "$VLLM_COMMIT" ] \
    || die "$VLLM_DIR is not at $VLLM_TAG ($VLLM_COMMIT)"
if git -C "$VLLM_DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "patch already applied"
else
    git -C "$VLLM_DIR" apply "$PATCH"
    echo "patch applied"
fi
```

`integrations/vllm/README.md` · L39 · `584d78c3d24905c24a2574c29317c985328c9fef`

```bash
vllm serve ISTA-DASLab/Qwen3-30B-A3B-P48NVFP4-MoESQ
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2910–L2925 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if moe_config.in_dtype != torch.bfloat16:
+            raise ValueError(
+                "moe_backend='paired48_nvfp4' requires bf16 activations (the "
+                f"sparse kernel is bf16-only); model dtype is "
+                f"{moe_config.in_dtype}"
+            )
+        # EPLB rebalancing shuffles the original weight params at runtime, but
+        # the sparse-compressed buffers (w_comp/meta/sf) derived at load would
+        # NOT be rearranged with them — fail at init, not with silent garbage.
+        if moe_config.moe_parallel_config.enable_eplb:
+            raise NotImplementedError(
+                "moe_backend='paired48_nvfp4' does not support EPLB: the "
+                "load-time sparse-compressed weights are not rearranged when "
+                "EPLB moves experts. Disable --enable-eplb."
+            )
+        self.num_experts = moe_config.num_local_experts
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2004–L2007 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+PAIRED_NVFP4_KERNELS_TAG = "v0.12.0"
+PAIRED_NVFP4_KERNELS_MIN_VERSION = "0.12.0"
+# Arches with a paired-4:8 sparse NVFP4 kernel (PAIRED_NVFP4_ARCHS 100a / 120a).
+PAIRED_NVFP4_SUPPORTED_ARCHS = (100, 120)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3002–L3005 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        p = current_platform
+        return p.is_cuda() and any(
+            p.is_device_capability_family(sm) for sm in ops.PAIRED_NVFP4_SUPPORTED_ARCHS
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3020 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        return (weight_key, activation_key) == (kNvfp4Static, kNvfp4Dynamic)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4415–L4420 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
         self.nvfp4_backend, self.experts_cls = select_nvfp4_moe_backend(
             config=self.moe,
             weight_key=kNvfp4Static,
             activation_key=None if use_a16 else kNvfp4Dynamic,
+            group_size=group_size,
         )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3507–L3515 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if group_size == 32:
+        activation_format = _paired48_activation_format(activation_format)
+        return _return_or_raise(
+            NvFp4MoeBackend.PAIRED48_NVFP4,
+            config,
+            weight_key,
+            activation_key,
+            activation_format,
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4426–L4437 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if group_size == 32 and self.nvfp4_backend != NvFp4MoeBackend.PAIRED48_NVFP4:
+            raise ValueError(
+                "compressed-tensors NVFP4 with group_size=32 is only "
+                "supported by the paired-4:8 sparse MoE backend; set "
+                "kernel_config moe_backend='paired48_nvfp4' (selected "
+                f"backend: {self.nvfp4_backend.value})."
+            )
+        if self.nvfp4_backend == NvFp4MoeBackend.PAIRED48_NVFP4 and group_size != 32:
+            raise ValueError(
+                "moe_backend='paired48_nvfp4' requires a group_size=32 NVFP4 "
+                f"checkpoint (sparse SFVecSize=32); got group_size={group_size}."
+            )
```

**Computation.** The Qwen launch in the integration README uses patched vLLM. The installer checks vLLM v0.30.0 and the v0.14.0 native submodule commit. The patch itself still names v0.12.0 in its package constants. The device check requires CUDA in the supported SM100 or SM120 families. Engine initialization requires BF16 activation dtype and rejects expert load balancing because moving an expert would leave its packed buffers in the old position. For W4A4 the selector receives static NVFP4 weights and dynamic NVFP4 activations. Group size 32 selects the paired sparse backend under automatic selection. An incompatible explicit backend is rejected. Dense disk packing with zeros would still require this backend for group size 32.

**Comparison** · *Match at the interface, source gap below it.* The local repository records `third_party/grouped-sparse-GEMM` at `39c1c826647c81a597dada79c0c337e3b985cdd3`. Its directory is empty. The separate vLLM base tree was not available here. All serving excerpts below are lines of the patch itself.

### 43. Rebuild the layer’s dense packed tensors at load

**Main body.** §3.4, grouped execution, requires packed weights for the sparse multiply. The main body does not define conversions between the checkpoint and the accelerator layout.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L4463–L4470 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if self.sparse_storage:
+            weight_specs = [
+                (paired48_sparse.PACKED_SUFFIX, 4),
+                (paired48_sparse.MASK_SUFFIX, 16),
+            ]
+        else:
+            weight_specs = [("weight_packed", 2)]
+        for suffix, k_div in weight_specs:
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4554–L4555 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if self.sparse_storage:
+            self._rebuild_dense_from_sparse(layer)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4530–L4548 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        for prefix in ("w13", "w2"):
+            packed_name = f"{prefix}_{paired48_sparse.PACKED_SUFFIX}"
+            mask_name = f"{prefix}_{paired48_sparse.MASK_SUFFIX}"
+            dense, n_invalid = paired48_sparse.decompress_pair_bitmask(
+                getattr(layer, packed_name).data,
+                getattr(layer, mask_name).data,
+                strict=False,
+            )
+            if n_invalid:
+                logger.warning_once(
+                    "paired48 sparse storage: invalid chunk masks decoded "
+                    "leniently (expected only with --load-format dummy)."
+                )
+            delattr(layer, packed_name)
+            delattr(layer, mask_name)
+            layer.register_parameter(
+                f"{prefix}_weight_packed",
+                torch.nn.Parameter(dense, requires_grad=False),
+            )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4726–L4739 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    *lead, mb = mask.shape
+    nib = torch.stack((mask & 0xF, mask >> 4), dim=-1).reshape(*lead, mb * 2)
+    k = [((nib >> i) & 1).bool() for i in range(4)]
+    pv = values.reshape(*lead, mb * 2, 2)
+    v0, v1 = pv[..., 0], pv[..., 1]
+    planes = (
+        torch.where(k[0], v0, 0),
+        torch.where(k[1], torch.where(k[0], v1, v0), 0),
+        torch.where(k[2], torch.where(k[0] | k[1], v1, v0), 0),
+        torch.where(k[3], v1, 0),
+    )
+    torch.stack(planes, dim=-1, out=out.view(*lead, mb * 2, 4))
+    popcount = sum(ki.to(torch.uint8) for ki in k)
+    return int((popcount != 2).sum())
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4756–L4775 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    *lead, mb = mask.shape
+    if list(values.shape) != [*lead, mb * 4]:
+        raise ValueError(
+            f"sparse values shape {tuple(values.shape)} does not match mask shape "
+            f"{tuple(mask.shape)} (expected last dim {mb * 4})"
+        )
+    out = torch.empty(*lead, mb * 8, dtype=torch.uint8, device=mask.device)
+    n_invalid = 0
+    if len(lead) < 2:  # a single [rows, K] weight: no expert dim to slice
+        n_invalid = _decompress_into(out, values, mask)
+    else:
+        for s in range(0, lead[0], experts_per_slice):
+            e = min(s + experts_per_slice, lead[0])
+            n_invalid += _decompress_into(out[s:e], values[s:e], mask[s:e])
+    if strict and n_invalid:
+        raise ValueError(
+            f"{n_invalid} invalid mask nibble(s) (not exactly 2 bits set): "
+            "corrupt paired48 sparse weight"
+        )
+    return out, n_invalid
```

**Computation.** The loader groups gate and up as `w13` and down as `w2`. Along a logical width $K$, allocate $K/4$ value bytes and $K/16$ mask bytes per row. For each, expand the portable mask and pair bytes into a temporary dense packed tensor. A last dimension of $m$ mask bytes corresponds to $4m$ value bytes and $8m$ output bytes. Delete the sparse parameters and register the reconstructed bytes. The patch implements the same nibble decoder as the exporter, slicing the leading expert dimension when present.

**Comparison** · *Release choice.* Shapes are checked. The runtime uses `strict=False` and warns on invalid mask populations. The offline writer used strict checking. The disk masks are temporary inputs to repacking.

### 44. Reconcile the gate and up global scales

**Main body.** §3.2, Eq. (3), §3.4, Eq. (5), and Algorithm 1, lines 8–13 and 17, compute scales per projection. The main body does not give a rule for sharing a global factor between two projections at load.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L4569–L4571 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
         if self.moe.is_act_and_mul and not torch.allclose(
             layer.w13_weight_global_scale[:, 0], layer.w13_weight_global_scale[:, 1]
         ):
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4580–L4591 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+            gs = layer.w13_weight_global_scale.data
+            shared = gs.min(dim=1).values
+            ratio = shared[:, None] / gs
+            scale = layer.w13_weight_scale.data
+            num_experts, two_n = scale.shape[:2]
+            folded = scale.view(num_experts, 2, two_n // 2, -1).float()
+            folded.mul_(ratio[:, :, None, None])
+            scale.copy_(folded.view_as(scale).to(scale.dtype))
+            del folded
+            w13_weight_global_scale = shared.contiguous()
+        else:
+            w13_weight_global_scale = layer.w13_weight_global_scale[:, 0].contiguous()
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3544–L3549 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+            backend=(
+                NvFp4MoeBackend.VLLM_CUTLASS
+                if nvfp4_backend == NvFp4MoeBackend.PAIRED48_NVFP4
+                else nvfp4_backend
+            ),
+            skip_swizzle=(nvfp4_backend == NvFp4MoeBackend.PAIRED48_NVFP4),
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3080–L3084 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
+        # Fuse input scale into scale_2 in place; g1/g2_alphas alias these
+        # tensors.
+        layer.w13_weight_scale_2.data.mul_(layer.w13_input_scale)
+        layer.w2_weight_scale_2.data.mul_(layer.w2_input_scale)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L1183–L1193 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        a1_gs = torch.ones((e,), device="cuda", dtype=torch.float32)
+        a2_gs = torch.ones((e,), device="cuda", dtype=torch.float32)
+
+        quant_config = nvfp4_moe_quant_config(
+            g1_alphas=(1 / w1_gs),
+            g2_alphas=(1 / w2_gs),
+            a1_gscale=a1_gs,
+            a2_gscale=a2_gs,
+            w1_scale=w1_blockscale,
+            w2_scale=w2_blockscale,
+        )
```

**Computation.** For a gated layer compare both vectors of global factors using one `torch.allclose`. If the test fails, for each expert choose $g=\min(g_1,g_3)$ and set $S'_j=\operatorname{E4M3}(S_j\,g/g_j)$ for each half $j\in\{1,3\}$. Multiply in FP32, then copy back in the scale dtype. If the vectors are close, retain the first global factor with unchanged blocks. The preparation path skips the dense scale permutation. It multiplies second-level weight factors by their input factors in place. The final excerpt is the **numerics test** with unit input globals, illustrating reciprocal weight multipliers.

**Comparison** · *Difference from independent decoding.* Before the FP8 recast, $qS'_j/g=qS_j/g_j$ in real arithmetic. The recast can round or underflow. The all-close branch can also reuse a slightly different factor. The unchanged upstream vLLM code that constructs all runtime scale aliases is outside the patch.

### 45. Reorder gate and up rows and repack both sparse operands

**Main body.** §3.4, grouped sparse GEMM, puts the weights on sparse operand A with metadata and per-32 scales. The main body does not prescribe a row interleave, scale swizzle or packing kernel.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L3090–L3095 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        k = layer.w13_weight.shape[2] * 2
+        n = layer.w2_weight.shape[2] * 2
+        # Stash the LOGICAL dims for the autotuner: the compressed buffers below
+        # carry alignment-padded physical dims, so k/n are unrecoverable later.
+        self.hidden_dim = k
+        self.intermediate_dim = n
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3102–L3122 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        assert layer.w13_weight_scale.shape[-1] == k // 32, (
+            f"paired48_nvfp4 needs per-32 linear w13 scales "
+            f"[E, 2N, K/32 == {k // 32}], got trailing dim "
+            f"{layer.w13_weight_scale.shape[-1]} — pack weights with group_size=32 "
+            f"(and ensure the scale is not swizzled)."
+        )
+        assert layer.w2_weight_scale.shape[-1] == n // 32, (
+            f"paired48_nvfp4 needs per-32 linear w2 scales "
+            f"[E, K, N/32 == {n // 32}], got trailing dim "
+            f"{layer.w2_weight_scale.shape[-1]} — pack weights with group_size=32."
+        )
+        (
+            self.w13_weight_comp,
+            self.w13_weight_meta,
+            self.w13_weight_sf,
+        ) = ops.paired_nvfp4_compress(*self._w13_for_compress(layer), k)
+        (
+            self.w2_weight_comp,
+            self.w2_weight_meta,
+            self.w2_weight_sf,
+        ) = ops.paired_nvfp4_compress(layer.w2_weight, layer.w2_weight_scale, n)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3154–L3166 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        n = layer.w2_weight.shape[2] * 2
+        self.w13_interleaved = (
+            ops.paired_nvfp4_supports_fused_swiglu()
+            and self._supports_activation(self.moe_config.activation)
+            and n % 64 == 0
+        )
+        if not self.w13_interleaved:
+            return layer.w13_weight, layer.w13_weight_scale
+        perm = ops.paired_nvfp4_interleave_w13(n, layer.w13_weight.device)
+        return (
+            layer.w13_weight[:, perm].contiguous(),
+            layer.w13_weight_scale[:, perm].contiguous(),
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2332–L2334 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    assert n % 64 == 0, f"intermediate size must be a multiple of 64, got {n}"
+    gate = torch.arange(n, device=device).view(-1, 32)
+    return torch.stack([gate, gate + n], dim=1).reshape(-1)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2517–L2520 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    _ensure_paired_nvfp4_kernels()
+    # The kernel binding consumes block scales as raw bytes (ue4m3); vLLM carries
+    # them as the bit-identical torch.float8_e4m3fn. Reinterpret at the boundary.
+    return torch.ops.paired_nvfp4.compress(w_packed, _as_sf_bytes(w_blockscale), k)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3134–L3137 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        for name in ("w13_weight", "w2_weight"):
+            dense = getattr(layer, name)
+            stub = dense.data.new_zeros(1).as_strided(dense.shape, (0,) * dense.dim())
+            replace_parameter(layer, name, stub)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3143–L3149 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        for name in ("w13_weight_scale", "w2_weight_scale"):
+            sc = getattr(layer, name)
+            stub = sc.data.new_zeros(1).as_strided(sc.shape, (0,) * sc.dim())
+            replace_parameter(layer, name, stub)
+        if self.quant_config is not None:
+            self.quant_config._w1.scale = layer.w13_weight_scale
+            self.quant_config._w2.scale = layer.w2_weight_scale
```

**Computation.** Recover logical input widths from the packed last axes and require one linear block scale per 32 inputs. If the kernel has fused SwiGLU support, the activation is supported and $h$ is divisible by 64, interleave 32 gate rows with the matching 32 up rows, applying the identical permutation to scales. Otherwise retain the two contiguous halves. Pass raw scale bytes to the native compressor. It returns sparse values, hardware metadata and A-operand scales separately for `w13` and `w2`. The dense tensors and linear scales become shape-only views after repacking.

**Comparison** · *Match at the call boundary.* Disk metadata is decoded before the hardware metadata is generated. The layout of native values, metadata, padding and scale tiles cannot be recovered from the absent extension.

### 46. Choose the serving dispatch format

**Main body.** §3.4 defines one problem per routed expert with variable $N_e$. The main body does not select token-order or prebatched execution.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L3462–L3467 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if (
+        activation_format == mk.FusedMoEActivationFormat.Standard
+        and Paired48Nvfp4ExpertsStandard._supports_current_device()
+    ):
+        return activation_format
+    return mk.FusedMoEActivationFormat.BatchedExperts
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3263–L3267 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        return (
+            Paired48Nvfp4ExpertsModular._supports_current_device()
+            and ops.paired_nvfp4_supports_fused_dispatch()
+            and ops.paired_nvfp4_supports_fused_silu_quant()
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3241–L3245 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        pcfg = moe_config.moe_parallel_config
+        self.first_expert = pcfg.ep_rank * moe_config.num_local_experts
+        # A rank receives at most every DP rank's scheduled tokens.
+        self._tuning_capacity = moe_config.max_num_tokens * max(1, pcfg.dp_size)
+        self.prezero_row0 = False  # moe_finalize never reads padded rows
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3429–L3447 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if not (
+        isinstance(experts, Paired48Nvfp4ExpertsStandard)
+        and isinstance(prepare_finalize, FlashInferNVLinkTwoSidedPrepareAndFinalize)
+        and os.environ.get("VLLM_PAIRED48_PREQUANT_DISPATCH", "1") != "0"
+        and ops.paired_nvfp4_supports_prequant_dispatch()
+    ):
+        return
+    qc = experts.quant_config
+    gs = qc.a1_gscale
+    if gs is None or not bool((gs == gs.reshape(-1)[0]).all()):
+        logger.info_once(
+            "paired48_nvfp4: per-expert activation scales differ; keeping bf16 "
+            "all2all dispatch."
+        )
+        return
+    experts.quant_config = dataclasses.replace(
+        qc, _a1=dataclasses.replace(qc._a1, dtype="nvfp4_p48")
+    )
+    experts.prequantized_input = True
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3580–L3587 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if (
+        experts_cls.activation_format() == mk.FusedMoEActivationFormat.BatchedExperts
+        and prepare_finalize.activation_format
+        != mk.FusedMoEActivationFormat.BatchedExperts
+    ):
+        from vllm.model_executor.layers.fused_moe.prepare_finalize.batched_capture_safe import (  # noqa: E501
+            CaptureSafeBatchedPrepareAndFinalize,
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3597–L3605 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if moe_config.moe_parallel_config.dp_size > 1:
+            raise ValueError(
+                f"moe_backend={moe_config.moe_backend!r} (batched-only experts) "
+                "with DP (dp_size>1) requires a batched all2all backend so "
+                "tokens are dispatched across ranks; the selected dispatch "
+                "is non-batched. Set --enable-expert-parallel and "
+                "--all2all-backend=deepep_low_latency (nixl_ep is not "
+                "supported yet: it rejects deferred input quantization)."
+            )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3618–L3624 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        is_paired48 = issubclass(experts_cls, Paired48Nvfp4ExpertsModular)
+
+        fuse_scatter_quant = is_paired48 and ops.paired_nvfp4_supports_scatter_quant()
+        # Kernel dispatch plan + combine; older wheels keep the torch ones.
+        fused_dispatch = (
+            fuse_scatter_quant and ops.paired_nvfp4_supports_fused_dispatch()
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3633 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        cap_multiple = 1 if is_paired48 else 128
```

**Computation.** A Standard input format stays token-ordered when the paired backend, fused dispatch and fused SiLU quantization are supported. Otherwise the patch uses batched experts. The Standard path assumes contiguous expert ownership starting at rank times local expert count, unlike the RNG-based training placement. A distinct optional FlashInfer two-sided path quantizes before communication only when the feature is enabled, the wheel supports it and all first-input globals are exactly equal. On the single-device path there is no such all-to-all. The bridge for replicated inputs rejects a nonbatched communication backend with sharded data-parallel tokens. A batched bridge can independently fuse scatter and quantization, then dispatch and combination.

**Comparison** · *Release choice and runtime gap.* The concrete branch depends on the installed extension and the upstream prepare/finalize object. The release launch alone does not identify a live branch.

### 47. Choose grouped GEMM implementations at warmup

**Main body.** §3.4 describes a grouped sparse MMA main loop and persistent scheduler. The main body does not specify the patch’s runtime choice of tile, cluster dimensions or fusion.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L2550 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    enable_paired_nvfp4_autotune: bool = True
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4839–L4844 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if paired48_experts(worker.get_model()):
+            # Decode-bucket capacity: the largest CUDA-graph capture size.
+            compilation_config = worker.vllm_config.compilation_config
+            capture_max = compilation_config.max_cudagraph_capture_size or 0
+            with torch.inference_mode():
+                paired_nvfp4_autotune(worker.get_model(), small_max_n=capture_max)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5270–L5277 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+def _capacity_buckets(small_max_n: int, max_n: int) -> list[int]:
+    """Capacities to tune: small_max_n, then powers of two up to max_n."""
+    if not 0 < small_max_n < max_n:
+        return [max_n]
+    caps = [small_max_n]
+    while caps[-1] * 2 < max_n:
+        caps.append(caps[-1] * 2)
+    return caps + [max_n]
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5311–L5321 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        max_n = ex.tuning_capacity()
+        caps = _capacity_buckets(small_max_n, max_n)
+        key = (ex.num_experts, ex.intermediate_dim, ex.hidden_dim, tuple(caps))
+        key = key + (ex.w13_interleaved, ex.gated_act)
+        if key not in cache:
+            buckets = [(cap, _tune_capacity(ex, cap, tactics)) for cap in caps]
+            fused = [(cap, _tune_fused_gemm1(ex, cap, t[0])) for cap, t in buckets]
+            cache[key] = (buckets, fused)
+        buckets, fused = cache[key]
+        ex.set_tactic_buckets(buckets)
+        ex.fused_tactic_buckets = fused
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5131–L5134 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    cnt = min(max_n, max(1, math.ceil(max_n * moe.experts_per_token / moe.num_experts)))
+    counts = torch.full(
+        (e_local,), cnt, dtype=torch.int32, device=ex.w13_weight_comp.device
+    )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4919–L4941 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    try:
+        import paired_nvfp4_kernels
+
+        return list(paired_nvfp4_kernels.valid_clusters(config_name))
+    except (ImportError, AttributeError):
+        pass
+    two_sm = config_name.split("_")[1] == "2sm"
+    out = []
+    for cm in (1, 2, 4):
+        if two_sm and cm % 2 != 0:
+            continue
+        for cn in (1, 2, 4):
+            if cm * cn <= 16:
+                out.append((cm, cn))
+    return out
+
+
+def _all_tactics() -> list[tuple[int, int, int]]:
+    tactics = []
+    for config_id, name in enumerate(ops.paired_nvfp4_group_mm_configs()):
+        for cm, cn in _valid_clusters(name):
+            tactics.append((config_id, cm, cn))
+    return tactics
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4969–L4975 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    default_tactic = ops.paired_nvfp4_default_tactic()
+    e = w_comp.shape[0]
+    device = w_comp.device
+    x = torch.randn(e, max_n, contraction, dtype=torch.bfloat16, device=device)
+    a_fp4, a_sf = ops.paired_nvfp4_quant_act(x, gscale, counts, features)
+    del x
+    out = torch.empty(e, max_n, features, dtype=torch.bfloat16, device=device)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4900–L4902 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+_SCREEN_MS = 10
+_FINAL_MS = 100
+_TOPK_FINALISTS = 3
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4907–L4908 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+_GATE_RTOL = 2**-7
+_GATE_ATOL = 1e-2
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4995–L4999 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    cnt = int(counts[0].item())
+    out.fill_(float("nan"))
+    run(default_tactic)
+    torch.cuda.synchronize()
+    ref = out[:, :cnt, :].clone()
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5013–L5028 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        out.fill_(float("nan"))
+        try:
+            run(tactic)  # eager probe: skip launch-failing combos cleanly
+            torch.cuda.synchronize()
+        except Exception as exc:  # can_implement reject / launch failure
+            logger.debug("paired_nvfp4 %s: skip tactic %s (%s)", label, tactic, exc)
+            continue
+        if not torch.allclose(out[:, :cnt, :], ref, rtol=_GATE_RTOL, atol=_GATE_ATOL):
+            logger.warning(
+                "paired_nvfp4 %s: tactic %s FAILED the correctness gate vs the "
+                "default tactic — rejected.",
+                label,
+                tactic,
+            )
+            continue
+        screened.append((_bench(lambda t=tactic: run(t), _SCREEN_MS), tactic))
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5037 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    finalists = sorted(screened)[:_TOPK_FINALISTS]
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5044–L5047 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    x_s = torch.randn(e, 8, contraction, dtype=torch.bfloat16, device=device)
+    cnt_s = torch.ones(e, dtype=torch.int32, device=device)
+    aq_s, sf_s = ops.paired_nvfp4_quant_act(x_s, gscale, cnt_s, features)
+    out_s = torch.empty(e, 8, features, dtype=torch.bfloat16, device=device)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5075–L5087 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    finalists = [(ms, t) for ms, t in finalists if small_ok(t)]
+    if not finalists:
+        logger.warning(
+            "paired_nvfp4 %s: no finalist valid at small capacity; keeping "
+            "the default.",
+            label,
+        )
+        return default_tactic
+
+    timed = [
+        (_bench(lambda t=tactic: run(t), _FINAL_MS), tactic) for _, tactic in finalists
+    ]
+    best_ms, best = min(timed)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5186–L5187 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if not (ex.w13_interleaved and ops.paired_nvfp4_supports_fused_swiglu()):
+        return None
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5218–L5244 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        ref_b, ref_sf = unfused()
+        small = operands(8, 1)
+        screened = []
+        for cid, name in enumerate(ops.paired_nvfp4_group_mm_swiglu_configs()):
+            for cm, cn in _valid_clusters(name):
+                tactic = (cid, cm, cn)
+                try:
+                    b, sf = fused(tactic)
+                    fused(tactic, *small)
+                    torch.cuda.synchronize()
+                except Exception as exc:
+                    logger.debug("paired_nvfp4 fused %s: skip %s (%s)", name, tactic, exc)
+                    continue
+                same = torch.equal(sf, ref_sf) and torch.equal(b[:, :cnt], ref_b[:, :cnt])
+                if not same:
+                    logger.warning(
+                        "paired_nvfp4 fused GEMM1 tactic %s differs from the unfused "
+                        "path — rejected.",
+                        tactic,
+                    )
+                    continue
+                screened.append((_bench(lambda t=tactic: fused(t), _SCREEN_MS), tactic))
+        if not screened:
+            return None
+        best = min(screened)[1]
+        fused_ms = _bench(lambda: fused(best), _FINAL_MS)
+        unfused_ms = _bench(unfused, _FINAL_MS)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L5255 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        return best if fused_ms < unfused_ms else None
```

**Computation.** With tactic support, form capacity buckets starting at the largest graph capture size, doubling until the maximum, or use the maximum alone. Cache by local expert count, widths, bucket list, interleave flag and activation. For each GEMM and capacity use actual packed weights and random BF16 inputs. Assign each expert $\min(C,\max(1,\lceil Ck/E\rceil))$ valid rows for capacity $C$, top-$k$ routing and $E$ global experts. Enumerate legal tile and cluster combinations. Compare valid output rows against the default with the stated tolerances. Screen passing candidates, probe up to three finalists using eight allocated rows and one valid row per expert and select the fastest surviving implementation. If none pass, retain the default. A fused first GEMM additionally requires interleaved weights, a successful small-capacity probe, equal output scale bytes and equal valid FP4 bytes against the unfused path. Enable it only if it wins the final comparison.

**Comparison** · *Release choice and runtime gap.* A tolerance check does not imply bitwise identity for ordinary GEMMs. The installed kernels, device, warmup inputs and timing decisions are not fixed by this commit.

## Routed inference

### 48. Map routes to rows and prepare the first operand

**Main body.** §2 and §3.4, grouped sparse GEMM, use routed matrices $X_e\in\mathbb R^{N_e\times K}$. §3.3 describes gating the expert output. The main body does not give a dispatch plan or capacity rule.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L3313–L3344 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        assert hidden_states.ndim == 2
+        E = self.num_experts
+        M = hidden_states.size(0)
+        prequantized = hidden_states.dtype == torch.uint8
+        k = hidden_states.size(1) * (2 if prequantized else 1)
+        n = w2.shape[2] * 2
+        counts, route_dest, src_tok, src_route = ops.paired_nvfp4_dispatch_plan(
+            topk_ids.contiguous(), self.first_expert, E, M
+        )
+        if prequantized:
+            # FP4 rows from before the all2all; the router weight, if applied
+            # on the input, was applied before quantization.
+            assert a1q_scale is not None
+            a1_fp4, a1_sf = ops.paired_nvfp4_scatter_fp4_planned(
+                hidden_states, a1q_scale.contiguous(), src_tok, counts, M
+            )
+        else:
+            assert hidden_states.dtype == torch.bfloat16
+            w_in = (
+                topk_weights.reshape(-1).to(torch.float32).contiguous()
+                if apply_router_weight_on_input
+                else None
+            )
+            a1_fp4, a1_sf = ops.paired_nvfp4_scatter_quant_act_planned(
+                hidden_states.contiguous(),
+                src_tok,
+                src_route,
+                w_in,
+                self.a1_gscale.reshape(-1).contiguous(),
+                counts,
+                M,
+            )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2422–L2433 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    Returns ``(expert_num_tokens i32 [E], route_dest i32 [T, topk],
+    src_tok i32 [E*cap], src_route i32 [E*cap])``. A kept routing lands in row
+    ``e*cap + r`` with ``r`` its stable rank among this rank's routings to
+    ``e`` (the rank the torch argsort plan computes); ``route_dest`` is -1 for
+    routings to other ranks' experts or past ``cap``. One launch up to 1024
+    routings, three above. Deterministic and capture-safe. Only if the wheel
+    provides it (``paired_nvfp4_supports_fused_dispatch``).
+    """
+    _ensure_paired_nvfp4_kernels()
+    return torch.ops.paired_nvfp4.dispatch_plan(
+        topk_ids, first_expert, num_local_experts, cap
+    )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3345–L3358 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        fused_out = _resize_cache(workspace13, (E, M, k))
+        run_paired_nvfp4_moe(
+            output=fused_out,
+            hidden_states=a1_fp4,
+            layer_state=self,
+            expert_num_tokens=counts,
+            activation=activation,
+            workspace13=workspace13,
+            workspace2=workspace2,
+            max_n=M,
+            n=n,
+            k=k,
+            a1q_scale=a1_sf,
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2448–L2451 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    _ensure_paired_nvfp4_kernels()
+    return torch.ops.paired_nvfp4.scatter_quant_act_planned(
+        a1, src_tok, src_route, topk_weights, gscale, expert_num_tokens, cap
+    )
```

**Computation.** In Standard mode upstream vLLM provides top-$k$ IDs and weights. Use token count as capacity. Each kept route maps to $e_{\rm local}\,\mathrm{cap}+r$ where $r$ is the number of earlier routes to that expert in token-major order. The plan specifies $-1$ for nonlocal or overflowing destinations. Scatter already packed input and its scales directly, or scatter BF16 input and quantize it once with the expert’s input multiplier. Supply the route weights here only if the upstream flag requests input weighting. Keep the route destinations to undo the grouping.

**Comparison** · *Match on variable row counts.* The native planner is called with local expert range and capacity. Its internal code and the upstream Qwen router flag are absent. Weighting before a nonlinear expert and weighting its output generally differ.

### 49. Handle batched dispatch when the Standard path is unavailable

**Main body.** §3.4 requires preserving routing-dependent problem shapes. The main body gives no stable-sort fallback, dropped-route sentinel or padding policy.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L3944–L3951 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        cap = min(self.max_num_tokens, T)
+        if self.cap_multiple > 1:
+            cap = min(
+                self.max_num_tokens,
+                ((cap + self.cap_multiple - 1) // self.cap_multiple)
+                * self.cap_multiple,
+            )
+        return cap
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3881–L3892 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        E = self.num_local_experts
+        first_expert = E * self.rank  # contiguous EP shard owned by this rank
+        T, topk = topk_ids.shape
+        cap = self._cap(T)  # per-expert row capacity
+        N = T * topk
+        device = topk_ids.device
+
+        flat_e = topk_ids.reshape(N).long() - first_expert  # global -> local idx
+        flat_tok = (
+            torch.arange(T, device=device).unsqueeze(1).expand(T, topk).reshape(N)
+        )
+        valid = (flat_e >= 0) & (flat_e < E)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3904–L3928 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        e_buckets = torch.where(valid, flat_e, torch.full_like(flat_e, E)).to(
+            torch.int16
+        )
+        order = torch.argsort(e_buckets, stable=True)  # [N], a permutation
+        sorted_e = e_buckets.index_select(0, order)
+        # First index of each routing's bucket among the sorted keys -> rank.
+        group_start = torch.searchsorted(sorted_e, sorted_e)
+        rank_sorted = torch.arange(N, device=device) - group_start  # always >= 0
+        dest = torch.empty_like(rank_sorted)
+        dest.scatter_(0, order, rank_sorted)  # [N]; meaningful only where valid
+        # Per-expert totals from the bucket boundaries (bucket E = invalid, dropped).
+        edges = torch.searchsorted(
+            sorted_e, torch.arange(E + 1, device=device, dtype=torch.int16)
+        )
+        counts = edges[1:] - edges[:-1]  # [E]
+
+        in_range = valid & (dest < cap)  # rank >= 0 by construction
+        trash = E * cap
+        # flat_e (not a sanitized e_idx) is safe here: where in_range is False the
+        # arithmetic result is discarded, and it is never used as an index.
+        dest_global = torch.where(
+            in_range, flat_e * cap + dest, torch.full_like(dest, trash)
+        )
+        expert_num_tokens = counts.clamp(max=cap).to(torch.int32)
+        return flat_tok, dest_global, in_range, expert_num_tokens, N, cap
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4001–L4018 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if self.fused_dispatch and quant_config.quant_dtype == "nvfp4":
+            import vllm._custom_ops as ops
+
+            counts, _, src_tok, src_route, cap = self._fused_plan_cached(topk_ids)
+            gscale = quant_config.a1_gscale
+            assert gscale is not None, "paired48 quant config must carry a1_gscale"
+            w = (
+                topk_weights.reshape(-1).to(torch.float32).contiguous()
+                if apply_router_weight_on_input
+                else None
+            )
+            b_a1q, a1q_sf = ops.paired_nvfp4_scatter_quant_act_planned(
+                a1, src_tok, src_route, w, gscale.reshape(-1).contiguous(), counts, cap
+            )
+            meta = mk.ExpertTokensMetadata(
+                expert_num_tokens=counts, expert_num_tokens_cpu=None
+            )
+            return b_a1q, a1q_sf, meta, None, None
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4037–L4043 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+            gscale = quant_config.a1_gscale
+            assert gscale is not None, "paired48 quant config must carry a1_gscale"
+            w = (
+                topk_weights.reshape(N).to(torch.float32).contiguous()
+                if apply_router_weight_on_input
+                else None
+            )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4049–L4058 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+            b_a1q, a1q_sf = ops.paired_nvfp4_scatter_quant_act(
+                a1,
+                flat_tok.contiguous(),
+                dest_global.contiguous(),
+                w,
+                gscale.reshape(-1).contiguous(),
+                expert_num_tokens.contiguous(),
+                cap,
+            )
+            return b_a1q, a1q_sf, meta, None, None
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4060–L4062 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        src = a1.index_select(0, flat_tok)  # [N, K]
+        if apply_router_weight_on_input:
+            src = src * topk_weights.reshape(N, 1).to(src.dtype)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4070–L4074 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        b_ext = torch.empty(E * cap + 1, K, dtype=a1.dtype, device=a1.device)
+        b_ext.index_copy_(0, dest_global, src)
+        b_a1 = b_ext[: E * cap].view(E, cap, K)
+
+        return b_a1, None, meta, None, None
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3201–L3209 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        assert hidden_states.ndim == 3, "batched experts expect [E, max_n, K]"
+        assert expert_tokens_meta is not None, "batched experts need token counts"
+        expert_num_tokens = expert_tokens_meta.expert_num_tokens
+        max_n = hidden_states.size(1)
+        # uint8 = FP4-packed input from the fused scatter+quant dispatch (two
+        # logical elements per byte); bf16 = unfused dispatch, quant in-driver.
+        prequantized = hidden_states.dtype == torch.uint8
+        k = hidden_states.size(2) * (2 if prequantized else 1)
+        n = w2.shape[2] * 2  # fp4 trailing dim is packed; recover logical n
```

**Computation.** With externally batched inputs the driver receives counts from metadata. For the single-device or replicated-token bridge, paired capacity is the smaller of the token count and the configured ceiling. A fused planner can provide counts and source indices directly. The Torch fallback rebases IDs, sorts valid local routes stably, derives the within-expert rank from bucket starts and clamps counts to capacity. The extra row $E_{\rm local}\,\mathrm{cap}$ absorbs discarded routes. A fused scatter can emit FP4 directly. Otherwise gather source rows, optionally apply input weights, scatter and discard the extra row. Rows beyond each count have unspecified contents.

**Comparison** · *Release choice.* Separate logical counts from allocated capacity. Reading padding as additional tokens would alter the contraction or combination.

### 50. Quantize the runtime input and distinguish the reference arithmetic

**Main body.** §3.4, following Eq. (5) and on p. 6, quantizes activations dynamically in blocks of 32. The main body does not specify an all-zero block rule or which scale divides the input before FP4 rounding.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L2790–L2799 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if hidden_states.dtype == torch.uint8:
+        assert a1q_scale is not None, (
+            "uint8 (FP4) hidden_states require the SFB scale from the fused "
+            "scatter+quant prepare"
+        )
+        a1_fp4, a1_sf = hidden_states, a1q_scale
+    else:
+        a1_fp4, a1_sf = quantize_act_to_nvfp4_sfb(
+            hidden_states, layer_state.a1_gscale, expert_num_tokens, features=w1_n
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2711 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    return ops.paired_nvfp4_quant_act(x, global_scale, expert_num_tokens, features)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2214–L2217 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    Quantizes bf16 ``x [E, max_n, K]`` per 32-element K block (the sparse MMA's
+    SFVecSize=32): ``bsf = amax/6``, ``b_act = e2m1(x / bsf)``, ``sfb =
+    ue4m3(bsf * gscale[e])`` — the FlashInfer convention ``b_act * sfb ~=
+    x * gscale``, so the per-expert GEMM ``alphas`` are unchanged. Returns
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2226–L2227 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    _ensure_paired_nvfp4_kernels()
+    return torch.ops.paired_nvfp4.quant_act(x, gscale, expert_num_tokens, features)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L1055 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+SF_BLOCK = 32  # sparse NVFP4 MMA SFVecSize: per-32 scales for BOTH operands
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L1128 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+def _ref_quant_act_gs32(x: torch.Tensor, gscale: float = 1.0) -> torch.Tensor:
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L1139–L1146 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    m, k = x.shape
+    xb = x.float().reshape(m, k // SF_BLOCK, SF_BLOCK)
+    amax = xb.abs().amax(dim=-1, keepdim=True)
+    bsf = torch.where(amax > 0, amax / 6.0, torch.ones_like(amax))
+    sf = (bsf * gscale).to(torch.float8_e4m3fn).to(torch.float32)
+    inv = torch.where(sf > 0, gscale / sf, torch.zeros_like(sf))
+    fp4 = cast_to_fp4(xb * inv)
+    return (fp4 * sf / gscale).reshape(m, k).to(x.dtype)
```

**Computation.** If scatter already emitted uint8 FP4, reuse it and its B-operand scale layout. Otherwise call the native quantizer for the active rows. The final two excerpts are a **test helper**, not the native implementation. For a nonzero block it takes $a=\max|x|/6$, or $a=1$ for a zero block, then $s=\operatorname{E4M3}(ag)$ and $\hat x=\operatorname{E2M1}(x\,g/s)s/g$, with zero inverse for a nonpositive stored scale. The wrapper docstring instead describes division by raw $a$. The difference can move a code across a rounding boundary.

**Comparison** · *Unverified native arithmetic.* An independent check on one all-ones block illustrates the global-scale distinction. Refinement uses $g=2688$ and stored scale 448, reconstructing 1. The test helper with the exported $g=1$ rounds $1/6$ to $11/64$ and reconstructs $6(11/64)=33/32$. This check uses the emulation. The CUDA result is unknown.

### 51. Execute the grouped sparse product with weights on the left

**Main body.** §2 and §3.4, pp. 5–6, write $Y_e=X_eW_e^\top$ as $Y_e^\top=W_eX_e^\top$. Row-major token storage can be read as column-major $X_e^\top$ without copying. The column-major result has the requested row-major layout. The sparse MMA uses both block scales and the epilogue combines tensor factors into $\alpha_e$ before converting the FP32 accumulator to BF16.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L2956–L2961 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        for cap, tactics in self.tactic_buckets:
+            if max_n <= cap:
+                return tactics
+        if max_n <= self.small_max_n:
+            return self.gemm1_tactic_small, self.gemm2_tactic_small
+        return self.gemm1_tactic, self.gemm2_tactic
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2800–L2807 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    gemm1_tactic, gemm2_tactic = layer_state.tactics_for(max_n)
+    # Untuned (autotune off, or it kept the default): the kernel's own pick for
+    # this capacity, e.g. the 256x128 tile for prefill-sized capacities on SM120.
+    if gemm1_tactic is None:
+        gemm1_tactic = ops.paired_nvfp4_suggest_tactic(max_n)
+    if gemm2_tactic is None:
+        gemm2_tactic = ops.paired_nvfp4_suggest_tactic(max_n)
+    fused_tactic = layer_state.fused_tactic_for(max_n)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2151–L2155 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    _ensure_paired_nvfp4_kernels()
+    import paired_nvfp4_kernels
+
+    suggest = getattr(paired_nvfp4_kernels, "suggest_tactic", None)
+    return None if suggest is None else tuple(suggest(max_n))
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2737–L2749 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    ops.paired_nvfp4_moe_mm(
+        out,
+        w_comp,
+        w_meta,
+        w_sf,
+        a_fp4,
+        a_sf,
+        alphas,
+        expert_num_tokens,
+        features,
+        k,
+        tactic=tactic,
+    )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2020–L2022 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if sf.dtype == torch.float8_e4m3fn:
+        return sf.view(torch.uint8)
+    return sf
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2189–L2203 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    _ensure_paired_nvfp4_kernels()
+    tactic_args = () if tactic is None else tuple(tactic)
+    return torch.ops.paired_nvfp4.group_mm(
+        out_tensors,
+        w_comp,
+        w_meta,
+        _as_sf_bytes(w_scales),
+        a_tensors,
+        _as_sf_bytes(a_scales),
+        alphas,
+        expert_num_tokens,
+        features,
+        k,
+        *tactic_args,
+    )
```

**Computation.** The driver selects the first capacity bucket that covers the current buffer. For an unset tactic it consults the wheel. The native order is output, compressed A values, A metadata, raw A scale bytes, packed B values, raw B scale bytes, per-expert factors, actual counts, output width, contraction width and optional tactic. For a logical row $m$ and token $t<N_e$, the paper’s arithmetic is $\operatorname{BF16}(\alpha_e\sum_b S^W_{e,m,b}S^X_{e,t,b}\sum_{j\in b}q^W_{e,m,j}q^X_{e,t,j})$, with structural zeros implicit and 32 logical coordinates per block. With the test convention for multiplicative globals, $\alpha_e=1/(g_Wg_X)$.

**Comparison** · *Match at the interface.* Both matrices and scales appear in the expected order with separate counts. The paper describes zero-copy views, persistent scheduling and an FP32 accumulator. The Python binding cannot verify those details or the exact reduction order.

### 52. Apply gate and up, SwiGLU and intermediate requantization

**Main body.** §3.3, Eq. (4), reconstructs the whole gate–up–down expert. §3.4 calls for a separately quantized intermediate SwiGLU activation. The main body does not choose a fusion boundary.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L2308–L2309 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    assert name == "silu", f"paired48_nvfp4: unsupported activation {name}"
+    return ("silu", 1.0, -1.0)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2784–L2786 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    act = layer_state.gated_act
+    e = hidden_states.size(0)
+    w1_n = 2 * n  # gate + up
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2972–L2975 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        for cap, tactic in self.fused_tactic_buckets:
+            if max_n <= cap:
+                return tactic
+        return None
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2808–L2839 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if fused_tactic is not None:
+        # GEMM1 epilogue computes SwiGLU and GEMM2's input quantization: no bf16
+        # c1 and no separate activation kernel. Byte-identical to the path below.
+        a2_fp4, a2_sf = ops.paired_nvfp4_group_mm_swiglu_quant(
+            layer_state.w13_weight_comp,
+            layer_state.w13_weight_meta,
+            layer_state.w13_weight_sf,
+            a1_fp4,
+            a1_sf,
+            layer_state.g1_alphas,
+            expert_num_tokens,
+            layer_state.a2_gscale,
+            features=w1_n,
+            k=k,
+            tactic=fused_tactic,
+            act=act,
+        )
+    else:
+        c1 = _resize_cache(workspace2, (e, max_n, w1_n))
+        _run_paired_nvfp4_grouped(
+            c1,
+            a1_fp4,
+            a1_sf,
+            layer_state.w13_weight_comp,
+            layer_state.w13_weight_meta,
+            layer_state.w13_weight_sf,
+            layer_state.g1_alphas,
+            expert_num_tokens,
+            features=w1_n,
+            k=k,
+            tactic=gemm1_tactic,
+        )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2842–L2858 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if _use_fused_silu_quant():
+            a2_fp4, a2_sf = ops.paired_nvfp4_silu_mul_quant_act(
+                c1,
+                layer_state.a2_gscale,
+                expert_num_tokens,
+                k,
+                interleaved=layer_state.w13_interleaved,
+                act=act,
+            )
+        else:
+            assert not layer_state.w13_interleaved
+            assert act[0] == "silu", "SiTU needs the fused activation quantizer"
+            a2 = _resize_cache(workspace13, (e, max_n, n))
+            torch.ops._C.silu_and_mul(a2, c1)
+            a2_fp4, a2_sf = quantize_act_to_nvfp4_sfb(
+                a2, layer_state.a2_gscale, expert_num_tokens, features=k
+            )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2272–L2278 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if interleaved:  # GEMM1 ran on interleaved W13 rows (paired_nvfp4_interleave_w13)
+        return torch.ops.paired_nvfp4.silu_mul_quant_act(
+            x2, gscale, expert_num_tokens, features, True
+        )
+    return torch.ops.paired_nvfp4.silu_mul_quant_act(
+        x2, gscale, expert_num_tokens, features
+    )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2355–L2360 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    _ensure_paired_nvfp4_kernels()
+    extra = tuple(act) if act is not None and act[0] != "silu" else ()
+    return torch.ops.paired_nvfp4.group_mm_swiglu_quant(
+        w_comp, w_meta, w_sf, a_fp4, a_sf, alphas, expert_num_tokens, gscale2,
+        features, k, *tactic, *extra,
+    )
```

**Computation.** For Qwen, the input width is `k` $=d$ and the intermediate width is `n` $=h$. The first product has $2h$ output features. A selected fused tactic returns the second product’s packed activations and scales directly. Otherwise write the gate/up product to an $[E,\mathrm{cap},2h]$ buffer. The fused activation-only operator takes the interleave flag. Without it, require non-interleaved rows, compute $\operatorname{SiLU}(\mathrm{gate})\odot\mathrm{up}$ and quantize the $[E,\mathrm{cap},h]$ tensor. Use the second input global and the downstream feature width $d$ for its scale layout.

**Comparison** · *Match on composition.* Each path targets the same nonlinear function and two activation quantization sites. The patch does not establish their bitwise equivalence for every input.

### 53. Run the down projection on valid rows

**Main body.** §3.3, Eq. (4), ends the expert at down. §3.4, grouped execution, retains a separate $N_e$ for each problem and returns BF16 after tensor scaling.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L2950 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        self.prezero_row0: bool = True
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L3661–L3662 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if getattr(prepare_finalize, "fused_dispatch", False):
+        experts.prezero_row0 = False
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2869–L2886 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    if layer_state.prezero_row0:
+        output[0, 0].zero_()
+
+    # GEMM2 (down): features = hidden k, contraction = intermediate n. Writes the
+    # batched [E, max_n, K] output in place; finalize() does the topk reduce.
+    _run_paired_nvfp4_grouped(
+        output,
+        a2_fp4,
+        a2_sf,
+        layer_state.w2_weight_comp,
+        layer_state.w2_weight_meta,
+        layer_state.w2_weight_sf,
+        layer_state.g2_alphas,
+        expert_num_tokens,
+        features=k,
+        k=n,
+        tactic=gemm2_tactic,
+    )
```

**Computation.** The second grouped call uses the down weights, their own metadata and scale arrays, the newly quantized intermediate and the second expert factor. Its contraction width is $h$ and output width is $d$. Populate the first $N_e$ rows of each expert’s output. The Torch fallback routes discarded gathers through flat row zero, so the driver pre-zeros that row in case local expert zero is empty. Fused combination can skip this write because it reads only kept rows.

**Comparison** · *Match.* The down projection has its own scale factors and the same logical routing counts. The row-zero guard is a property of the fallback implementation.

### 54. Combine the routed expert outputs

**Main body.** §3.3, text following Eq. (4), describes the coefficient $w_{te}$ weighting the expert output in the routed layer. §3.4 describes the grouped products and does not give the reduction order or precision of token combination.

**Release code**

`integrations/vllm/moe-sq-v0.30.0.patch` · L3359–L3364 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        w_out = (
+            None
+            if apply_router_weight_on_input
+            else topk_weights.to(torch.float32).contiguous()
+        )
+        ops.paired_nvfp4_moe_finalize(output, fused_out, route_dest, w_out)
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4092–L4107 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        if self.fused_dispatch:
+            import vllm._custom_ops as ops
+
+            _, route_dest, _, _, cap = self._fused_plan_cached(topk_ids)
+            assert fused_expert_output.size(1) == cap, (
+                "finalize must see the same per-expert capacity prepare produced"
+            )
+            w = (
+                None
+                if apply_router_weight_on_input
+                else topk_weights.to(torch.float32).contiguous()
+            )
+            ops.paired_nvfp4_moe_finalize(
+                output, fused_expert_output.contiguous(), route_dest, w
+            )
+            return
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L2494–L2502 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+    """Combine the batched ``[E, cap, K]`` expert output into token-order
+    ``out [T, K]``: ``out[t] = sum_k bf16(row * bf16(w[t, k]))`` over kept
+    routings, fp32 in top-k order. Bit-identical to index_select + bf16 multiply
+    + fp32 sum; never reads padded rows. ``topk_weights=None`` when the router
+    weight was applied on the input."""
+    _ensure_paired_nvfp4_kernels()
+    torch.ops.paired_nvfp4.moe_finalize(
+        out, fused_expert_output, route_dest, topk_weights
+    )
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4128–L4139 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        dest_clamped = torch.where(in_range, dest_global, torch.zeros_like(dest_global))
+        gathered = feo.index_select(0, dest_clamped)
+        if apply_router_weight_on_input:
+            coeff = in_range.reshape(N, 1).to(gathered.dtype)
+        else:
+            tw = topk_weights.reshape(N)
+            coeff = (
+                torch.where(in_range, tw, tw.new_zeros(()))
+                .reshape(N, 1)
+                .to(gathered.dtype)
+            )
+        contrib = gathered * coeff
```

`integrations/vllm/moe-sq-v0.30.0.patch` · L4149–L4150 · `584d78c3d24905c24a2574c29317c985328c9fef`

```diff
+        T, topk = topk_ids.shape
+        output.copy_(contrib.view(T, topk, K).sum(dim=1))
```

**Computation.** For output weighting the intended token update is $\sum_{e\in\operatorname{top}k(t)}w_{te}\hat f_e(x_t)$. Standard mode passes weights to the fused finalizer unless they were applied at input. Its documented contract rounds each product in BF16, then accumulates in top-$k$ order in FP32. The Torch bridge substitutes flat row zero for invalid routes, masks their coefficient to zero, casts coefficients to the gathered dtype, multiplies and sums along the top-$k$ axis before copying to the output. With input weighting it uses only a validity indicator. The surrounding model handles any cross-rank reduction and the residual connection.

**Comparison** · *Conditional match.* Output weighting agrees with the interpretation of Eq. (4). Input weighting would instead evaluate the nonlinearity on scaled inputs. The patch exposes that switch without fixing its upstream Qwen value. The live reduction kernel and surrounding model calls could not be inspected in this checkout.
