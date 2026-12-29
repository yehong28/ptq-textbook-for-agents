# Any-Precision LLM

**Q471 · ICML 2024 · Weight-only post-training quantization**

Yeonhong Park, Jake Hyun, SangLyul Cho, Bonggeun Sim, and Jae W. Lee. [*Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs*](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf) · [Proceedings](https://proceedings.mlr.press/v235/park24e.html) · [SNU-ARC/any-precision-llm at local HEAD](https://github.com/SNU-ARC/any-precision-llm/tree/372c732ce326f74edd542c99d5a646c797ae7580)

**Objective.** Serve several weight precisions from one checkpoint. Each scalar gets one finest-width integer label. At a lower precision, the leading bits select an entry in that precision’s own table of reconstruction values. The network keeps the same dimensions.

**Inputs and output.** Start with a pretrained causal language model, its tokenizer, calibration texts and a set of projections. For each selected weight matrix $W\in\mathbb R^{N\times K}$, $N$ counts output channels and $K$ counts input features. Write $s$ for the seed width, $P$ for the final parent width and $b$ for the width requested at inference. With the default one group per row, the logical decoder is

$$
\widehat W^{(b)}_{rj}
= C_b\!\left[r,\left\lfloor Z_{rj}/2^{P-b}\right\rfloor\right],
\qquad Y=X(\widehat W^{(b)})^\top+\beta .
$$

$Z$ contains the $P$-bit labels before packing. $C_b$ contains $2^b$ FP16 centroids per row. $X$ has last dimension $K$ and $\beta$ is the original bias when present. This identity describes the values. The order of floating-point accumulation depends on the number of input rows.

**Reading the evidence.** The paper side uses the ICML main body only. Its fitting procedure has no numbered equation or standalone algorithm. Figure 2 numbers the fitting stages, Figure 6 numbers the thread operations, and Figure 8 numbers the transpose instructions. The formulas in this entry are derivations unless tied explicitly to a displayed paper expression. Each source block is a continuous excerpt of the Git object at `372c732ce326f74edd542c99d5a646c797ae7580`. The comparison distinguishes agreement, choices the paper leaves unspecified, and differences that affect the computation.

## Execution order

The README command follows steps 1–8 and 12–23. The demo continues at step 24. After dispatch, small inputs use steps 29–37 and larger inputs use step 38. Both return through step 39. Steps 9–11 and 40–41 describe separate options.

- [1–8 · Inputs and calibration](#inputs-and-calibration)
- [9–11 · Optional sparse preprocessing](#optional-sparse-preprocessing)
- [12–19 · Fit and refine each row](#fit-and-refine-each-row)
- [20–23 · Pack the checkpoint](#pack-the-checkpoint)
- [24–28 · Reload and select a width](#reload-and-select-a-width)
- [29–39 · Decode and multiply](#decode-and-multiply)
- [40–41 · Separate dense export](#separate-dense-export)

## Inputs and calibration

### 1. Choose the seed, parent and stopping point

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.1, Fig. 2, steps 1–2. Quantize the FP16 model at $n_1$ and let $n_{i+1}=n_i+1$ until the parent width $n_K$ in the paper’s notation. §6.1, p. 7, uses a three-bit SqueezeLLM seed and grows through eight bits.

**Code**

[`README.md` · L119](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/README.md#L119) · `372c732ce326f74edd542c99d5a646c797ae7580`

```bash
python quantize.py meta-llama/Llama-2-7b-chat-hf
```

[`quantize.py` · L1–L35](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/quantize.py#L1-L35) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
import argparse
from any_precision.quantization import any_precision_quantize

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize a model to any precision")
    parser.add_argument("model", type=str, help="The model to quantize")
    parser.add_argument("--seed_precision", type=int, help="The precision to quantize the seed to")
    parser.add_argument("--parent_precision", type=int, help="The precision to quantize the parent to")
    parser.add_argument("--mode", type=str, default="pack", help="The mode to run in")
    parser.add_argument("--yaml_path", type=str, help="The path to the architecture config yaml file")
    parser.add_argument("--cache_dir", type=str, help="The directory to cache results in")
    parser.add_argument("--dataset", type=str, help="The dataset to use")
    parser.add_argument("--seq_len", type=int, help="The sequence length to use")
    parser.add_argument("--num_examples", type=int, help="The number of examples to use")
    parser.add_argument("--cpu_count", type=int, help="The number of CPUs to use for parallelization")
    parser.add_argument('--overwrite_gradients', action="store_true",
                        help="Whether to overwrite the gradients stored to disk")
    parser.add_argument("--overwrite_quantize", action="store_true",
                        help="Whether to overwrite the parent model stored to disk")
    parser.add_argument("--overwrite_pack", action="store_true",
                        help="Whether to overwrite the packed model stored to disk")
    parser.add_argument("--random_state", type=int,
                        help="The random state to use for reproducibility\n"
                             "[WARNING] May not be reproducible across different machines")
    parser.add_argument("--cpu_only", action="store_true",
                        help="Whether to run the quantization on CPU only. Use when GPU VRAM is limited.")
    parser.add_argument("--group_count", type=int,
                        help="Experimental: Group count per row - the default is 1")
    parser.add_argument("--dns", action="store_true",
                        help="REALLY Experimental: Whether to run Dense & Sparse quantization")

    args = parser.parse_args()

    # only pass options that are not None
    any_precision_quantize(**{k: v for k, v in args.__dict__.items() if v is not None})
```

[`any_precision/quantization/__init__.py` · L1](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/__init__.py#L1) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
from .main import any_precision_quantize
```

[`any_precision/quantization/config.py` · L1–L6](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/config.py#L1-L6) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
DEFAULT_DATASET = 'c4'
DEFAULT_SEQ_LEN = 512
DEFAULT_NUM_EXAMPLES = 100
DEFAULT_CACHE_DIR = 'cache'
DEFAULT_SEED_PRECISION = 3
DEFAULT_PARENT_PRECISION = 8
```

[`any_precision/quantization/main.py` · L22–L41](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L22-L41) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def any_precision_quantize(
        model,
        seed_precision=DEFAULT_SEED_PRECISION,
        parent_precision=DEFAULT_PARENT_PRECISION,
        mode='pack',
        yaml_path=None, cache_dir=DEFAULT_CACHE_DIR,
        dataset=DEFAULT_DATASET, seq_len=DEFAULT_SEQ_LEN, num_examples=DEFAULT_NUM_EXAMPLES,
        cpu_count=os.cpu_count(),
        overwrite_gradients=False,
        overwrite_quantize=False,
        overwrite_pack=False,
        random_state=None,
        group_count=1,
        dns=False,
        sensitivity_outlier_percent=0.05,
        threshold_outlier_percent=0.40,
        cpu_only=False,
):
    assert mode in ['gradients', 'quantize', 'pack'], \
        "mode must be one of 'gradients', 'quantize', or 'pack'. Use 'pack' to run the entire pipeline."
```

[`any_precision/quantization/quantize.py` · L255](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L255) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    assert seed_precision <= parent_precision, "Parent precision should be equal or higher than seed precision"
```

The README command fixes the concrete example for this entry. The CLI drops `None` options, so the function defaults give $s=3$, $P=8$, one group, dense weights and `mode='pack'`. The two earlier stopping points return after gradient collection or after fitting. A smaller requested range still includes every integer in it. With $s=P$ the seed itself supplies the final labels.

**Comparison — Agreement.** The default widths follow §6.1. The CLI uses the chat checkpoint, while the paper names the model family. The two-bit example in Fig. 3 illustrates splitting. The released CUDA kernels accept only 3–8 bits.

### 2. Load the model and retain the original parameter state

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.1, Fig. 2, step 1 starts from FP16. The main body does not prescribe the model loader, device placement, tokenizer or the lifetime of the original tensors.

**Code**

[`any_precision/quantization/main.py` · L70](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L70) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    analyzer = get_analyzer(model, yaml_path=yaml_path, include_tokenizer=True, cpu_only=cpu_only)
```

[`any_precision/analyzer/utils.py` · L5–L17](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/utils.py#L5-L17) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def load_model(model_str_or_model, dtype=torch.float16, cpu_only=False):
    """Returns a model from a string or a model object. If a string is passed, it will be loaded from the HuggingFace"""
    if isinstance(model_str_or_model, str):
        model = AutoModelForCausalLM.from_pretrained(
            model_str_or_model,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map='cpu' if cpu_only else 'auto',
        )
    else:
        assert isinstance(model_str_or_model, PreTrainedModel), "model must be a string or a PreTrainedModel"
        model = model_str_or_model
    return model
```

[`any_precision/analyzer/utils.py` · L25–L27](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/utils.py#L25-L27) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    elif isinstance(model_str_or_model_or_tokenizer, PreTrainedModel):
        model_str = model_str_or_model_or_tokenizer.name_or_path
        return AutoTokenizer.from_pretrained(model_str, trust_remote_code=True)
```

[`any_precision/analyzer/analyzer.py` · L52–L64](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L52-L64) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def __init__(self, model: AutoModelForCausalLM, module_names, model_name, layers_name, include_tokenizer=False):
        self.model = model
        self.module_names = module_names
        self.model_name = model_name
        self.layers_name = layers_name
        self.config = model.config
        self.state_dict = model.state_dict()
        self.dropped_original_weights = False
        self.num_layers = len(self.get_layers())
        self.tokenizer = None
        if include_tokenizer:
            self.tokenizer = load_tokenizer(model)
        self._model_weights = {}
```

A model string uses the Transformers causal-LM loader in FP16, with automatic placement unless `cpu_only` is set. Passing a model object preserves its current dtype. The analyzer captures a state dictionary for the eventual checkpoint and loads the tokenizer using the model’s own name. The dictionary initially holds tensor references. Later fitting reads the live modules separately.

**Comparison — Agreement at entry.** The example loads FP16. Calibration can subsequently round the live values again, while the saved state supplies the unselected parameters.

### 3. Select the weight matrices in every decoder block

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Fig. 5 treats one linear operator with a centroid-table row for each output channel. §6.1 names model families. The main body does not list the projections or give a selection rule for another architecture.

**Code**

[`any_precision/analyzer/analyzer.py` · L9–L42](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L9-L42) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def get_analyzer(model, yaml_path=None, include_tokenizer=False, cpu_only=False):
    # Load model from string if necessary
    model = load_model(model, cpu_only=cpu_only)

    # Anyprecision quantized model
    if hasattr(model.config, 'anyprec'):
        return ModelAnalyzer.from_arch_config(model, model.config.anyprec['arch_config'])

    # Unspecified model quantization config
    if yaml_path is None:
        dirpath = os.path.dirname(os.path.realpath(__file__))
        yaml_dir = os.path.join(dirpath, f'./architectures/')
        assert len(model.config.architectures) == 1, "Model has multiple architectures"
        # Check if there is a yaml file for the model architecture
        for file in os.listdir(yaml_dir):
            if file.endswith(".yaml"):
                with open(os.path.join(yaml_dir, file)) as f:
                    yaml_contents = yaml.safe_load(f)
                if model.config.architectures[0] == yaml_contents['architecture']:
                    return ModelAnalyzer.from_arch_config(model, yaml_contents['arch_config'], include_tokenizer)
        else:
            # If no yaml file is found, use AutoQuantConfig
            logging.warning((f"Attempting to use AutoArchConfig for architecture:"
                             f" {model.config.architectures[0]}"))
            logging.warning("This may not work as expected!")
            return ModelAnalyzer.from_autoconfig(model, include_tokenizer=include_tokenizer)

    # Specified model quantization config
    else:
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"Specified yaml file does not exist: {yaml_path}")
        with open(yaml_path) as f:
            yaml_contents = yaml.safe_load(f)
        return ModelAnalyzer.from_arch_config(model, yaml_contents['arch_config'], include_tokenizer=include_tokenizer)
```

[`any_precision/analyzer/architectures/llama.yaml` · L1–L12](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/architectures/llama.yaml#L1-L12) · `372c732ce326f74edd542c99d5a646c797ae7580`

```yaml
architecture: "LlamaForCausalLM"
arch_config:
  model_name: "model"
  layers_name: "layers"
  module_names:
    - "self_attn.q_proj"
    - "self_attn.k_proj"
    - "self_attn.v_proj"
    - "self_attn.o_proj"
    - "mlp.gate_proj"
    - "mlp.up_proj"
    - "mlp.down_proj"
```

[`any_precision/analyzer/analyzer.py` · L84–L101](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L84-L101) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def get_layers(self):
        """Return the layers of the model."""
        if self.dropped_original_weights:
            raise ValueError("Original weights have been dropped")
        module = self.get_model()
        for attrib_name in self.layers_name.split('.'):
            module = getattr(module, attrib_name)
        return module

    def get_modules(self, layer):
        """Return the relevant modules of the layer."""
        modules = {}
        for module_name in self.module_names:
            module = layer
            for attrib_name in module_name.split('.'):
                module = getattr(module, attrib_name)
            modules[module_name] = module
        return modules
```

[`any_precision/analyzer/analyzer.py` · L117–L124](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L117-L124) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def get_model(self):
        """Return the model."""
        if self.dropped_original_weights:
            raise ValueError("Original weights have been dropped")
        module = self.model
        for attrib_name in self.model_name.split('.'):
            module = getattr(module, attrib_name)
        return module
```

For the example, follow `model.layers` and the seven listed paths in every block. Only their `weight` tensors enter clustering. Attention and MLP biases, embeddings, normalization parameters and the output head retain their own state entries. The analyzer gives embedded `anyprec` metadata precedence, then uses the supplied YAML if present, otherwise a built-in architecture match or the fallback below.

**Comparison — Unspecified selection.** The row convention matches Fig. 5. Changing the module list changes both which gradients are squared and which matrices are replaced on reload.

### 4. Resolve the other architecture branches

**Main body** · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=7) · §6.1, Methodology includes Mistral and OPT. The main body gives no projection paths, Phi configuration or automatic discovery procedure.

**Code**

[`any_precision/analyzer/architectures/mistral.yaml` · L1–L12](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/architectures/mistral.yaml#L1-L12) · `372c732ce326f74edd542c99d5a646c797ae7580`

```yaml
architecture: "MistralForCausalLM"
arch_config:
  model_name: "model"
  layers_name: "layers"
  module_names:
    - "self_attn.q_proj"
    - "self_attn.k_proj"
    - "self_attn.v_proj"
    - "self_attn.o_proj"
    - "mlp.gate_proj"
    - "mlp.up_proj"
    - "mlp.down_proj"
```

[`any_precision/analyzer/architectures/opt.yaml` · L1–L11](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/architectures/opt.yaml#L1-L11) · `372c732ce326f74edd542c99d5a646c797ae7580`

```yaml
architecture: "OPTForCausalLM"
arch_config:
  model_name: "model.decoder"
  layers_name: "layers"
  module_names:
    - "self_attn.q_proj"
    - "self_attn.k_proj"
    - "self_attn.v_proj"
    - "self_attn.out_proj"
    - "fc1"
    - "fc2"
```

[`any_precision/analyzer/architectures/phi.yaml` · L1–L11](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/architectures/phi.yaml#L1-L11) · `372c732ce326f74edd542c99d5a646c797ae7580`

```yaml
architecture: "PhiForCausalLM"
arch_config:
  model_name: "model"
  layers_name: "layers"
  module_names:
    - "self_attn.q_proj"
    - "self_attn.k_proj"
    - "self_attn.v_proj"
    - "self_attn.dense"
    - "mlp.fc1"
    - "mlp.fc2"
```

[`any_precision/analyzer/analyzer.py` · L143–L173](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L143-L173) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def to_dict(self):
        return {
            "module_names": self.get_module_names(),
            "model_name": self.get_model()[0],
            "layers_name": self.get_layers()[0],
        }

    def get_module_names(self):
        layers_name, layers = self.get_layers()
        first_layer = next(layers.children())
        # find all linear layers
        module_names = []
        for name, module in first_layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                module_names.append(name)
        return module_names

    def get_model(self):
        for name, module in self.model.named_modules():
            if module is not self.model and isinstance(module, PreTrainedModel):
                return name, module
        else:
            raise ValueError("Model not found")

    def get_layers(self):
        model_name, model = self.get_model()
        for name, module in model.named_children():
            if isinstance(module, torch.nn.ModuleList):
                return name, module
        else:
            raise ValueError("Model layers not found")
```

Mistral uses the same seven paths as Llama. OPT descends through `model.decoder` and has six targets. Phi uses `self_attn.dense` and two MLP matrices in addition to Q, K and V. With no matching YAML, take the first nested pretrained model, its first direct module list and all linear submodules of its first block. Reuse those names for every block.

**Comparison — Release choice.** The fallback assumes a repeated block structure. It neither discovers a different schema per layer nor guarantees a compatible packed layout for arbitrary modules.

### 5. Resolve cache keys and overwrite dependencies

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.1, Fig. 2 specifies stage order. The main body does not describe cached gradients, partial fits, or existing output directories.

**Code**

[`any_precision/quantization/main.py` · L43–L53](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L43-L53) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if overwrite_gradients:
        if not overwrite_quantize:
            logging.warning("Parent model needs to be recalculated if gradients are recalculated. "
                            "Setting overwrite_quantize to True.")
            overwrite_quantize = True

    if overwrite_quantize:
        if not overwrite_pack:
            logging.warning("Packed model needs to be recalculated if parent model is recalculated. "
                            "Setting overwrite_pack to True.")
            overwrite_pack = True
```

[`any_precision/quantization/main.py` · L62–L63](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L62-L63) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    model_string = model if isinstance(model, str) else model.name_or_path
    model_name = model_string.split("/")[-1]
```

[`any_precision/quantization/main.py` · L74–L83](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L74-L83) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    gradients_cache_path = (f"{cache_dir}/gradients/"
                            f"({model_name})-{dataset}_s{num_examples}_blk{seq_len}.pt")

    quantized_cache_path = (f"{cache_dir}/quantized/"
                          f"{'dns-' if dns else ''}({model_name})-w{parent_precision}_orig{seed_precision}"
                          f"-gc{group_count}-{dataset}_s{num_examples}_blk{seq_len}")

    model_output_path = (f"{cache_dir}/packed/"
                         f"anyprec-({model_name})-w{parent_precision}_orig{seed_precision}"
                         f"-gc{group_count}-{dataset}_s{num_examples}_blk{seq_len}")
```

[`any_precision/quantization/main.py` · L91–L104](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L91-L104) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if overwrite_gradients and os.path.exists(gradients_cache_path):
        # if the user wants to recalculate the gradients, delete the cached gradients
        logging.info(f"Detected cached gradients at {gradients_cache_path}. Will delete and recalculate.")
        os.remove(gradients_cache_path)

    # this will load and return the gradients if they exist, or calculate them if they don't
    model_gradients = get_gradients(
        analyzer=analyzer,
        dataset=dataset,
        seq_len=seq_len,
        num_examples=num_examples,
        save_path=gradients_cache_path,
        random_state=random_state,
    )
```

[`any_precision/quantization/gradients.py` · L18–L21](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/gradients.py#L18-L21) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if save_path is not None and os.path.isfile(save_path):
        logging.info(f"Gradients already calculated and saved at {save_path}.")
        logging.info(f"Loading gradients...")
        return torch.load(save_path, weights_only=False)
```

Use the last slash-separated model component plus dataset, sample count and length for gradient reuse. Fit and pack paths also include $P,s,G$, where $G$ is the group count. Only the fit path has the optional `dns-` prefix. Recomputing gradients forces a refit and repack if those stages are reached. Recomputing only the fit forces a repack but permits cached gradients.

**Comparison — Unspecified and consequential.** The keys omit model revision, tokenizer revision, YAML, random state and outlier percentages. A cache hit returns before sampling and before the BF16 cast. Even a changed random state can therefore reuse an earlier statistic.

### 6. Draw the calibration sequences

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2, Fig. 3 and accompanying text motivate sensitivity-weighted clustering. The main body gives no calibration corpus, sample count, sequence length, random seed or cropping rule. The dataset list in §6.1 concerns evaluation.

**Code**

[`any_precision/quantization/gradients.py` · L25–L28](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/gradients.py#L25-L28) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    model = analyzer.model
    tokenizer = analyzer.tokenizer

    input_tokens = get_tokens(dataset, 'train', tokenizer, seq_len, num_examples, seed=random_state)
```

[`any_precision/quantization/datautils.py` · L27–L34](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L27-L34) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _get_c4(split):
    assert split in ['train', 'validation'], f"Unknown split {split} for c4"

    if split == 'train':
        data = load_dataset(
            'allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train',
            trust_remote_code=True
        )
```

[`any_precision/quantization/datautils.py` · L42](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L42) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    return data['text']
```

[`any_precision/quantization/datautils.py` · L53–L79](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L53-L79) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _sample_and_tokenize(texts, tokenizer, seq_len, num_samples, seed=None):
    assert num_samples <= len(texts), \
        f"num_samples({num_samples}) should be less than or equal to the number of texts({len(texts)})"

    # this works for None too, effectively setting random seeds
    random.seed(seed)
    np.random.seed(seed)

    selected_indices = set()

    samples = []
    while len(samples) < num_samples:
        idx = random.randint(0, len(texts) - 1)
        if idx in selected_indices:  # we don't want to sample the same text twice
            continue
        text = texts[idx]

        tokens = tokenizer(text, return_tensors='pt')['input_ids'][0]
        if len(tokens) < seq_len:  # if the text is too short, we skip it
            continue

        tokens = tokens[:seq_len]

        selected_indices.add(idx)
        samples.append(tokens)

    return samples
```

[`any_precision/quantization/datautils.py` · L87–L88](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L87-L88) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    elif dataset_name == 'c4':
        return _get_c4(split)
```

[`any_precision/quantization/datautils.py` · L95–L99](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L95-L99) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def get_tokens(dataset_name, split, tokenizer, seq_len, num_samples, seed=None):
    logging.info(f"Fetching dataset: {dataset_name}")
    texts = _get_dataset(dataset_name, split)
    logging.info(f"Sampling {num_samples} samples of length {seq_len} from {dataset_name}...")
    return _sample_and_tokenize(texts, tokenizer, seq_len, num_samples, seed)
```

The defaults draw 100 accepted record indices from the first English C4 training shard. Python’s RNG draws indices inclusively. Tokenize a whole record with the tokenizer’s default special-token behavior, reject fewer than 512 tokens and keep positions 0 through 511 otherwise. Only accepted indices enter the set. Distinct records can contain identical text. The assertion bounds the requested count by total records, so too few long records can leave the loop searching indefinitely.

**Comparison — Release choice.** A fixed `random_state` seeds Python and NumPy in this sampler. The default `None` leaves the sample unfixed. There is no random window inside a document, concatenation across documents or padding.

### 7. Substitute a requested calibration corpus

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2 gives no alternative sampling branches or text normalization rules.

**Code**

[`any_precision/quantization/datautils.py` · L82–L92](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L82-L92) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _get_dataset(dataset_name, split):
    if dataset_name == 'wikitext2':
        return _get_wikitext2(split)
    elif dataset_name == 'ptb':
        return _get_ptb(split)
    elif dataset_name == 'c4':
        return _get_c4(split)
    elif dataset_name == 'pileval':
        return _get_pileval(split)
    else:
        raise ValueError(f"Unknown dataset {dataset_name}")
```

[`any_precision/quantization/datautils.py` · L7–L24](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L7-L24) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _get_wikitext2(split):
    assert split in ['train', 'validation', 'test'], f"Unknown split {split} for wikitext2"

    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split=split, trust_remote_code=True)
    return data['text']


def _get_ptb(split, slice_unk=True):
    assert split in ['train', 'validation', 'test'], f"Unknown split {split} for ptb"

    data = load_dataset('ptb_text_only', 'penn_treebank', split=split,
                        trust_remote_code=True)
    data_list = data['sentence']

    if slice_unk:
        data_list = [s.replace('<unk>', '< u n k >') for s in data_list]

    return data_list
```

[`any_precision/quantization/datautils.py` · L45–L50](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/datautils.py#L45-L50) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _get_pileval(split):
    if split != 'validation':
        logging.warning(f"Pileval only has a validation split, but got split={split}. Using validation split.")
    data = load_dataset("mit-han-lab/pile-val-backup", split="validation", trust_remote_code=True)

    return data['text']
```

The same prefix sampler receives individual WikiText-2 raw text entries, individual PTB sentences after the literal unknown-token replacement, or Pile validation texts. The last branch uses validation even though gradient collection asks for training. An unrecognized identifier raises an error.

**Comparison — Release choice.** The unit passed to the minimum-length check changes with the corpus. In particular, short sentences are never joined to satisfy that check.

### 8. Square each sequence gradient before accumulating it

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2, paragraph preceding Fig. 3. Sensitivity comes from an approximation to the second derivative of loss with respect to each weight. The main body provides no estimator equation, backward-pass order or computational dtype.

**Code**

[`any_precision/quantization/gradients.py` · L33–L58](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/gradients.py#L33-L58) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    # Preserve the original weights for packing without retaining a second GPU
    # copy when calibration converts the model to bfloat16.
    analyzer.state_dict = {name: tensor.cpu() for name, tensor in analyzer.state_dict.items()}

    model = model.bfloat16()
    model.eval()

    layers = analyzer.get_layers()

    # Register hook to store the square of the gradients
    def square_grad_hook(grad):
        return grad.pow(2)

    hooks = []

    for layer in layers:
        for module in analyzer.get_modules(layer).values():
            hooks.append(module.weight.register_hook(square_grad_hook))

    # Calculate gradients through loss.backward()
    for tokens in tqdm(input_tokens, desc="Calculating gradients"):
        tokens = tokens.to(model.device)
        tokens = tokens.unsqueeze(0)
        outputs = model(input_ids=tokens, labels=tokens)
        loss = outputs.loss
        loss.backward()
```

[`any_precision/quantization/gradients.py` · L60–L73](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/gradients.py#L60-L73) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    # Remove hooks
    for hook in hooks:
        hook.remove()

    # Move model back to cpu
    model.cpu()

    # Harvest the gradients
    gradients = []
    for layer in layers:
        gradients_per_layer = {}
        for module_name, module in analyzer.get_modules(layer).items():
            gradients_per_layer[module_name] = module.weight.grad
        gradients.append(gradients_per_layer)
```

[`any_precision/quantization/gradients.py` · L86–L89](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/gradients.py#L86-L89) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(gradients, save_path)

    return gradients
```

[`any_precision/quantization/main.py` · L107–L108](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L107-L108) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if mode == 'gradients':
        return
```

On a cache miss, retain the pre-conversion state on CPU, convert the live model to BF16 and put it in evaluation mode with autograd enabled. Hook each selected weight. For each sequence, add a batch dimension, pass the same $[1,L]$ IDs as inputs and labels and backpropagate the model’s scalar loss once. For ordinary Llama causal loss, token $t$ predicts token $t+1$ with the loss averaged over the shifted targets. The release delegates that shift and reduction to the model.

Starting from empty gradients, the intended arithmetic for weight $j$ is

$$
a_j=\sum_{u=1}^{S}\left(\frac{\partial\ell_u}{\partial w_j}\right)^2.
$$

The hook acts on the gradient of the whole sequence loss. Token contributions combine before the square. Different sequences combine after the square. Both the hook result and the leaf accumulation follow the parameter gradient dtype. There is no division by $S$, intervening gradient reset, optimizer update or later Hessian construction. A supplied model with existing gradients would carry them into this accumulation.

**Comparison — Same role, estimator specified by code.** A squared sequence gradient is a diagonal importance proxy. Squaring a sum across sequences would introduce cross-sequence terms. The returned list contains raw layer and module gradient tensors, with the FP32 conversion deferred until fitting.

## Optional sparse preprocessing

### 9. Separate the most sensitive entries in dense-and-sparse mode

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2 selects SqueezeLLM as the clustering backbone. The main body does not specify a sparse side tensor, an outlier fraction or this two-pass procedure.

**Code**

[`any_precision/quantization/main.py` · L112–L119](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L112-L119) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if dns:
        logging.info("------------------- Dense & Sparse -------------------")
        sparse_model_weights = remove_outliers(
            analyzer=analyzer,
            gradients=model_gradients,
            sensitivity_outlier_percent=sensitivity_outlier_percent,
            threshold_outlier_percent=threshold_outlier_percent,
        )
```

[`any_precision/quantization/dense_and_sparse.py` · L147–L155](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L147-L155) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def remove_outliers(analyzer, gradients, sensitivity_outlier_percent, threshold_outlier_percent):
    # This removes the sensitivity outliers from the weights stored in the analyzer, and returns the removed weights
    sparse_model_weights_1 = _remove_outliers_by_sensitivity(analyzer, gradients, sensitivity_outlier_percent)

    # Find the thresholds to achieve the desired outlier percentage
    thresholds_by_module = _find_thresholds(analyzer, threshold_outlier_percent)

    # This removes the threshold outliers from the weights stored in the analyzer, and returns the removed weights
    sparse_model_weights_2 = _remove_outliers_by_threshold(analyzer, thresholds_by_module)
```

[`any_precision/quantization/dense_and_sparse.py` · L126–L144](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L126-L144) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    for l in tqdm(range(analyzer.num_layers), desc="Removing sensitivity outliers"):
        model_layer = analyzer.get_layer_weights(l)
        sparse_model_weights_by_layer = {}
        for module_name in analyzer.module_names:
            module_weight = model_layer[module_name]
            gradient = gradients[l][module_name]  # this is a torch tensor
            # get the top sensitivity_outlier_percent% of the gradients
            topk = int(sensitivity_outlier_percent * gradient.numel() / 100)
            _, indices = torch.topk(gradient.abs().flatten(), topk)
            sparse_mask = torch.zeros_like(module_weight, dtype=torch.bool)
            sparse_mask.view(-1)[indices] = 1
            # Save the sparse weights
            sparse_model_weights_by_layer[module_name] = module_weight * sparse_mask
            # Zero out the outliers
            module_weight[sparse_mask] = 0

        sparse_model_weights.append(sparse_model_weights_by_layer)

    return sparse_model_weights
```

[`any_precision/analyzer/analyzer.py` · L103–L115](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L103-L115) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def get_layer_weights(self, layer_idx):
        """Return the relevant weights of the model."""
        if self.dropped_original_weights:
            raise ValueError("Original weights have been dropped")
        if layer_idx in self._model_weights:
            return self._model_weights[layer_idx]
        layers = self.get_layers()
        layer_data = {}
        modules = self.get_modules(layers[layer_idx])
        for name, module in modules.items():
            layer_data[name] = module.weight.data.cpu()
        self._model_weights[layer_idx] = layer_data
        return layer_data
```

This entire section is bypassed by the README recipe. With the dense-and-sparse option (`dns=True`), process each selected matrix independently. Take the top $\lfloor 0.05\,NK/100\rfloor$ positions in the flattened absolute sensitivity tensor, using `torch.topk` for ties. Copy the corresponding original values to a masked tensor and set those entries to zero in the analyzer’s cached CPU weights. The sensitivities themselves are unchanged. The next pass sees these zeros.

**Comparison — Release-only option.** Applying this mask before magnitude thresholding changes the distribution used to find thresholds and the samples that enter the dense fit.

### 10. Choose one range multiplier across all selected matrices

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2 has no corresponding quartile, threshold or bisection equation.

**Code**

[`any_precision/quantization/dense_and_sparse.py` · L47–L51](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L47-L51) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _process_module(module_data):
    layer_index, module_name, module_weight = module_data
    sorted_weights = np.sort(module_weight.flatten()).astype(np.float32)  # fp32 for numba
    total_params = module_weight.numel()
    return layer_index, module_name, sorted_weights, total_params
```

[`any_precision/quantization/dense_and_sparse.py` · L54–L72](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L54-L72) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _find_thresholds(analyzer, outlier_percent, tolerance=0.0001):
    assert outlier_percent < 50, "Outlier ratio must be less than 0.5"

    model_weights = [analyzer.get_layer_weights(l) for l in range(analyzer.num_layers)]

    tasks = []
    for layer_index, model_layer in enumerate(model_weights):
        for module_name in analyzer.module_names:
            module_weight = model_layer[module_name]
            tasks.append((layer_index, module_name, module_weight))

    sorted_flattened_weights = []
    total_params = 0

    results = process_map(_process_module, tasks, chunksize=1, max_workers=None, desc="Preprocessing weights")

    for layer_index, module_name, sorted_weights, params in results:
        sorted_flattened_weights.append(sorted_weights)
        total_params += params
```

[`any_precision/quantization/dense_and_sparse.py` · L15–L26](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L15-L26) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    q1 = weights[len(weights) // 4]
    q3 = weights[3 * len(weights) // 4]
    low = q1 - trange * (q3 - q1)
    high = q3 + trange * (q3 - q1)
    larger_abs = max(abs(low), abs(high))
    return larger_abs


@numba.njit(cache=True)
def _module_get_outlier_count_from_threshold(weights, threshold):
    # Assumes sorted weights, O(log n)
    return np.searchsorted(weights, -threshold) + len(weights) - np.searchsorted(weights, threshold)
```

[`any_precision/quantization/dense_and_sparse.py` · L30–L44](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L30-L44) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _module_get_outlier_count_from_range(weights, trange):
    # Assumes sorted weights, O(log n)
    threshold = _module_get_threshold_from_range(weights, trange)
    return _module_get_outlier_count_from_threshold(weights, threshold), threshold


@numba.njit(cache=True)
def _get_outlier_count_from_range(trange, sorted_flattened_weights):
    total_outliers = 0
    thresholds = np.empty(len(sorted_flattened_weights), dtype=np.float32)
    for i, module_weight in enumerate(sorted_flattened_weights):
        num_outliers, threshold = _module_get_outlier_count_from_range(module_weight, trange)
        thresholds[i] = threshold
        total_outliers += num_outliers
    return total_outliers, thresholds
```

[`any_precision/quantization/dense_and_sparse.py` · L74–L99](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L74-L99) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    # Find the trange by binary search
    low = 0
    high = 32  # this seems like an extra overkill upper bound but adjust if necessary
    thresholds = None
    logging.info(f"Begin trange search for outlier percent {outlier_percent}%")
    while low < high:
        mid = (low + high) / 2  # Note that this is a float as we are searching for a float threshold
        total_outliers, thresholds = _get_outlier_count_from_range(mid, sorted_flattened_weights)
        percent = total_outliers / total_params * 100
        logging.info(f"Search range: [{low:.5f}, {high:.4f}] Threshold: {mid:.5f}, Outlier ratio: {percent:.5f}%")
        if abs(percent - outlier_percent) < tolerance:
            logging.info(f"Found threshold: {mid:.5f}, Outlier ratio: {percent:.5f}%")
            break
        elif percent < outlier_percent:
            high = mid
        else:
            low = mid

    thresholds_by_module = [{} for _ in range(analyzer.num_layers)]
    idx = 0
    for layer_index in range(analyzer.num_layers):
        for module_name in analyzer.module_names:
            thresholds_by_module[layer_index][module_name] = thresholds[idx]
            idx += 1

    return thresholds_by_module
```

For each sorted, flattened, post-mask matrix of length $n$, take order statistics at zero-based offsets $\lfloor n/4\rfloor$ and $\lfloor3n/4\rfloor$. At common multiplier $t$ compute the larger absolute endpoint of the expanded quartile interval. Sum counts over all selected matrices and divide by their combined element count, including zeros. Both searches insert on the left, so the count is for $w<-T$ or $w\ge T$. Store each threshold in FP32.

Start at bounds 0 and 32. A count below the target moves the upper bound down to the midpoint. Otherwise raise the lower bound. Stop within a strict 0.0001 percentage points of 0.40%, or when the loop condition fails. There is no iteration cap or explicit check for a midpoint equal to an endpoint.

**Comparison — Release-only option with two failure modes.** A discrete count can miss the tolerance and the search can stall. Also, `np.sort` precedes the FP32 conversion. An isolated CPU check with PyTorch 2.8.0 and NumPy 1.26.4 rejected a BF16 tensor at this conversion. That check used a different PyTorch version from the release and establishes no run of this branch under its declared stack.

### 11. Extract threshold outliers and save the sparse values

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2 does not define how to combine outlier masks, handle equality or serialize removed weights.

**Code**

[`any_precision/quantization/dense_and_sparse.py` · L105–L120](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L105-L120) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    for l in tqdm(range(analyzer.num_layers), desc="Removing threshold outliers"):
        model_layer = analyzer.get_layer_weights(l)
        sparse_model_weights_by_layer = {}
        for module_name in analyzer.module_names:
            module_weight = model_layer[module_name]
            threshold = thresholds_by_module[l][module_name]
            dense_mask = torch.abs(module_weight) < threshold
            sparse_mask = ~dense_mask
            # Save the sparse weights
            sparse_model_weights_by_layer[module_name] = module_weight * sparse_mask
            # Zero out the outliers
            module_weight[sparse_mask] = 0

        sparse_model_weights.append(sparse_model_weights_by_layer)

    return sparse_model_weights
```

[`any_precision/quantization/dense_and_sparse.py` · L157–L166](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/dense_and_sparse.py#L157-L166) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    # Add the two sets of sparse weights
    sparse_model_weights = []
    for l in range(analyzer.num_layers):
        sparse_model_weights_by_layer = {}
        for module_name in analyzer.module_names:
            sparse_model_weights_by_layer[module_name] = (sparse_model_weights_1[l][module_name] +
                                                          sparse_model_weights_2[l][module_name]).to_sparse()
        sparse_model_weights.append(sparse_model_weights_by_layer)

    return sparse_model_weights
```

[`any_precision/quantization/main.py` · L121–L126](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L121-L126) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        sparse_path = f"{quantized_cache_path}/sparse"
        os.makedirs(sparse_path, exist_ok=True)
        for l in range(analyzer.num_layers):
            torch.save(sparse_model_weights[l], f"{sparse_path}/l{l}.pt")

        del sparse_model_weights
```

[`any_precision/quantization/main.py` · L135–L138](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L135-L138) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if overwrite_quantize and os.path.exists(quantized_cache_path):
        # if the user wants to recalculate the seed, delete the cached seed
        logging.info(f"Detected cached parent at {quantized_cache_path}. Will delete and recalculate.")
        shutil.rmtree(quantized_cache_path)
```

The second mask removes every finite value with $|w|\ge T$, including values exactly at $-T$ that were excluded from the search count. Save their values and zero them in place. Sum the two masked tensors, convert to sparse form and serialize a module dictionary per layer. A first-pass position is already zero during pass two, so its value is retained once.

**Comparison — Release-only option.** The sparse files are written before the overwrite check. With `overwrite_quantize` enabled, deleting the fit directory also deletes those newly written files. The CUDA packer rejects DNS. The separate dense export below describes how the sparse values are otherwise used.

## Fit and refine each row

### 12. Choose the layers to fit or resume

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.1, Fig. 2 steps 1–2 applies the construction to the model. The main body gives no layer checkpoint test or prefetch rule.

**Code**

[`any_precision/quantization/main.py` · L141–L150](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L141-L150) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    seed_and_upscale(
        analyzer=analyzer,
        gradients=model_gradients,
        output_folder=quantized_cache_path,
        seed_precision=seed_precision,
        parent_precision=parent_precision,
        cpu_count=cpu_count,
        random_state=random_state,
        group_count=group_count,
    )
```

[`any_precision/quantization/quantize.py` · L231–L242](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L231-L242) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _load_progress(parent_parameters_path, seed_precision, parent_precision, layer_count):
    # Check if the layer has already been processed
    todo_ran = []
    processed_ran = []
    for l in range(layer_count):
        if all([os.path.exists(f"{parent_parameters_path}/lut_{bit}/l{l}.pt")
                for bit in range(seed_precision, parent_precision + 1)]) and \
                os.path.exists(f"{parent_parameters_path}/weights/l{l}.pt"):
            processed_ran.append(l)
        else:
            todo_ran.append(l)
    return todo_ran, processed_ran
```

[`any_precision/quantization/quantize.py` · L257–L267](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L257-L267) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if cpu_count is None:
        cpu_count = os.cpu_count()
    # Determine IO and threading settings based on the number of cores
    if cpu_count >= 8:
        pipelined_io = True
        io_workers = 2 if cpu_count >= 64 else 1
        numba.set_num_threads(cpu_count - io_workers)
    else:
        pipelined_io = False
        io_workers = 0  # No separate IO workers needed for non-pipelined IO
        numba.set_num_threads(cpu_count)
```

[`any_precision/quantization/quantize.py` · L273–L274](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L273-L274) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    layers_to_process, completed_layers = _load_progress(output_folder, seed_precision, parent_precision,
                                                        analyzer.num_layers)
```

[`any_precision/quantization/quantize.py` · L280–L282](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L280-L282) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if not layers_to_process:
        logging.info("All layers have already been processed. Exiting...")
        return
```

[`any_precision/quantization/quantize.py` · L286–L309](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L286-L309) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    layer_loader = _get_layer_loader(analyzer, gradients)
    layer_saver = _get_saver(output_folder, seed_precision, parent_precision, analyzer.module_names)

    if pipelined_io:
        with ThreadPoolExecutor(max_workers=io_workers) as io_executor:
            for l in tqdm(layers_to_process, desc="Quantizing layers..."):
                if l == layers_to_process[0]:
                    future_load = io_executor.submit(layer_loader, l)

                gradient_layer, model_layer = future_load.result()

                if l != layers_to_process[-1]:
                    future_load = io_executor.submit(layer_loader, l + 1)

                luts_by_bit_by_module, parent_weights = _seed_and_upscale_layer(
                    gradient_layer,
                    model_layer,
                    seed_precision,
                    parent_precision,
                    group_count,
                    random_state=random_state,
                )

                io_executor.submit(layer_saver, luts_by_bit_by_module, parent_weights, l)
```

[`any_precision/quantization/quantize.py` · L311–L324](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L311-L324) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    else:
        for l in tqdm(layers_to_process, desc="Quantizing layers..."):
            gradient_layer, model_layer = layer_loader(l)

            luts_by_bit_by_module, parent_weights = _seed_and_upscale_layer(
                gradient_layer,
                model_layer,
                seed_precision,
                parent_precision,
                group_count,
                random_state=random_state
            )

            layer_saver(luts_by_bit_by_module, parent_weights, l)
```

A layer is complete if all width tables and its one label file exist. Missing any one schedules a full fit for that layer. Build the missing list in ascending order. With fewer than eight CPUs, load and save the listed layer directly. At eight or more CPUs the threaded path preloads the first missing layer and subsequently asks for the current integer layer plus one. It submits saves under the index from the missing list.

**Comparison — Unspecified resume behavior.** On a fresh contiguous run both paths select the same inputs. If only layers 0 and 2 are missing, the threaded path preloads layer 1 after layer 0 and saves the next fit as layer 2. This is a control-flow consequence. The presence check does not validate the file contents or the correspondence of layers.

### 13. Materialize the weights and sensitivities used by the fit

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.1, Fig. 2 starts with FP16 and §4.2 splits the original scalar samples of each cluster. The main body does not identify an intermediate BF16 conversion or a cache-dependent input dtype.

**Code**

[`any_precision/quantization/gradients.py` · L18–L21](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/gradients.py#L18-L21) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if save_path is not None and os.path.isfile(save_path):
        logging.info(f"Gradients already calculated and saved at {save_path}.")
        logging.info(f"Loading gradients...")
        return torch.load(save_path, weights_only=False)
```

[`any_precision/quantization/gradients.py` · L35–L38](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/gradients.py#L35-L38) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    analyzer.state_dict = {name: tensor.cpu() for name, tensor in analyzer.state_dict.items()}

    model = model.bfloat16()
    model.eval()
```

[`any_precision/analyzer/analyzer.py` · L107–L115](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L107-L115) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        if layer_idx in self._model_weights:
            return self._model_weights[layer_idx]
        layers = self.get_layers()
        layer_data = {}
        modules = self.get_modules(layers[layer_idx])
        for name, module in modules.items():
            layer_data[name] = module.weight.data.cpu()
        self._model_weights[layer_idx] = layer_data
        return layer_data
```

[`any_precision/quantization/quantize.py` · L190–L198](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L190-L198) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _get_layer_loader(analyzer, gradients):
    def layer_loader(l):
        # Convert from torch.bf16 to np.fp32 for numba processing
        # Only converts one layer at a time to avoid excessive memory usage
        gradient_layer = [gradients[l][name].float().numpy() for name in analyzer.module_names]
        model_layer = [analyzer.get_layer_weights(l)[name].float().numpy() for name in analyzer.module_names]
        return gradient_layer, model_layer

    return layer_loader
```

Gather tensors in `analyzer.module_names` order. Read live or already cached module weights on CPU, then convert both weights and accumulated sensitivities to FP32 NumPy arrays, one layer at a time. On a fresh string-loaded run, the samples have passed through FP16, BF16 and FP32. A gradient-cache hit with a recomputed fit can instead pass from FP16 straight to FP32. The preserved state dictionary supplies the untouched parameters at packing.

**Comparison — Difference from the simple FP16 diagram.** The second rounding on a fresh run can merge distinct samples. For example, FP16 values $1.001953125$ and $1.00390625$ both round to BF16 $1$ under nearest-even rounding. Upcasting afterward cannot separate them. A complete fit-cache hit bypasses this decision entirely.

### 14. Form contiguous groups and mask exact zeros

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Fig. 5 assumes channel-wise quantization with one row of $2^b$ centroids per output channel. §4.2 gives no grouping parameter or special case for a zero weight.

**Code**

[`any_precision/quantization/quantize.py` · L77–L78](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L77-L78) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
@numba.njit(parallel=True, cache=True)
def _seed_and_upscale_layer(layer_gradients, layer_modules, seed_bit, parent_bit, group_count, random_state=None):
```

[`any_precision/quantization/quantize.py` · L83–L113](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L83-L113) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    lut_by_bit_by_module = []
    parent_weights_by_modules = []

    n_cluster = 2 ** seed_bit

    for m_idx in range(len(layer_modules)):
        module_gradient = layer_gradients[m_idx]
        module_weight = layer_modules[m_idx]

        row_count = module_weight.shape[0]
        group_size = module_weight.shape[1] // group_count

        assert group_size * group_count == module_weight.shape[1], \
            f"Group count {group_count} does not divide the number of columns {module_weight.shape[1]}"

        parent_weights = np.empty((row_count, group_count, group_size), dtype=np.float32)

        lut_by_bit = []
        for bit in range(seed_bit, parent_bit + 1):
            lut_by_bit.append(np.empty((row_count, group_count, 2 ** bit), dtype=np.float32))

        for r_idx in numba.prange(module_weight.shape[0]):
            for g_idx in range(group_count):
                start_col_idx = g_idx * group_size
                end_col_idx = (g_idx + 1) * group_size

                weights_np = module_weight[r_idx, start_col_idx:end_col_idx]

                weight_mask = weights_np != 0
                sample_weight = module_gradient[r_idx, start_col_idx:end_col_idx]
                sample_weight = sample_weight * weight_mask
```

For each matrix require $G\mid K$. Each row $r$ has $G$ independent contiguous groups of length $D=K/G$, with group $g$ taking columns $[gD,(g+1)D)$. Allocate a floating label workspace $[N,G,D]$ and, for every width $b=s,\ldots,P$, a FP32 table $[N,G,2^b]$. Multiply the gradient statistic elementwise by the indicator of a nonzero weight. Keep every sample in the array, including masked positions.

**Comparison — Agreement at the default.** $G=1$ gives Fig. 5’s per-output-channel fit. A zero gets a label even with zero importance, so its decoded value need not be exactly zero. Multiple groups change the fitted partitions and are only supported before CUDA packing.

### 15. Sort once and construct interval statistics

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2 requires sensitivity-weighted clustering within each parent. The main body does not specify sorting, precision, sufficient statistics or a zero-mass fallback.

**Code**

[`any_precision/quantization/quantize.py` · L117–L139](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L117-L139) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
                # Use fp64 to avoid precision loss in prefix sum subtraction
                X = weights_np
                sorted_indices = np.argsort(X)

                sorted_X = X[sorted_indices]
                sorted_weights = sample_weight[sorted_indices]

                sorted_X_fp64 = sorted_X.astype(np.float64)
                sorted_weights_fp64 = sorted_weights.astype(np.float64)
                sorted_weights_prefix_sum = np.cumsum(sorted_weights_fp64)

                if sorted_weights_prefix_sum[-1] == 0:
                    # If the sum of the sample weights is zero, we act as if the sample weights are all 1
                    sorted_weights_prefix_sum = np.arange(1, len(sorted_weights_fp64) + 1, dtype=np.float64)
                    sorted_weighted_X_prefix_sum = np.cumsum(sorted_X_fp64)
                    sorted_weighted_X_squared_prefix_sum = np.cumsum(sorted_X_fp64 ** 2)
                else:
                    # Else we proceed with the normal prefix sum calculations
                    sorted_weighted_X_fp64 = sorted_X_fp64 * sorted_weights_fp64
                    sorted_weighted_X_squared_fp64 = sorted_weighted_X_fp64 * sorted_X_fp64

                    sorted_weighted_X_prefix_sum = np.cumsum(sorted_weighted_X_fp64)
                    sorted_weighted_X_squared_prefix_sum = np.cumsum(sorted_weighted_X_squared_fp64)
```

In each group, let $\pi$ be the ascending weight permutation. Apply it to both weights $x$ and masked importances $a$. Keep the sorted samples in FP32 for the solver and form inclusive FP64 prefixes

$$
A_i=\sum_{k\le i}a_k,\qquad B_i=\sum_{k\le i}a_kx_k,\qquad E_i=\sum_{k\le i}(a_kx_k)x_k.
$$

The third product uses the already weighted value. If total mass is exactly zero, replace all three prefixes with those for unit weights, including samples at zero. This fallback applies to the entire group once. It does not run separately on each descendant. The sort supplies no explicit stable tie policy.

**Comparison — Release choice.** The same sorted order and prefixes for mass and weighted value serve every width. Only the seed call needs the squared-value prefix. Prefix subtraction uses FP64 even though the solver receives FP32 sample coordinates. Group-wide zero mass is handled locally in the caller. A nonempty zero-mass child is left to the external solver.

### 16. Fit the seed partition

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.1, Fig. 2 step 1 and §4.2, text preceding Fig. 3. Build the lowest-width model by sensitivity-weighted scalar clustering with SqueezeLLM as the backbone. A cluster reconstructs all its members at its centroid. The paper gives no seed initialization or numbered objective.

**Code**

[`any_precision/quantization/quantize.py` · L86](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L86) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    n_cluster = 2 ** seed_bit
```

[`any_precision/quantization/quantize.py` · L145–L157](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L145-L157) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
                centroids, cluster_borders = flash1dkmeans.numba_kmeans_1d_k_cluster(
                    sorted_X=sorted_X,
                    n_clusters=n_cluster,
                    max_iter=50,
                    weights_prefix_sum=sorted_weights_prefix_sum,
                    weighted_X_prefix_sum=sorted_weighted_X_prefix_sum,
                    weighted_X_squared_prefix_sum=sorted_weighted_X_squared_prefix_sum,
                    start_idx=0,
                    stop_idx=len(sorted_X),
                    random_state=random_state,
                )

                centroids = centroids.astype(np.float32)
```

[`requirements.txt` · L1–L7](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/requirements.txt#L1-L7) · `372c732ce326f74edd542c99d5a646c797ae7580`

```text
numpy~=1.26.4
torch~=2.2.2
transformers~=4.39.3
tqdm~=4.66.2
numba~=0.60.0
datasets~=2.17.0
accelerate~=0.29.2
```

[`requirements.txt` · L14](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/requirements.txt#L14) · `372c732ce326f74edd542c99d5a646c797ae7580`

```text
flash1dkmeans>=0.2.6
```

The weighted K-means criterion implied by the description is

$$
\min_{c,z}\sum_{j=0}^{D-1} a_j(x_j-c_{z_j})^2,\qquad 0\le z_j<2^s.
$$

For a sorted interval $[l,h)$, subtract the prefix at $l-1$ from that at $h-1$, taking the missing prefix at $-1$ as zero. Denote these differences by $A,B,E$. For positive $A$, the minimizing centroid is $B/A$ and its interval error is $E-B^2/A$. These identities explain the arguments to the solver. They do not determine the solver’s search trajectory.

Call `numba_kmeans_1d_k_cluster` on the full sorted group with all three prefixes, $2^s$ centers, an iteration cap of 50 and the same supplied `random_state` argument for each group. The output consists of ordered centers and $2^s+1$ interval borders. Cast the centers to FP32 before refinement.

**Comparison — Agreement on the fit, external solver gap.** The release calls `flash1dkmeans` and specifies only a lower version bound. It does not vendor the implementation. Exact initialization draws, convergence checks, tie handling, empty-cell policy and returned seed borders cannot be derived solely from this checkout. The call above specifies how to use the dependency. An independent minimizer can give a different seed.

### 17. Advance the tree by one level at a time

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.1, Fig. 2 step 2 specifies $n_{i+1}=n_i+1$. Each new code retains the previous code and appends one bit. §4.2, Fig. 3 gives new centroids to the children.

**Code**

[`any_precision/quantization/quantize.py` · L162–L165](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L162-L165) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
                lut_per_bit, parent_cluster_borders = _upscale_group(
                    centroids, cluster_borders, sorted_X,
                    sorted_weighted_X_prefix_sum, sorted_weights_prefix_sum,
                    seed_bit, parent_bit)
```

[`any_precision/quantization/quantize.py` · L11–L28](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L11-L28) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
@numba.njit(cache=True)
def _upscale_group(orig_centroids,
                   orig_cluster_borders, weights,
                   weighted_X_prefix_sum, sample_weight_prefix_sum,
                   seed_bit, parent_bit):
    """WARNING: labels, weights and sample_weight should be sorted by weights in ascending order"""
    luts_by_bit = [orig_centroids]

    cluster_borders = orig_cluster_borders

    # Run the upscale
    for i in range(seed_bit, parent_bit):
        centroids, cluster_borders = _increment_group(luts_by_bit[-1], cluster_borders, weights,
                                                      weighted_X_prefix_sum,
                                                      sample_weight_prefix_sum, i)
        luts_by_bit.append(centroids)

    return luts_by_bit, cluster_borders
```

[`any_precision/quantization/quantize.py` · L36–L45](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L36-L45) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    new_centroids = np.empty(2 ** (seed_bit + 1), dtype=np.float32)
    new_cluster_borders = np.empty(2 ** (seed_bit + 1) + 1, dtype=np.int32)

    assert len(orig_centroids) == 2 ** seed_bit, "The number of centroids should be 2^seed_bit"
    assert len(cluster_borders) == 2 ** seed_bit + 1, \
        "The number of cluster start indices should be 2^seed_bit + 1"

    for c in range(2 ** seed_bit):
        start_idx = cluster_borders[c]
        stop_idx = cluster_borders[c + 1]
```

Start the table list with the FP32 seed centers. For $b=s,\ldots,P-1$, pass the previous level’s centers and borders, the same sorted samples and the two first-order prefix arrays into the increment function. Allocate $2^{b+1}$ FP32 centers and $2^{b+1}+1$ signed 32-bit borders. Read each interval from the preceding level. Retain every centroid table, passing only the latest borders on to the next iteration.

**Comparison — Agreement.** Inheritance applies to label bits. Finer centers can move independently of the old reconstruction value. Neither rounding the samples to the seed centroids nor refitting the whole row at the new width implements this recurrence.

### 18. Split every nonempty interval and preserve empty codes

**Main body** · [p. 4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=4) · §4.2, Fig. 3. Apply weighted two-means separately to each old cluster. In the figure, `01` contains $w_1,w_3,w_4$. Child `010` contains $w_3,w_4$ and `011` contains $w_1$. Apply the same rule to `00`, `10` and `11`. The main body gives no empty-parent rule.

**Code**

[`any_precision/quantization/quantize.py` · L43–L74](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L43-L74) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    for c in range(2 ** seed_bit):
        start_idx = cluster_borders[c]
        stop_idx = cluster_borders[c + 1]

        if start_idx == stop_idx:
            # These are empty clusters, but we still need to save the centroids
            new_centroids[c * 2] = orig_centroids[c]
            new_centroids[c * 2 + 1] = orig_centroids[c]
            # new_cluster_borders still needs to be set
            new_cluster_borders[c * 2] = start_idx
            new_cluster_borders[c * 2 + 1] = start_idx
            continue

        cluster_centers, local_cluster_borders = flash1dkmeans.numba_kmeans_1d_two_cluster(
            sorted_X=weights,
            weights_prefix_sum=sample_weight_prefix_sum,
            weighted_X_prefix_sum=weighted_X_prefix_sum,
            start_idx=start_idx,
            stop_idx=stop_idx
        )

        # local_cluster_borders is [start_idx, division_point, stop_idx]

        # save the new centroids and labels
        new_centroids[c * 2] = cluster_centers[0]
        new_centroids[c * 2 + 1] = cluster_centers[1]
        new_cluster_borders[c * 2] = start_idx
        new_cluster_borders[c * 2 + 1] = local_cluster_borders[1]

    new_cluster_borders[-1] = cluster_borders[-1]  # the final border must be set manually

    return new_centroids, new_cluster_borders
```

For a parent $c$ with borders $l,h$, an empty interval gets two copies of its previous center and two starts at $l$. Otherwise call the two-cluster solver on $[l,h)$ with the sorted samples and the $A$ and $B$ prefixes. Its middle border $m$ is an absolute index. Child $2c$ gets the first center and $[l,m)$, child $2c+1$ gets the second and $[m,h)$. The next parent supplies the right endpoint, with the last endpoint copied explicitly. The two-cluster call receives no squared-value prefix, seed or iteration cap from the caller.

**Comparison — Agreement with an explicit empty case.** No child can cross an earlier boundary. Every nonempty interval, even a singleton or an interval of zero total importance, enters the external solver. The commit leaves its division point and degenerate-case rules unresolved.

### 19. Recover original column order and serialize the hierarchy

**Main body** · [p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=3) · §3.3, Fig. 1 and §4.1, Fig. 2 require one parent index per scalar and separate quantization parameters at each width. The main body gives no file format or inverse permutation.

**Code**

[`any_precision/quantization/quantize.py` · L169–L187](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L169-L187) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
                # Save the LUTs
                for k, bit in enumerate(range(seed_bit, parent_bit + 1)):
                    lut_by_bit[k][r_idx][g_idx] = lut_per_bit[k]

                # Convert cluster_borders back to labels
                labels = np.empty(group_size, dtype=np.uint8)
                for i in range(2 ** parent_bit):
                    labels[parent_cluster_borders[i]:parent_cluster_borders[i + 1]] = i

                # Unsort the labels
                labels = labels[np.argsort(sorted_indices)]

                # Save the parent weights
                parent_weights[r_idx][g_idx] = labels

        parent_weights_by_modules.append(parent_weights)
        lut_by_bit_by_module.append(lut_by_bit)

    return lut_by_bit_by_module, parent_weights_by_modules
```

[`any_precision/quantization/quantize.py` · L201–L218](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/quantize.py#L201-L218) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _save_results(parent_parameters_path, seed_precision, parent_precision, module_names,
                  luts_by_bit_by_module, parent_weights, l):
    # Note that it is important to cast the luts to fp16 before saving them,
    # as we previously cast them to fp32 to use with numba
    for i, bit in enumerate(range(seed_precision, parent_precision + 1)):
        output_lut_file_name = f"{parent_parameters_path}/lut_{bit}/l{l}.pt"
        os.makedirs(os.path.dirname(output_lut_file_name), exist_ok=True)
        lut_dict = {}
        for j in range(len(module_names)):
            lut_dict[module_names[j]] = luts_by_bit_by_module[j][i].astype(np.float16)
        torch.save(lut_dict, output_lut_file_name)

    parent_weight_dict = {module_names[j]: parent_weights[j].astype(np.uint8)
                          for j in range(len(module_names))}

    output_weights_layer_file_name = f"{parent_parameters_path}/weights/l{l}.pt"
    os.makedirs(os.path.dirname(output_weights_layer_file_name), exist_ok=True)
    torch.save(parent_weight_dict, output_weights_layer_file_name)
```

[`any_precision/quantization/main.py` · L152–L156](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L152-L156) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if mode == 'quantize':
        return

    del model_gradients  # free up memory
    analyzer.drop_original_weights()  # drop the original weights to save memory
```

Convert each finest sorted interval into a constant uint8 label. If $\pi$ mapped sorted positions to input positions, indexing by $\operatorname{argsort}(\pi)$ restores input order. Store the labels through the FP32 workspace and finally cast to uint8. For each layer, write module dictionaries of FP16 arrays under `lut_b/l{layer}.pt` and one dictionary of uint8 labels under `weights/l{layer}.pt`. The centroids are rounded to FP16 only at serialization. No coarser assignment or border array is saved.

As an arithmetic check, suppose seed `101` contains $1/2,3/4,3/2$ with masses $1,3,2$. Its weighted mean is $23/24$. A split after $3/4$ assigns `1010` the mean $11/16$ and `1011` the mean $3/2$. For the last weight, shifting `1011` right by one gives `101` and selects the FP16 rounding of $23/24$ from the three-bit table. This example assumes the split and makes no claim about a solver run.

**Comparison — Agreement.** Induction on $z_{b+1}=2z_b+\delta$, $\delta\in\{0,1\}$, gives $z_b=Z\mathbin{\gg}(P-b)$. The one-byte label workspace limits lossless representation to at most eight bits. Mode `quantize` returns here, before removal of the original selected parameters.

## Pack the checkpoint

### 20. Remove replaced weights and decide whether to pack

**Main body** · [p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=3) · §3.3, Fig. 1 stores the parent labels and the parameters needed to decode them. §5.2, Fig. 5 assumes one centroid table per width and matrix. No skip, sparse-format or overwrite behavior is specified.

**Code**

[`any_precision/analyzer/analyzer.py` · L126–L136](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L126-L136) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def drop_original_weights(self):
        weight_key_prefixes = [f'{self.model_name}.{self.layers_name}.{i}' for i in range(self.num_layers)]
        weight_key_postfix = 'weight'
        for prefix in weight_key_prefixes:
            for module_name in self.module_names:
                key = f"{prefix}.{module_name}.{weight_key_postfix}"
                self.state_dict.pop(key)

        self.model = None
        self._model_weights.clear()
        self.dropped_original_weights = True
```

[`any_precision/quantization/main.py` · L163–L183](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L163-L183) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    # check for non-empty directory
    if os.path.exists(model_output_path) and os.path.isdir(model_output_path) and os.listdir(model_output_path):
        if overwrite_pack:
            logging.info(f"Model output path {model_output_path} already exists and is not empty. Will delete and "
                         f"re-pack.")
            shutil.rmtree(model_output_path)
        else:
            # if the user doesn't want to overwrite the pack, but the directory is not empty, skip packing
            logging.info(f"Model output path {model_output_path} already exists and is not empty. Will skip packing.")
            return

    pack(
        analyzer=analyzer,
        lut_path=quantized_cache_path,
        output_model_path=model_output_path,
        seed_precision=seed_precision,
        parent_precision=parent_precision,
        cpu_count=cpu_count,
        group_count=group_count,
        dns=dns,
    )
```

[`any_precision/quantization/pack.py` · L128–L132](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L128-L132) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if group_count != 1:
        raise NotImplementedError("Group counts other than 1 are not supported yet for packing")

    if dns:
        raise NotImplementedError("D&S packing is not supported yet")
```

For `mode='pack'`, remove only the selected keys ending in `.weight` from the analyzer’s original state. Discard the live model and cached fit tensors. If the output directory already contains anything, return unless overwrite is enabled. Overwrite removes that directory before the pack call. When reached, the packer requires $G=1$ and `dns=False`.

**Comparison — Agreement on retained state.** Original biases and all unselected parameters survive. The existence test precedes the format checks. Reusing a nonempty directory can skip packing even when a new fit exists, and the packed path does not distinguish DNS.

### 21. Extract one bitmap per significance position

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.1, Fig. 4(b) groups equal-significance bits into vectors. §5.2, Fig. 5 selects the four high planes, physical bits 7 through 4, for a four-bit request from an eight-bit parent.

**Code**

[`any_precision/quantization/pack.py` · L79–L99](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L79-L99) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def _process_layer_data(args):
    layer_idx, lut_path, model_name, layers_name, module_names, parent_precision, seed_precision = args
    layer_data = {}

    weightpath = os.path.join(lut_path, 'weights', f'l{layer_idx}.pt')
    layer_weights = torch.load(weightpath, weights_only=False)

    for i, name in enumerate(module_names):
        N, group_count, group_size = layer_weights[name].shape
        K = group_count * group_size

        qweight_flattened = layer_weights[name].flatten()
        bitarray = np.empty((parent_precision, len(qweight_flattened) // 8), dtype=np.uint8)
        mask = 1 << (parent_precision - 1)  # MSB first
        for bit in range(parent_precision):
            curbitpack = np.packbits((qweight_flattened & mask).astype(bool))
            bitarray[bit] = curbitpack
            mask >>= 1

        bitarray = bitarray.reshape((parent_precision, N, K // 8))
        weighttensor = _permute_bitmaps_int32(bitarray)
```

Flatten each $[N,1,K]$ uint8 label tensor in row-major order. For plane $p=0,\ldots,P-1$ use mask $2^{P-1-p}$, convert nonzero intersections to booleans and pack successive groups of eight with the first bit in the high position. Reshape to $[P,N,K/8]$. For a parent narrower than eight bits the first mask uses its own highest significant bit.

**Comparison — Agreement.** Array plane 0 is the most significant plane. Thus reading planes $[0,b)$ implements the figure’s prefix even though the physical significance numbers run downward.

### 22. Permute bytes within full and partial warps

**Main body** · [p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=6) · §5.3, Fig. 7(b) permutes weight bytes offline. For a full warp, lane 0 owns columns 0–7, 256–263, 512–519 and 768–775. Each lane advances the start by eight columns. The main body does not prescribe the tail layout or native integer reinterpretation.

**Code**

[`any_precision/quantization/pack.py` · L9–L18](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L9-L18) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
_bytes_per_thread = 4


@numba.njit(cache=True)
def _permute_bitmaps(bitmaps):
    _, _, total_bytes = bitmaps.shape
    assert total_bytes % 4 == 0, "Number of bytes must be a multiple of 4"

    threads_per_warp = 32
    bytes_per_warp = threads_per_warp * _bytes_per_thread
```

[`any_precision/quantization/pack.py` · L21–L48](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L21-L48) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    full_warps_bytes = (total_bytes // bytes_per_warp) * bytes_per_warp
    remaining_bytes_start_idx = full_warps_bytes

    # Create an array of byte indices for full warps
    full_warp_byte_indices = np.arange(full_warps_bytes)
    # Calculate new indices for full warp bytes
    new_full_warp_byte_indices = _calculate_new_indices(full_warp_byte_indices, threads_per_warp)

    remaining_bytes = total_bytes - full_warps_bytes
    # Handle remaining bytes
    if remaining_bytes:
        remaining_byte_indices = np.arange(remaining_bytes)
        # Adjust the calculation for remaining bytes, which might not fill a complete warp
        adjusted_threads_per_warp = remaining_byte_indices.size // _bytes_per_thread
        new_remaining_byte_indices = _calculate_new_indices(remaining_byte_indices,
                                                            adjusted_threads_per_warp,
                                                            offset=remaining_bytes_start_idx)

        # Combine indices - the choice to not use np.concatenate is for numba compatibility
        new_byte_indices = np.empty(total_bytes, dtype=np.int64)
        new_byte_indices[:full_warps_bytes] = new_full_warp_byte_indices
        new_byte_indices[full_warps_bytes:] = new_remaining_byte_indices
    else:
        new_byte_indices = new_full_warp_byte_indices

    permuted_bitmaps = bitmaps[:, :, np.argsort(new_byte_indices)]

    return permuted_bitmaps
```

[`any_precision/quantization/pack.py` · L56–L68](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L56-L68) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    bytes_per_warp = threads_per_warp * _bytes_per_thread

    warp_idx, byte_offsets_within_warp = np.divmod(byte_indices, bytes_per_warp)

    warp_offsets = warp_idx * bytes_per_warp
    thread_indices = byte_indices % threads_per_warp

    # Change endianness within each thread and calculate new byte positions
    byte_offsets_within_thread = byte_offsets_within_warp // threads_per_warp
    byte_offsets_within_thread ^= 3  # Change endianness
    new_byte_indices = warp_offsets + thread_indices * _bytes_per_thread + byte_offsets_within_thread + offset

    return new_byte_indices
```

[`any_precision/quantization/pack.py` · L71–L76](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L71-L76) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
@numba.njit(cache=True)
def _permute_bitmaps_int32(bitmaps):
    """Return a permuted version of the input bitmaps, reshaped to int32."""
    w_bits, N, total_bytes = bitmaps.shape
    bitmaps = _permute_bitmaps(bitmaps)
    return bitmaps.reshape(-1, 4).view(np.int32).reshape(w_bits, N, total_bytes // 4)
```

Require $32\mid K$. Work separately in each plane and row. For tile $i$ starting at column $1024i$, let $T=\min(32,(K-1024i)/32)$ and byte base $B=128i$. Lane $t<T$ has four eight-column stripes $j=0,1,2,3$. The map sends source byte $B+jT+t$ to destination $B+4t+(j\mathbin{\mathrm{xor}}3)$. The argsort turns this source-to-destination map into a gather. Reinterpret each four consecutive bytes as one native int32 word.

Equivalently, on little-endian hardware, for $a=0,\ldots,7$ and $k=1024i+8(jT+t)+a$,

$$
\operatorname{bit}_{31-8j-a}\!\left(Q[p,r,32i+t]\right)
=\operatorname{bit}_{P-1-p}(Z_{rk}).
$$

Bit 0 is the low bit. The packed array $Q$ has shape $[P,N,K/32]$. The signed storage type carries a raw bit pattern. CUDA reads the same word as unsigned.

**Comparison — Agreement.** With $T=32$, successive stripes are 256 columns apart. A partial tile uses $8T$ instead. The byte reversal makes the earliest stripe the high byte of the word on the release’s little-endian target. Omitting it reverses the association with activation stripes. In a NumPy-only translation without Numba, a 32-column test needed a contiguous copy before the int32 view. The JIT-compiled layout for that edge case remains untested.

### 23. Attach the tables and write the deployable state

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Fig. 5 stores $N$ rows of $2^b$ centroid values per supported width alongside the planes. §5.2, Fig. 6 step 4 reads FP16 values. The main body does not specify checkpoint keys or loader metadata.

**Code**

[`any_precision/quantization/pack.py` · L101–L114](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L101-L114) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        param_name = f'{model_name}.{layers_name}.{layer_idx}.{name}'
        layer_data[param_name + '.qweight'] = weighttensor

        for bit in range(seed_precision, parent_precision + 1):
            layer_lut_path = os.path.join(lut_path, f'lut_{bit}', f'l{layer_idx}.pt')
            layer_lut = torch.load(layer_lut_path, weights_only=False)

            curLUT = np.empty((N, 2 ** bit), dtype=np.float16)
            for r_idx in range(N):
                curLUT[r_idx] = layer_lut[name][r_idx][0]  # the 0 here assumes group_count == 1

            layer_data[param_name + '.lut' + str(bit)] = curLUT

    return layer_idx, layer_data
```

[`any_precision/analyzer/analyzer.py` · L70–L76](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/analyzer/analyzer.py#L70-L76) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def get_arch_config(self):
        quant_config = {
            "module_names": self.module_names,
            "model_name": self.model_name,
            "layers_name": self.layers_name,
        }
        return quant_config
```

[`any_precision/quantization/pack.py` · L144–L177](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/pack.py#L144-L177) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    tokenizer = analyzer.tokenizer

    num_layers = analyzer.num_layers

    model_name = analyzer.model_name
    layers_name = analyzer.layers_name
    module_names = analyzer.module_names
    config = analyzer.config  # original model config
    arch_config = analyzer.get_arch_config()

    state_dict = analyzer.state_dict

    args_list = [(layer_idx, lut_path, model_name, layers_name, module_names, parent_precision, seed_precision) for
                 layer_idx in range(num_layers)]

    with Pool(cpu_count) as pool:
        for layer_idx, layer_data in tqdm(pool.imap(_process_layer_data, args_list), total=num_layers, desc="Packing"):
            for key, value in layer_data.items():
                state_dict[key] = torch.from_numpy(value)  # Update with modified weights

    # add new config parameters
    anyprec_configs = {
        'seed_precision': seed_precision,
        'parent_precision': parent_precision,
        'group_count': group_count,
        'arch_config': arch_config
    }
    config.anyprec = anyprec_configs

    logging.info(f"Writing model to disk...")
    os.makedirs(output_model_path, exist_ok=True)
    torch.save(state_dict, os.path.join(output_model_path, 'pytorch_model.bin'))
    tokenizer.save_pretrained(output_model_path)
    config.save_pretrained(output_model_path)
```

Under each fully qualified module prefix write `.qweight` and `.lut{b}`. For each lookup table (LUT), drop the one-element group axis by copying group 0 into an $[N,2^b]$ FP16 table. Insert tensors into the surviving original state. Save `pytorch_model.bin`, the tokenizer and the config with `anyprec` containing the endpoint widths, group count and architecture paths. The checkpoint includes all intermediate tables, even for a later nonconsecutive subset of widths.

**Comparison — Agreement.** The packed state has one set of labels shared by all precisions. For a matrix the payload is $PNK/8+2N\sum_{b=s}^P2^b$ bytes before any bias, unrelated parameters or file overhead. The paired lookup tables used in some kernels are constructed at runtime.

## Reload and select a width

### 24. Resolve the inference entry point and requested widths

**Main body** · [p. 9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=9) · §3.3, Fig. 1 and §5.2, Fig. 5 allow a subset of widths to be served. §6.3, Fig. 12 names a TensorRT-LLM integration. The main body does not specify a Python wrapper, a default width or a loading sequence.

**Code**

[`demo.py` · L18–L20](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L18-L20) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
if __name__ == '__main__':
    model_path = './cache/packed/anyprec-(Llama-2-7b-chat-hf)-w8_orig3-gc1-c4_s100_blk512'
    original_model_path = 'meta-llama/Llama-2-7b-chat-hf'
```

[`demo.py` · L23–L38](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L23-L38) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    do_fp16 = True
    if args.precisions is not None:
        precisions = args.precisions
        if 16 in precisions:
            precisions.remove(16)
        else:
            do_fp16 = False
    else:
        precisions = None  # Benchmark all available precisions

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    streamer = TextStreamer(tokenizer)

    model = AnyPrecisionForCausalLM.from_quantized(model_path, precisions=precisions)
    model = model.eval().cuda()
```

[`demo.py` · L86](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L86) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if do_fp16:
```

[`demo.py` · L89](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L89) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        model = AutoModelForCausalLM.from_pretrained(original_model_path, torch_dtype=torch.float16).eval().cuda()
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L113–L139](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L113-L139) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    @staticmethod
    def _load_config(
            model_path,
            trust_remote_code=True,
    ):
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        return config

    @classmethod
    def from_quantized(
            cls,
            quant_model_path,
            trust_remote_code=True,
            fuse_layers=False,
            precisions=None
    ):
        config = cls._load_config(quant_model_path, trust_remote_code)

        ap_model = cls(
            model_path=quant_model_path,
            precisions=precisions,
            config=config,
            fuse_layers=fuse_layers,
            trust_remote_code=trust_remote_code,
        )

        return ap_model
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L29–L37](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L29-L37) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def __init__(
            self,
            model_path,
            config,
            precisions=None,
            torch_dtype=torch.float16,
            fuse_layers=False,
            trust_remote_code=True,
    ):
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L40–L62](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L40-L62) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        self.config = config

        self.supported_bits = list(range(self.config.anyprec['seed_precision'],
                                         self.config.anyprec['parent_precision'] + 1))
        if precisions is None:
            self.precisions = self.supported_bits
        else:
            assert len(precisions) == len(set(precisions)), "Precisions must be unique"
            assert all(bit in self.supported_bits for bit in precisions), \
                f"Supported bits {precisions} must be a subset of model supported bits {self.supported_bits}"
            self.precisions = precisions

        self.precision = max(self.precisions)

        with init_empty_weights():
            self.model = AutoModelForCausalLM.from_config(
                config=config,
                torch_dtype=torch_dtype,
                trust_remote_code=trust_remote_code,
                # attn_implementation="flash_attention_2",
            )

        self.analyzer = get_analyzer(self.model)
```

The demo opens the path produced by the example, loads the saved tokenizer and requests all widths by default. A requested 16 is removed from the quantized selection and denotes the original-model branch. The wrapper reads the saved configuration, enumerates $s$ through $P$, requires a unique subset if supplied and starts at its maximum. Therefore the selected quantized list must be nonempty. It constructs an empty Transformers model using FP16 by default and resolves the embedded architecture.

**Comparison — Different integration, same width semantics.** The released demo uses Transformers, Accelerate and a custom PyTorch extension. This commit supplies no TensorRT-LLM integration to compare with §6.3. Selecting only 16 in the demo leaves an empty list for `max`.

### 25. Replace the selected projections and register buffers

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Fig. 5 associates a projection with bitplanes and channel-wise centroid tables. The main body does not define the module replacement or buffer registration API.

**Code**

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L64–L68](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L64-L68) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        self.ap_linears = []
        # Replace to AnyPrecisionLinear layers
        self._load_quantized_modules()

        self.tie_weights()
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L141–L159](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L141-L159) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def _load_quantized_modules(self):
        # Get blocks of model
        layers = self.analyzer.get_layers()

        for layer in tqdm(layers, desc="Loading AP Layers"):
            # Get every linear layer in a block
            named_linears = self.analyzer.get_modules(layer)

            # Replace nn.Linear with AnyPrecisionLinear
            for name, module in named_linears.items():
                wqlinear = AnyPrecisionLinear(
                    module.in_features, module.out_features,
                    self.supported_bits,
                    bias=module.bias is not None,
                    precisions=self.precisions,
                    device=module.weight.device,
                )
                self.ap_linears.append(wqlinear)
                replace_module_by_name(layer, name, wqlinear)
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L20–L25](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L20-L25) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def replace_module_by_name(layer, module_name, new_module):
    levels = module_name.split('.')
    module = layer
    for level in levels[:-1]:
        module = getattr(module, level) if not level.isdigit() else module[int(level)]
    setattr(module, levels[-1], new_module)
```

[`any_precision/modules/AnyPrecisionLinear.py` · L4–L7](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionLinear.py#L4-L7) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
try:
    from any_precision_ext import matmul_kbit, dequant_kbit
except:
    matmul_kbit, dequant_kbit = None, None
```

[`any_precision/modules/AnyPrecisionLinear.py` · L14–L46](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionLinear.py#L14-L46) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        if dequant_kbit is None or matmul_kbit is None:
            raise ModuleNotFoundError('Please install any precision CUDA kernel extension from modules/kernels.')
        if precisions is None:
            precisions = supported_bits
        if not isinstance(precisions, list):
            raise RuntimeError('supported_bits must be a list of integers.')
        if dtype is not None and dtype != torch.float16:
            raise RuntimeError('Only float16 is supported for now.')

        self.in_features = in_features
        self.out_features = out_features
        self.precisions = precisions
        self.precision = max(self.precisions)
        self.supported_bits = supported_bits

        self.register_buffer(
            'qweight',
            torch.empty((max(supported_bits), out_features, in_features // 32), dtype=torch.int32, device=device)
        )

        for bit in supported_bits:
            self.register_buffer(
                f'lut{bit}',
                torch.empty((out_features, 2 ** bit), dtype=dtype, device=device)
            )

        if bias:
            self.register_buffer(
                "bias",
                torch.empty((out_features,), dtype=dtype, device=device)
            )
        else:
            self.bias = None
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L176–L178](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L176-L178) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def tie_weights(self):
        if hasattr(self.model, "tie_weights"):
            self.model.tie_weights()
```

Walk every block using the stored paths and replace only its named linear modules. Preserve input and output feature counts and whether the original has a bias. Register int32 planes sized for the full supported parent, one table for every supported bit-width and a bias buffer only when required. The constructor receives the source parameter’s device. The wrapper does not pass `dtype` to this constructor, so the initial floating allocations use `dtype=None`. The checkpoint loader below requests FP16. Tie weights through the underlying model when supported.

**Comparison — Agreement in representation.** Both CUDA entry points must import for the quantized linear class to initialize. The constructor accepts a list of requested widths, but initially creates buffers for the full range.

### 26. Load on CPU, drop unused tables and move to CUDA

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Fig. 5 depicts a nonconsecutive supported set such as 3, 4 and 8 bits. The main body does not prescribe how a larger checkpoint becomes that resident set.

**Code**

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L70–L86](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L70-L86) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        device_map = {key: 'cpu' for key in self.model.state_dict().keys()}

        # loads the weights into modules and distributes
        # across available devices automatically
        load_checkpoint_and_dispatch(
            self.model,
            checkpoint=model_path,
            device_map=device_map,
            no_split_module_classes=[self.layer_type],
            dtype=torch_dtype,
        )

        # Dispath to devices
        if fuse_layers:
            self.fuse_layers()

        self.prune_precisions()
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L180–L184](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L180-L184) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def get_model_layers(self):
        module = self.model
        for attrib_name in self.config.anyprec['arch_config']['model_name'].split('.'):
            module = getattr(module, attrib_name)
        return getattr(module, self.config.anyprec['arch_config']['layers_name'])
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L192–L198](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L192-L198) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    @property
    def layer_type(self):
        for layer in self.get_model_layers():
            layer_class_name = layer.__class__.__name__
            if layer_class_name.endswith("DecoderLayer"):
                return layer_class_name
        return None
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L164–L169](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L164-L169) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def prune_precisions(self):
        for ap_linear in self.ap_linears:
            ap_linear.prune_precisions()

        torch.cuda.empty_cache()
        gc.collect()
```

[`any_precision/modules/AnyPrecisionLinear.py` · L48–L52](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionLinear.py#L48-L52) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def prune_precisions(self):
        self.qweight = self.qweight[:max(self.precisions)]
        for bit in self.supported_bits:
            if bit not in self.precisions:
                delattr(self, f'lut{bit}')
```

[`demo.py` · L37–L38](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L37-L38) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    model = AnyPrecisionForCausalLM.from_quantized(model_path, precisions=precisions)
    model = model.eval().cuda()
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L186–L190](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L186-L190) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def fuse_layers(self):
        if 'fuse_target_layers' not in self.model_config:
            raise NotImplementedError("This model does not support layer fusion")
        # TODO implement layer fusion
        pass
```

Map every state key to CPU during checkpoint loading. The no-split class is the first layer class whose name ends in `DecoderLayer`, or `None` if no class matches. With the default `fuse_layers=False`, skip the incomplete fusion hook. In each linear, keep the prefix of `qweight` through the maximum requested bit and delete the unwanted LUT attributes. The slice is a view, so slicing alone does not guarantee immediate release of the original storage. The demo then sets evaluation mode and moves the result to CUDA.

**Comparison — Agreement with an implementation detail.** A request for widths 3 and 6 retains six planes and tables 3 and 6. The absent four- and five-bit tables cannot be selected, even though their index bits are present. Layer fusion is unfinished in this release.

### 27. Set a persistent width or temporarily override it

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Fig. 5 selects one bit-width for an operation. The main body gives no rules for the lifetime of the selection across forward calls or generation.

**Code**

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L171–L174](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L171-L174) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def set_precision(self, precision):
        for ap_linear in self.ap_linears:
            ap_linear.set_precision(precision)
        self.precision = precision
```

[`any_precision/modules/AnyPrecisionLinear.py` · L71–L75](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionLinear.py#L71-L75) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def set_precision(self, precision):
        if precision not in self.precisions:
            raise RuntimeError(f"{self.precisions}-bit precisions are supported but {precision}-bit was specified.")

        self.precision = precision
```

[`any_precision/modules/AnyPrecisionForCausalLM.py` · L88–L111](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionForCausalLM.py#L88-L111) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def forward(self, *args, **kwargs):
        prev_precision = self.precision
        if 'precision' in kwargs:
            precision = kwargs.pop('precision')
            self.set_precision(precision)

        results = self.model.forward(*args, **kwargs)

        self.set_precision(prev_precision)
        return results

    def generate(self, *args, **kwargs):
        if 'precision' in kwargs:
            prev_precision = self.precision
            precision = kwargs.pop('precision')
            self.set_precision(precision)
        else:
            prev_precision = self.precision

        with torch.inference_mode():
            results = self.model.generate(*args, **kwargs)

        self.set_precision(prev_precision)
        return results
```

[`demo.py` · L54–L55](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L54-L55) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    input_context = input("Prompt/Context: ")
    input_ids = tokenizer.encode(input_context, return_tensors="pt").cuda()
```

[`demo.py` · L59](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L59) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    for precision in model.precisions:
```

[`demo.py` · L63–L69](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/demo.py#L63-L69) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        output = model.generate(
            input_ids,
            precision=precision,
            max_new_tokens=256,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )
```

A persistent change visits every replacement and validates membership in the loaded set. The wrapper’s `forward` and `generate` remove any explicit precision from the keyword arguments, set it globally, invoke the underlying model and restore the previous value on normal return. Generation runs under inference mode. The demo encodes a raw prompt once and runs one generation per width, using EOS as the padding ID and a 256-new-token limit. Other generation options follow the loaded model and library defaults.

**Comparison — Release choice.** Each call holds the selected width across the underlying model invocation. The wrapper mutates shared state and has no `finally` restoration on exceptions. No per-token or per-layer width schedule is computed.

### 28. Dispatch by the product of leading input dimensions

**Main body** · [p. 9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=9) · §6.2, Fig. 11 and the matrix–matrix discussion use a fused kernel for small $M$ and separate dequantization followed by FP16 cuBLAS above a crossover. The text gives 16 as an example threshold.

**Code**

[`any_precision/modules/AnyPrecisionLinear.py` · L54–L65](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionLinear.py#L54-L65) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    def forward(self, x, **kwargs):
        if 'precision' in kwargs:
            w_bits = kwargs['precision']
        else:
            w_bits = self.precision

        if x.numel() // x.shape[-1] > 8:
            weight = dequant_kbit(self.qweight, self._buffers[f'lut{w_bits}'], w_bits)
            x = torch.matmul(x, weight.T)
        else:
            x = matmul_kbit(x, self.qweight, self._buffers[f'lut{w_bits}'], w_bits)

```

[`any_precision/modules/kernels/main.cu` · L145–L148](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/main.cu#L145-L148) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
PYBIND11_MODULE(any_precision_ext, m) {
    m.def("matmul_kbit", &matmul_kbit, "kbit quantized matmul_function");
    m.def("dequant_kbit", &dequant_kbit, "kbit dequantize function");
}
```

[`any_precision/modules/kernels/setup.py` · L4–L12](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/setup.py#L4-L12) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
setup(
    name="any_precision_ext",
    ext_modules=[
        cpp_extension.CUDAExtension(
            "any_precision_ext", ["main.cu"]
        )
    ],
    cmdclass={"build_ext": cpp_extension.BuildExtension},
)
```

For a logical input of shape $[\ldots,K]$, let $M$ be the product of all leading dimensions. A layer-level keyword overrides the stored width. Both calls select that width’s table. For $1\le M\le8$ call the fused CUDA entry. For $M>8$ materialize the matrix and pass its transpose to `torch.matmul`. Both branches return to the common bias addition. The extension builds from `main.cu`.

**Comparison — Same two paths, different concrete cutoff.** Nine rows already enter the dense path. With the paper’s illustrative threshold of 16, rows 9 through 16 would still use the fused path. The release delegates dense multiplication to PyTorch, so its backend and reduction order are not fixed here.

## Decode and multiply

### 29. Launch the fused kernel and divide the input axis

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Figs. 5–6 divide output channels among thread blocks and use disjoint regions of the bitplanes within a row. §6.2 discusses several input rows. The main body gives no launch geometry, split rule or device exception.

**Code**

[`any_precision/modules/kernels/main.cu` · L20–L36](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/main.cu#L20-L36) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <int s, int e>
struct get_matmul_func {
    void operator()(matmul_func func[][9][2]) const {
        if constexpr (s <= e) {
            func[s][1][0] = matmul_kbit_32<1, s, false>;
            func[s][1][1] = matmul_kbit_32<1, s, true>;
            func[s][2][0] = matmul_kbit_32<2, s, false>;
            func[s][3][0] = matmul_kbit_32<3, s, false>;
            func[s][4][0] = matmul_kbit_32<4, s, false>;
            func[s][5][0] = matmul_kbit_32<5, s, false>;
            func[s][6][0] = matmul_kbit_32<6, s, false>;
            func[s][7][0] = matmul_kbit_32<7, s, false>;
            func[s][8][0] = matmul_kbit_32<8, s, false>;
            get_matmul_func<s+1, e>()(func);
        }
    }
};
```

[`any_precision/modules/kernels/main.cu` · L99–L142](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/main.cu#L99-L142) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
    // Set correct device
    HANDLE_ERROR(cudaSetDevice(qweight.device().index()));

    const int N = qweight.size(1);
    const int K = qweight.size(2) * 32;
    int64_t in_ndim = in.ndimension();
    const int M = in.numel() / K;

    // TODO assert with size or dtype
    assert(M >= 1 && M <= 8 && w_bits >= 3 && w_bits <= 8);
    assert(in.device() == qweight.device() && in.device() == lut.device() && in.is_cuda());
    assert(qweight.ndimension() == 3 && qweight.dtype() == torch::kInt && lut.dtype() == torch::kHalf);
    assert(in.dtype() == torch::kHalf);

    if (!matmul_initialized) {
        int device;
        HANDLE_ERROR(cudaGetDevice(&device));
        cudaDeviceProp prop;
        HANDLE_ERROR(cudaGetDeviceProperties(&prop, device));
        is_orin = strcmp(prop.name, "Orin") == 0;

        get_matmul_func<3, 8>()(matmul_functions);
        matmul_initialized = true;
    }

    auto sizes = in.sizes().vec();
    sizes.at(in_ndim - 1) = N;
    auto options = torch::TensorOptions().dtype(torch::kHalf).device(in.device());
    at::Tensor out = torch::empty(sizes, options);

    const int multi_row = (M == 1 ? 1 : 4);
    const int use_ksplit = !is_orin && M == 1 && K > 4096 && w_bits >= 7;
    const int num_ksplit = (use_ksplit ? DIV_ROUND_UP(K, 4096) : 1);

    dim3 grid(N/(num_rows*multi_row)), block(32, num_rows, num_ksplit);
    matmul_functions[w_bits][M][use_ksplit]<<<grid, block>>>(
        (__half *)in.data_ptr<at::Half>(),
        (uint32_t *)qweight.data_ptr<int>(),
        M, N, K,
        (__half *)lut.data_ptr<at::Half>(),
        (__half *)out.data_ptr<at::Half>()
    );

    return out;
```

[`any_precision/modules/kernels/dequant.cuh` · L7–L8](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L7-L8) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
#define num_rows 4
#define DIV_ROUND_UP(x,y) (((x)+(y)-1)/(y))
```

[`any_precision/modules/kernels/matmul.cuh` · L22–L32](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L22-L32) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
    static_assert(maxm >= 1 && bits >= 3 && bits <= 8);
    static_assert(!use_ksplit || maxm == 1);
    constexpr bool use_half2_centroid = (bits == 3 || (bits == 4 && maxm > 1));
    constexpr int multi_row = (maxm == 1 ? 1 : 4);

    constexpr int num_centroids = 1 << bits, warp_size = 32;
    constexpr int shC_siz = (use_half2_centroid ? num_centroids * num_centroids * 2 : num_centroids);
    constexpr int q_w_siz = (use_half2_centroid ? 4 : 8);

    const uint32_t row_idx_base = blockIdx.x * num_rows * multi_row + threadIdx.y;
    const int centroid_idx_base = threadIdx.y * (use_half2_centroid ? num_centroids * num_centroids : num_centroids);
```

The host infers $N$ and $K$ from the packed shape, flattens the input logically to $M$ rows and replaces its final dimension by $N$ in the output. The fused interface expects FP16 input and table, int32 planes and one CUDA device. It passes raw pointers and no strides, so the kernel assumes contiguous row-major storage and a matching last dimension. The function table specializes each integer width from 3 through 8 and each $M$ from 1 through 8.

Put $H=1$ for $M=1$ and $H=4$ for $M=2,\ldots,8$. A block has dimensions $(32,4,Z_s)$, with output rows $r=4H\,\mathrm{blockIdx.x}+\mathrm{threadIdx.y}+4h$ for $0\le h<H$. Grid division truncates. Full coverage requires $4\mid N$ for a single input row and $16\mid N$ for the other fused cases. The output is allocated uninitialized and there is no separate row-tail kernel.

**Comparison — Release choice.** Only $M=1$, $K>4096$, $b\ge7$ and a first queried device name different from the exact string `Orin` activate split-K. Then $Z_s=\lceil K/4096\rceil$, otherwise $Z_s=1$. The cached device check and split determine the summation order. The launch does not cap $128Z_s$ against the device’s block limit.

### 30. Build the selected row tables in shared memory

**Main body** · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=7) · §5.2, Fig. 5 stages the selected centroid rows in shared memory. §5.3, Fig. 9(b) expands the eight three-bit entries into 64 ordered pairs, one 32-bit pair per address. The main body describes merging for three bits.

**Code**

[`any_precision/modules/kernels/matmul.cuh` · L24–L62](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L24-L62) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
    constexpr bool use_half2_centroid = (bits == 3 || (bits == 4 && maxm > 1));
    constexpr int multi_row = (maxm == 1 ? 1 : 4);

    constexpr int num_centroids = 1 << bits, warp_size = 32;
    constexpr int shC_siz = (use_half2_centroid ? num_centroids * num_centroids * 2 : num_centroids);
    constexpr int q_w_siz = (use_half2_centroid ? 4 : 8);

    const uint32_t row_idx_base = blockIdx.x * num_rows * multi_row + threadIdx.y;
    const int centroid_idx_base = threadIdx.y * (use_half2_centroid ? num_centroids * num_centroids : num_centroids);

    __shared__ __half shC[num_rows * multi_row * shC_siz];

    if (!use_ksplit || threadIdx.z == 0) {
        #pragma unroll
        for (int h = 0; h < multi_row; h++) {
            const uint32_t row_idx = row_idx_base + h * num_rows;
            const int centroid_idx = centroid_idx_base + h * num_rows * (use_half2_centroid ? num_centroids * num_centroids : num_centroids);
            if constexpr (use_half2_centroid) {
                const int xx = threadIdx.x % num_centroids, yy = threadIdx.x / num_centroids;
                const __half fragCX = C[row_idx * num_centroids | xx];
                #pragma unroll
                for (int i = 0; i < shC_siz / warp_size / 2; i++) {
                    const int yidx = yy | (i * warp_size / num_centroids);
                    const __half fragCY = C[row_idx * num_centroids | yidx];
                    ((__half2 * )shC)[centroid_idx | (yidx * num_centroids) | xx] = make_half2(fragCY, fragCX);
                }
            } else if constexpr (bits < 6) {
                if (threadIdx.x < num_centroids)
                    shC[centroid_idx + threadIdx.x] = C[num_centroids * row_idx + threadIdx.x];
            } else if constexpr (bits == 6) {
                ((__half2 *)shC)[centroid_idx / 2 + threadIdx.x] = ((__half2 *)C)[num_centroids * row_idx / 2 + threadIdx.x];
            } else if constexpr (bits == 7) {
                ((float2 *)shC)[centroid_idx / 4 + threadIdx.x] = ((float2 *)C)[num_centroids * row_idx / 4 + threadIdx.x];
            } else if constexpr (bits == 8) {
                ((float4 *)shC)[centroid_idx / 8 + threadIdx.x] = ((float4 *)C)[num_centroids * row_idx / 8 + threadIdx.x];
            }
        }
    }
    __syncthreads();
```

For $L=2^b$, use a table of $L$ halves on the scalar path. On the paired path construct $L^2$ entries with address $yL+x$ and value $(C_b[r,y],C_b[r,x])$. The last coordinate changes fastest. A row base is aligned to its table length, so OR with a valid index gives the same address as addition. Only the $z=0$ slice fills shared memory when splitting. Synchronize the whole block before use. The vector loads for 6, 7 and 8 bits move 2, 4 and 8 half values per lane without changing their numeric type.

**Comparison — Agreement at three bits, extension at four.** Fused lookup also uses pairs for $b=4$ when $M>1$, producing 256 ordered pairs. Four-bit single-row calls and all five- through eight-bit calls use scalar tables. The dense dequantizer always uses scalar tables.

### 31. Read the requested prefix for each lane

**Main body** · [p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=6) · §5.2, Fig. 6 step 1 uses 32 matching activation values and four 32-bit plane words at four bits. §5.3, Fig. 7(b) gives the activation stripes. The main body does not detail split-K bounds or a short final tile.

**Code**

[`any_precision/modules/kernels/matmul.cuh` · L64–L91](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L64-L91) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
    int eff_warp_size = warp_size;
    __half partial_sum[maxm * multi_row] = {__float2half(0.0), };
    uint32_t q[bits], q_w[q_w_siz];
    __half2 dq_w[16];

    int mini = (use_ksplit ? threadIdx.z * 4 : 0);
    int maxi = DIV_ROUND_UP(K, 32 * warp_size);
    if (use_ksplit && maxi > mini + 4) maxi = mini + 4;
    for (int i = mini; i < maxi; i++) {
        if (i == K / (32 * warp_size)) {
            eff_warp_size = (K % (32 * warp_size)) / 32;
            if (threadIdx.x >= eff_warp_size) break;
        }

        #pragma unroll
        for (int h = 0; h < multi_row; h++) {
            const uint32_t row_idx = row_idx_base + h * num_rows;
            const int centroid_idx = centroid_idx_base + h * num_rows * (use_half2_centroid ? num_centroids * num_centroids : num_centroids);

            // load quantized weight
            #pragma unroll
            for (int j = 0; j < bits; j++) {
                const int k = (j * N + row_idx) * (K / 32) + i * 32 + threadIdx.x;
                q[j] = W[k];
            }

            // dequantize
            dequant<bits, use_half2_centroid>(q, q_w);
```

[`any_precision/modules/kernels/matmul.cuh` · L122–L125](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L122-L125) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
                for (int j = 3; j >= 0; j--) {
                    const int idx = (l*K/8 + eff_warp_size*j) + i*warp_size*4 + threadIdx.x;
                    float4 in_buf = ((float4 *)I)[idx];
                    __half2 * in_half = (__half2 *)&in_buf;
```

The full tile loop spans $\lceil K/1024\rceil$ tiles. Split slice $z$ instead handles tile indices from $4z$ up to the smaller of $4z+4$ and the tile count, exclusive. For tile $i$ use $T=\min(32,(K-1024i)/32)$. Only lanes $t<T$ continue. Each active lane reads the same word offset $32i+t$ from plane indices $0,\ldots,b-1$ for output row $r$. For input row $l$, activation vector $j$ starts at $lK+1024i+8(Tj+t)$. Each `float4` transports eight FP16 values.

**Comparison — Same operands, different load timing.** The figure groups both loads into step 1. The fused source reads the planes first and loads activations inside the multiply loop after lookup. Only the high $b$ planes participate.

### 32. Transpose four planes into four words of nibbles

**Main body** · [p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=6) · §5.2, Fig. 6 step 2 and §5.3, Fig. 8 lines 1–19. Lines 1–2 specify four input and four output words. Lines 3–6 give masks `0x88888888`, `0x44444444`, `0x22222222` and `0x11111111`. Lines 8–10, 11–13, 14–16 and 17–19 construct outputs 0, 1, 2 and 3 respectively. For output $k$, mask plane $p$ with mask $k$, shift left by $k-p$ (right for a negative shift) and OR the four contributions.

**Code**

[`any_precision/modules/kernels/dequant.cuh` · L56–L67](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L56-L67) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<4, true>(const uint32_t q[4], uint32_t q_w[4]) {
    constexpr uint32_t mask0 = 0x88888888;
    constexpr uint32_t mask1 = 0x44444444;
    constexpr uint32_t mask2 = 0x22222222;
    constexpr uint32_t mask3 = 0x11111111;

    q_w[0] = ((q[0]&mask0)) | ((q[1]&mask0) >> 1) | ((q[2]&mask0)>>2) | ((q[3]&mask0) >> 3);
    q_w[1] = ((q[0]&mask1) << 1) | (q[1]&mask1) | ((q[2]&mask1)>>1) | ((q[3]&mask1) >> 2);
    q_w[2] = ((q[0]&mask2) << 2) | ((q[1]&mask2) << 1) | (q[2]&mask2) | ((q[3]&mask2) >> 1);
    q_w[3] = ((q[0]&mask3) << 3) | ((q[1]&mask3) << 2) | ((q[2]&mask3) << 1) | (q[3]&mask3);
}
```

[`any_precision/modules/kernels/dequant.cuh` · L69–L91](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L69-L91) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<4, false>(const uint32_t q[4], uint32_t q_w[8]) {
    constexpr uint32_t mask0 = 0x88888888;
    constexpr uint32_t mask1 = 0x44444444;
    constexpr uint32_t mask2 = 0x22222222;
    constexpr uint32_t mask3 = 0x11111111;

    q_w[0] = ((q[0]&mask0)) | ((q[1]&mask0) >> 1) | ((q[2]&mask0)>>2) | ((q[3]&mask0) >> 3);
    q_w[1] = ((q[0]&mask1) << 1) | (q[1]&mask1) | ((q[2]&mask1)>>1) | ((q[3]&mask1) >> 2);
    q_w[2] = ((q[0]&mask2) << 2) | ((q[1]&mask2) << 1) | (q[2]&mask2) | ((q[3]&mask2) >> 1);
    q_w[3] = ((q[0]&mask3) << 3) | ((q[1]&mask3) << 2) | ((q[2]&mask3) << 1) | (q[3]&mask3);

    constexpr uint32_t mask = 0x0f0f0f0f;
    q_w[4] = q_w[0] & mask;
    q_w[5] = q_w[1] & mask;
    q_w[6] = q_w[2] & mask;
    q_w[7] = q_w[3] & mask;

    q_w[0] = (q_w[0] >> 4) & mask;
    q_w[1] = (q_w[1] >> 4) & mask;
    q_w[2] = (q_w[2] >> 4) & mask;
    q_w[3] = (q_w[3] >> 4) & mask;
}
```

Each 32-bit plane holds eight four-bit fields. The transpose aligns equal positions from all four planes into an index whose high bit comes from `q[0]`. In each eight-column stripe write the labels in original order as $d_0,\ldots,d_7$. For $k=0,\ldots,3$, the resulting byte is $(d_k\ll4)\,|\,d_{k+4}$. The paired specialization keeps this byte. The scalar specialization extracts high nibbles into words 0–3 and low nibbles into words 4–7.

**Comparison — Agreement.** The first four output expressions implement Fig. 8 line for line up to variable names and parentheses. The scalar path then separates indices for individual table accesses.

### 33. Transpose three planes and form six-bit keys

**Main body** · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=7) · §5.3, Fig. 9(a–b), following Fig. 8. Use the next power-of-two field width. Zero-extend each three-bit code to a nibble and merge adjacent transposed nibbles. The figure uses masks `0x07070707` and `0x70707070`, shifting the high field right by one before OR.

**Code**

[`any_precision/modules/kernels/dequant.cuh` · L13–L30](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L13-L30) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<3, true>(const uint32_t q[3], uint32_t q_w[4]) {
    constexpr uint32_t mask0 = 0x88888888;
    constexpr uint32_t mask1 = 0x44444444;
    constexpr uint32_t mask2 = 0x22222222;
    constexpr uint32_t mask3 = 0x11111111;

    // fast transpose
    q_w[0] = (((q[0]&mask0)) | ((q[1]&mask0) >> 1) | ((q[2]&mask0)>>2))>>1;
    q_w[1] = ((q[0]&mask1)) | ((q[1]&mask1) >> 1) | ((q[2]&mask1)>>2);
    q_w[2] = ((q[0]&mask2) << 1) | ((q[1]&mask2)) | ((q[2]&mask2)>>1);
    q_w[3] = ((q[0]&mask3) << 2) | ((q[1]&mask3) << 1) | ((q[2]&mask3));

    // table lookup merge
    #pragma unroll
    for (int i = 0; i < 4; i++)
        q_w[i] = (q_w[i] & 0x0f0f0f0f) | ((q_w[i] & 0xf0f0f0f0) >> 1);
}
```

[`any_precision/modules/kernels/dequant.cuh` · L32–L54](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L32-L54) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<3, false>(const uint32_t q[3], uint32_t q_w[8]) {
    constexpr uint32_t mask0 = 0x88888888;
    constexpr uint32_t mask1 = 0x44444444;
    constexpr uint32_t mask2 = 0x22222222;
    constexpr uint32_t mask3 = 0x11111111;

    q_w[0] = (((q[0]&mask0)) | ((q[1]&mask0) >> 1) | ((q[2]&mask0)>>2))>>1;
    q_w[1] = ((q[0]&mask1)) | ((q[1]&mask1) >> 1) | ((q[2]&mask1)>>2);
    q_w[2] = ((q[0]&mask2) << 1) | ((q[1]&mask2)) | ((q[2]&mask2)>>1);
    q_w[3] = ((q[0]&mask3) << 2) | ((q[1]&mask3) << 1) | ((q[2]&mask3));

    constexpr uint32_t mask = 0x0f0f0f0f;
    q_w[4] = q_w[0] & mask;
    q_w[5] = q_w[1] & mask;
    q_w[6] = q_w[2] & mask;
    q_w[7] = q_w[3] & mask;

    q_w[0] = (q_w[0] >> 4) & mask;
    q_w[1] = (q_w[1] >> 4) & mask;
    q_w[2] = (q_w[2] >> 4) & mask;
    q_w[3] = (q_w[3] >> 4) & mask;
}
```

The four masked combinations place a zero in the top bit of each nibble. On the paired path the code retains the low nibble and shifts the high nibble down by one. Thus the key for a byte is $(d_k\ll3)\,|\,d_{k+4}$. On the scalar path the high and low nibbles are separated into eight words instead.

**Comparison — Equivalent masks.** In the transpose output the additional bits admitted by `0x0f0f0f0f` and `0xf0f0f0f0` are already zero. The halves are adjacent in the transposed word. In original column order the pairs are $(0,4),(1,5),(2,6),(3,7)$ within a stripe.

### 34. Transpose five through eight planes into byte indices

**Main body** · [p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=7) · §5.3, Efficient Bit-transpose, continuation of Fig. 8. At eight bits, interpret a word as four eight-bit fields. For non-power-of-two widths use the next larger power of two. The main body does not list each width’s shifts separately.

**Code**

[`any_precision/modules/kernels/dequant.cuh` · L156–L175](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L156-L175) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<5, false>(const uint32_t q[5], uint32_t q_w[8]) {
    constexpr uint32_t mask0 = 0x80808080;
    constexpr uint32_t mask1 = 0x40404040;
    constexpr uint32_t mask2 = 0x20202020;
    constexpr uint32_t mask3 = 0x10101010;
    constexpr uint32_t mask4 = 0x08080808;
    constexpr uint32_t mask5 = 0x04040404;
    constexpr uint32_t mask6 = 0x02020202;
    constexpr uint32_t mask7 = 0x01010101;

    q_w[0] = ((q[0]&mask0)>>3) | ((q[1]&mask0)>>4) | ((q[2]&mask0)>>5) | ((q[3]&mask0)>>6) | ((q[4]&mask0)>>7);
    q_w[1] = ((q[0]&mask1)>>2) | ((q[1]&mask1)>>3) | ((q[2]&mask1)>>4) | ((q[3]&mask1)>>5) | ((q[4]&mask1)>>6);
    q_w[2] = ((q[0]&mask2)>>1) | ((q[1]&mask2)>>2) | ((q[2]&mask2)>>3) | ((q[3]&mask2)>>4) | ((q[4]&mask2)>>5);
    q_w[3] = ((q[0]&mask3)>>0) | ((q[1]&mask3)>>1) | ((q[2]&mask3)>>2) | ((q[3]&mask3)>>3) | ((q[4]&mask3)>>4);
    q_w[4] = ((q[0]&mask4)<<1) | ((q[1]&mask4)>>0) | ((q[2]&mask4)>>1) | ((q[3]&mask4)>>2) | ((q[4]&mask4)>>3);
    q_w[5] = ((q[0]&mask5)<<2) | ((q[1]&mask5)<<1) | ((q[2]&mask5)>>0) | ((q[3]&mask5)>>1) | ((q[4]&mask5)>>2);
    q_w[6] = ((q[0]&mask6)<<3) | ((q[1]&mask6)<<2) | ((q[2]&mask6)<<1) | ((q[3]&mask6)>>0) | ((q[4]&mask6)>>1);
    q_w[7] = ((q[0]&mask7)<<4) | ((q[1]&mask7)<<3) | ((q[2]&mask7)<<2) | ((q[3]&mask7)<<1) | ((q[4]&mask7)>>0);
}
```

[`any_precision/modules/kernels/dequant.cuh` · L135–L154](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L135-L154) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<6, false>(const uint32_t q[6], uint32_t q_w[8]) {
    constexpr uint32_t mask0 = 0x80808080;
    constexpr uint32_t mask1 = 0x40404040;
    constexpr uint32_t mask2 = 0x20202020;
    constexpr uint32_t mask3 = 0x10101010;
    constexpr uint32_t mask4 = 0x08080808;
    constexpr uint32_t mask5 = 0x04040404;
    constexpr uint32_t mask6 = 0x02020202;
    constexpr uint32_t mask7 = 0x01010101;

    q_w[0] = ((q[0]&mask0)>>2) | ((q[1]&mask0)>>3) | ((q[2]&mask0)>>4) | ((q[3]&mask0)>>5) | ((q[4]&mask0)>>6) | ((q[5]&mask0)>>7);
    q_w[1] = ((q[0]&mask1)>>1) | ((q[1]&mask1)>>2) | ((q[2]&mask1)>>3) | ((q[3]&mask1)>>4) | ((q[4]&mask1)>>5) | ((q[5]&mask1)>>6);
    q_w[2] = ((q[0]&mask2)>>0) | ((q[1]&mask2)>>1) | ((q[2]&mask2)>>2) | ((q[3]&mask2)>>3) | ((q[4]&mask2)>>4) | ((q[5]&mask2)>>5);
    q_w[3] = ((q[0]&mask3)<<1) | ((q[1]&mask3)>>0) | ((q[2]&mask3)>>1) | ((q[3]&mask3)>>2) | ((q[4]&mask3)>>3) | ((q[5]&mask3)>>4);
    q_w[4] = ((q[0]&mask4)<<2) | ((q[1]&mask4)<<1) | ((q[2]&mask4)>>0) | ((q[3]&mask4)>>1) | ((q[4]&mask4)>>2) | ((q[5]&mask4)>>3);
    q_w[5] = ((q[0]&mask5)<<3) | ((q[1]&mask5)<<2) | ((q[2]&mask5)<<1) | ((q[3]&mask5)>>0) | ((q[4]&mask5)>>1) | ((q[5]&mask5)>>2);
    q_w[6] = ((q[0]&mask6)<<4) | ((q[1]&mask6)<<3) | ((q[2]&mask6)<<2) | ((q[3]&mask6)<<1) | ((q[4]&mask6)>>0) | ((q[5]&mask6)>>1);
    q_w[7] = ((q[0]&mask7)<<5) | ((q[1]&mask7)<<4) | ((q[2]&mask7)<<3) | ((q[3]&mask7)<<2) | ((q[4]&mask7)<<1) | ((q[5]&mask7)<<0);
}
```

[`any_precision/modules/kernels/dequant.cuh` · L114–L133](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L114-L133) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<7, false>(const uint32_t q[7], uint32_t q_w[8]) {
    constexpr uint32_t mask0 = 0x80808080;
    constexpr uint32_t mask1 = 0x40404040;
    constexpr uint32_t mask2 = 0x20202020;
    constexpr uint32_t mask3 = 0x10101010;
    constexpr uint32_t mask4 = 0x08080808;
    constexpr uint32_t mask5 = 0x04040404;
    constexpr uint32_t mask6 = 0x02020202;
    constexpr uint32_t mask7 = 0x01010101;

    q_w[0] = ((q[0]&mask0)>>1) | ((q[1]&mask0)>>2) | ((q[2]&mask0)>>3) | ((q[3]&mask0)>>4) | ((q[4]&mask0)>>5) | ((q[5]&mask0)>>6) | ((q[6]&mask0)>>7);
    q_w[1] = ((q[0]&mask1)>>0) | ((q[1]&mask1)>>1) | ((q[2]&mask1)>>2) | ((q[3]&mask1)>>3) | ((q[4]&mask1)>>4) | ((q[5]&mask1)>>5) | ((q[6]&mask1)>>6);
    q_w[2] = ((q[0]&mask2)<<1) | ((q[1]&mask2)>>0) | ((q[2]&mask2)>>1) | ((q[3]&mask2)>>2) | ((q[4]&mask2)>>3) | ((q[5]&mask2)>>4) | ((q[6]&mask2)>>5);
    q_w[3] = ((q[0]&mask3)<<2) | ((q[1]&mask3)<<1) | ((q[2]&mask3)>>0) | ((q[3]&mask3)>>1) | ((q[4]&mask3)>>2) | ((q[5]&mask3)>>3) | ((q[6]&mask3)>>4);
    q_w[4] = ((q[0]&mask4)<<3) | ((q[1]&mask4)<<2) | ((q[2]&mask4)<<1) | ((q[3]&mask4)>>0) | ((q[4]&mask4)>>1) | ((q[5]&mask4)>>2) | ((q[6]&mask4)>>3);
    q_w[5] = ((q[0]&mask5)<<4) | ((q[1]&mask5)<<3) | ((q[2]&mask5)<<2) | ((q[3]&mask5)<<1) | ((q[4]&mask5)>>0) | ((q[5]&mask5)>>1) | ((q[6]&mask5)>>2);
    q_w[6] = ((q[0]&mask6)<<5) | ((q[1]&mask6)<<4) | ((q[2]&mask6)<<3) | ((q[3]&mask6)<<2) | ((q[4]&mask6)<<1) | ((q[5]&mask6)>>0) | ((q[6]&mask6)>>1);
    q_w[7] = ((q[0]&mask7)<<6) | ((q[1]&mask7)<<5) | ((q[2]&mask7)<<4) | ((q[3]&mask7)<<3) | ((q[4]&mask7)<<2) | ((q[5]&mask7)<<1) | ((q[6]&mask7)>>0);
}
```

[`any_precision/modules/kernels/dequant.cuh` · L93–L112](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L93-L112) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <>
__device__ __forceinline__ void dequant<8, false>(const uint32_t q[8], uint32_t q_w[8]) {
    constexpr uint32_t mask0 = 0x80808080;
    constexpr uint32_t mask1 = 0x40404040;
    constexpr uint32_t mask2 = 0x20202020;
    constexpr uint32_t mask3 = 0x10101010;
    constexpr uint32_t mask4 = 0x08080808;
    constexpr uint32_t mask5 = 0x04040404;
    constexpr uint32_t mask6 = 0x02020202;
    constexpr uint32_t mask7 = 0x01010101;

    q_w[0] = ((q[0]&mask0)>>0) | ((q[1]&mask0)>>1) | ((q[2]&mask0)>>2) | ((q[3]&mask0)>>3) | ((q[4]&mask0)>>4) | ((q[5]&mask0)>>5) | ((q[6]&mask0)>>6) | ((q[7]&mask0)>>7);
    q_w[1] = ((q[0]&mask1)<<1) | ((q[1]&mask1)>>0) | ((q[2]&mask1)>>1) | ((q[3]&mask1)>>2) | ((q[4]&mask1)>>3) | ((q[5]&mask1)>>4) | ((q[6]&mask1)>>5) | ((q[7]&mask1)>>6);
    q_w[2] = ((q[0]&mask2)<<2) | ((q[1]&mask2)<<1) | ((q[2]&mask2)>>0) | ((q[3]&mask2)>>1) | ((q[4]&mask2)>>2) | ((q[5]&mask2)>>3) | ((q[6]&mask2)>>4) | ((q[7]&mask2)>>5);
    q_w[3] = ((q[0]&mask3)<<3) | ((q[1]&mask3)<<2) | ((q[2]&mask3)<<1) | ((q[3]&mask3)>>0) | ((q[4]&mask3)>>1) | ((q[5]&mask3)>>2) | ((q[6]&mask3)>>3) | ((q[7]&mask3)>>4);
    q_w[4] = ((q[0]&mask4)<<4) | ((q[1]&mask4)<<3) | ((q[2]&mask4)<<2) | ((q[3]&mask4)<<1) | ((q[4]&mask4)>>0) | ((q[5]&mask4)>>1) | ((q[6]&mask4)>>2) | ((q[7]&mask4)>>3);
    q_w[5] = ((q[0]&mask5)<<5) | ((q[1]&mask5)<<4) | ((q[2]&mask5)<<3) | ((q[3]&mask5)<<2) | ((q[4]&mask5)<<1) | ((q[5]&mask5)>>0) | ((q[6]&mask5)>>1) | ((q[7]&mask5)>>2);
    q_w[6] = ((q[0]&mask6)<<6) | ((q[1]&mask6)<<5) | ((q[2]&mask6)<<4) | ((q[3]&mask6)<<3) | ((q[4]&mask6)<<2) | ((q[5]&mask6)<<1) | ((q[6]&mask6)>>0) | ((q[7]&mask6)>>1);
    q_w[7] = ((q[0]&mask7)<<7) | ((q[1]&mask7)<<6) | ((q[2]&mask7)<<5) | ((q[3]&mask7)<<4) | ((q[4]&mask7)<<3) | ((q[5]&mask7)<<2) | ((q[6]&mask7)<<1) | ((q[7]&mask7)>>0);
}
```

Each width produces eight words, one for each position $k$ within an eight-column stripe. Mask bit $7-k$ of every byte in plane $p$ and move it to position $b-1-p$. This is a left shift by $k+b-8-p$ when nonnegative and a right shift by its magnitude otherwise. OR the contributions for $p=0,\ldots,b-1$. The result is a right-aligned unsigned index in every byte, with unused high bits zero.

**Comparison — Agreement.** These specializations implement the eight-bit-field rule directly. No low planes are read to fill the unused high bits. The conceptual two-bit transpose mentioned in §5.3 is outside the compiled dispatch range.

### 35. Look up centroids and restore adjacent FP16 pairs

**Main body** · [p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=6) · §5.2, Fig. 6 steps 3–4. Shift and mask to obtain offsets, combine them with the row table base and fetch FP16 centroids. §5.3, Fig. 9(b) allows retrieving two centroids at once.

**Code**

[`any_precision/modules/kernels/matmul.cuh` · L93–L115](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L93-L115) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
            // lookup
            #pragma unroll
            for (int j = 3; j >= 0; j--) {
                if constexpr (use_half2_centroid) {
                    #pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const __half2 x = ((__half2 *)shC)[centroid_idx | (q_w[k*2+0] & 0xff)];
                        const __half2 y = ((__half2 *)shC)[centroid_idx | (q_w[k*2+1] & 0xff)];
                        dq_w[j * 4 + k + 0] = make_half2(x.x, y.x);
                        dq_w[j * 4 + k + 2] = make_half2(x.y, y.y);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const __half x = shC[centroid_idx | (q_w[k*2+0] & 0xff)];
                        const __half y = shC[centroid_idx | (q_w[k*2+1] & 0xff)];
                        dq_w[j * 4 + k] = make_half2(x, y);
                    }
                }
                #pragma unroll
                for (int k = 0; k < q_w_siz; k++)
                    q_w[k] >>= 8;
            }
```

Consume the low byte first, corresponding to stripe $j=3$ after the packing permutation. Mask with `0xff`, OR the row base, read the table and shift the remaining words right by eight. Repeat for $j=2,1,0$. A scalar read pair gives consecutive centroids directly. With the merged table, two reads give the centroids for $(0,4)$ and $(1,5)$. Taking their first components together and their second components together gives pairs $(0,1)$ and $(4,5)$. The second iteration produces $(2,3)$ and $(6,7)$.

**Comparison — Agreement.** After the rearrangement, `dq_w[4*j+k]` contains the decoded weights for positions $2k,2k+1$ of stripe $j$ in activation order. Pairing changes the addresses and register arrangement while preserving all eight scalar reconstructions.

### 36. Accumulate a tile in two FP16 lanes

**Main body** · [p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=6) · §5.2, Fig. 6 step 5 multiplies the dequantized values by the corresponding activations and accumulates partial sums. The main body does not fix accumulator precision, FMA ordering or when the two halves combine.

**Code**

[`any_precision/modules/kernels/matmul.cuh` · L64–L67](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L64-L67) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
    int eff_warp_size = warp_size;
    __half partial_sum[maxm * multi_row] = {__float2half(0.0), };
    uint32_t q[bits], q_w[q_w_siz];
    __half2 dq_w[16];
```

[`any_precision/modules/kernels/matmul.cuh` · L117–L133](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L117-L133) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
            // accumulate
            #pragma unroll
            for (int l = 0; l < maxm; l++) {
                __half2 sum = make_half2(__float2half(0.0), __float2half(0.0));
                #pragma unroll
                for (int j = 3; j >= 0; j--) {
                    const int idx = (l*K/8 + eff_warp_size*j) + i*warp_size*4 + threadIdx.x;
                    float4 in_buf = ((float4 *)I)[idx];
                    __half2 * in_half = (__half2 *)&in_buf;
                    #pragma unroll
                    for (int k = 0; k < 4; k++)
                        sum = __hfma2(dq_w[j * 4 + k], in_half[k], sum);
                }
                partial_sum[l + h * maxm] = __hadd(partial_sum[l + h * maxm], __hadd(sum.x, sum.y));
            }
        }
    }
```

For each active tile, output row and input row, start a fresh `half2` sum at zero. Visit stripes in order 3, 2, 1, 0 and adjacent pairs within each stripe in order 0, 1, 2, 3. Each `__hfma2` multiplies weights by activations and accumulates independently in the even and odd FP16 lanes. Add the two halves with `__hadd`, then use another half addition to update this thread’s running scalar for that row pair. The running scalar persists across tiles in the slice.

**Comparison — Agreement at the level of the dot product.** The `float4` load is a vector copy. Accumulation uses half-precision FMA and half additions. A single FP32 dot product or a different reduction tree need not produce the same rounded output.

### 37. Reduce lane sums and combine split-K slices

**Main body** · [p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=6) · §5.2, Fig. 6 step 5 ends in a partial sum and the associated text describes cooperation within a warp. The main body does not specify the shuffle offsets, shared-memory accumulation or final store.

**Code**

[`any_precision/modules/kernels/matmul.cuh` · L7–L14](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L7-L14) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
__device__ __forceinline__ __half warp_reduce_sum(
    __half sum
) {
    #pragma unroll
    for (int i = 4; i >= 0; i--)
        sum = __hadd(sum, __shfl_down_sync(0xffffffff, sum, 1<<i));
    return sum;
}
```

[`any_precision/modules/kernels/matmul.cuh` · L135–L166](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/matmul.cuh#L135-L166) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
    #pragma unroll
    for (int i = 0; i < maxm * multi_row; i++)
        partial_sum[i] = warp_reduce_sum(partial_sum[i]);

    if constexpr (use_ksplit) {
        __shared__ __half shO[maxm * multi_row * num_rows];
        if (threadIdx.x == 0 && threadIdx.z == 0)
            #pragma unroll
            for (int j = 0; j < multi_row; j++)
                shO[j + threadIdx.y * multi_row] = __float2half(0.0);
        __syncthreads();
        if (threadIdx.x == 0)
            #pragma unroll
            for (int j = 0; j < multi_row; j++)
                atomicAdd(shO + j + threadIdx.y * multi_row, partial_sum[j]);
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.z == 0)
            #pragma unroll
            for (int j = 0; j < multi_row; j++)
                partial_sum[j] = shO[j + threadIdx.y * multi_row];
    }

    if (threadIdx.x == 0 && (!use_ksplit || threadIdx.z == 0)) {
        #pragma unroll
        for (int i = 0; i < maxm; i++) {
            #pragma unroll
            for (int j = 0; j < multi_row; j++) {
                const uint32_t row_idx = row_idx_base + j * num_rows;
                O[i * N + row_idx] = partial_sum[i + j * maxm];
            }
        }
    }
```

For each input/output row pair, reduce the 32 running half sums with shuffle-down offsets 16, 8, 4, 2 and 1 using a half addition at each stage. Lanes that skipped a short final tile still participate with their existing sums. Without splitting, lane 0 writes the row result. With splitting, initialize shared half scalars to zero, synchronize, atomically add the lane-0 result from every slice, synchronize again and let lane 0 of slice 0 store the result at offset $lN+r$.

**Comparison — Release choice.** The unpartitioned tree has a fixed source order. The order of half atomic additions across split-K slices is unspecified, so rounding can vary. Reshaping the result preserves all original leading dimensions.

### 38. For more than eight input rows, reconstruct the matrix first

**Main body** · [p. 9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=9) · §6.2, Fig. 11 and following discussion describe separate weight dequantization followed by dense FP16 multiplication. §5.2, Fig. 6 steps 2–4 supply the logical index reconstruction. The main body leaves the dense scatter addresses unspecified.

**Code**

[`any_precision/modules/kernels/main.cu` · L60–L90](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/main.cu#L60-L90) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
torch::Tensor dequant_kbit(
    torch::Tensor qweight,
    torch::Tensor lut,
    int w_bits
) {
    // Set correct device
    HANDLE_ERROR(cudaSetDevice(qweight.device().index()));

    assert(qweight.ndimension() == 3 && qweight.dtype() == torch::kInt && lut.dtype() == torch::kHalf);
    assert(qweight.device() == lut.device() && qweight.is_cuda());
    assert(w_bits >= 3 && w_bits <= 8);
    const int N = qweight.size(1);
    const int K = qweight.size(2) * 32;

    if (!dequant_initalized) {
        get_dequant_func<3, 8>()(dequant_functions);
        dequant_initalized = true;
    }

    auto options = torch::TensorOptions().dtype(torch::kHalf).device(qweight.device());
    at::Tensor weight = torch::empty({N, K}, options);

    dim3 grid(N/num_rows), block(32, num_rows);
    dequant_functions[w_bits]<<<grid, block>>>(
        (uint32_t *)qweight.data_ptr<int>(),
        N, K,
        (__half *)lut.data_ptr<at::Half>(),
        (__half *)weight.data_ptr<at::Half>()
    );

    return weight;
```

[`any_precision/modules/kernels/dequant.cuh` · L177–L201](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L177-L201) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
template <int bits>
__global__ void dequant_kbit_store(
    const uint32_t * W,
    const uint32_t N, const uint32_t K,
    const __half * C, __half * O
) {
    static_assert(bits >= 3 && bits <= 8);
    constexpr int num_centroids = 1 << bits, warp_size = 32;

    const uint32_t row_idx = blockIdx.x * num_rows + threadIdx.y;
    const int centroid_idx = threadIdx.y * num_centroids;

    __shared__ __half shC[num_rows * num_centroids];

    if constexpr (bits < 6) {
        if (threadIdx.x < num_centroids)
            shC[centroid_idx + threadIdx.x] = C[num_centroids * row_idx + threadIdx.x];
    } else if constexpr (bits == 6) {
        ((half2 *)shC)[centroid_idx / 2 + threadIdx.x] = ((half2 *)C)[num_centroids * row_idx / 2 + threadIdx.x];
    } else if constexpr (bits == 7) {
        ((float2 *)shC)[centroid_idx / 4 + threadIdx.x] = ((float2 *)C)[num_centroids * row_idx / 4 + threadIdx.x];
    } else if constexpr (bits == 8) {
        ((float4 *)shC)[centroid_idx / 8 + threadIdx.x] = ((float4 *)C)[num_centroids * row_idx / 8 + threadIdx.x];
    }
    __syncthreads();
```

[`any_precision/modules/kernels/dequant.cuh` · L203–L242](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/kernels/dequant.cuh#L203-L242) · `372c732ce326f74edd542c99d5a646c797ae7580`

```cpp
    int eff_warp_size = warp_size;
    uint32_t q[bits], q_w[8];
    half2 dq_w[16];

    const uint32_t maxi = DIV_ROUND_UP(K, 32 * warp_size);
    for (int i = 0; i < maxi; i++) {
        if (i == K / (32 * warp_size)) {
            eff_warp_size = (K % (32 * warp_size)) / 32;
            if (threadIdx.x >= eff_warp_size) break;
        }

        // load quantized weight
        #pragma unroll
        for (int j = 0; j < bits; j++) {
            const int k = (j * N + row_idx) * (K / 32) + i * 32 + threadIdx.x;
            q[j] = W[k];
        }

        // dequantize
        dequant<bits, false>(q, q_w);

        // lookup
        #pragma unroll
        for (int j = 3; j >= 0; j--) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const __half x = shC[centroid_idx | (q_w[k*2+0] & 0xff)];
                const __half y = shC[centroid_idx | (q_w[k*2+1] & 0xff)];
                dq_w[j * 4 + k] = make_half2(x, y);
            }
            #pragma unroll
            for (int k = 0; k < 8; k++)
                q_w[k] >>= 8;
        }

        #pragma unroll
        for (int j = 0; j < 4; j++)
            ((float4 *)O)[(row_idx*K + 8*eff_warp_size*j + i*warp_size*32 + 8*threadIdx.x)/8] = ((float4 *)dq_w)[j];
    }
}
```

[`any_precision/modules/AnyPrecisionLinear.py` · L60–L62](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionLinear.py#L60-L62) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        if x.numel() // x.shape[-1] > 8:
            weight = dequant_kbit(self.qweight, self._buffers[f'lut{w_bits}'], w_bits)
            x = torch.matmul(x, weight.T)
```

Allocate an FP16 $[N,K]$ matrix on the planes’ device. The grid has $\lfloor N/4\rfloor$ blocks of $32\times4$ threads and no row-tail handler, so full reconstruction requires $4\mid N$. Load scalar centroid rows, read the same prefix words and use `dequant<bits, false>` for every width. After low-byte extraction from stripe 3 down to 0, scatter the eight decoded halves per stripe in ascending stripe order to $rK+1024i+8(Tj+t)$. Multiply the input by the transpose of this reconstructed matrix.

**Comparison — Agreement on dequantization followed by multiplication.** The dense path materializes the logical weight matrix and performs no fused half reduction. It and the fused path address the same centroid values for supported shapes. Their dot products can round differently.

### 39. Apply the original bias and return the projection output

**Main body** · [p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=5) · §5.2, Fig. 5 shows a linear operation and §5.2, Fig. 6 shows the multiply–accumulate. The main body does not give a bias rule.

**Code**

[`any_precision/modules/AnyPrecisionLinear.py` · L60–L69](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/modules/AnyPrecisionLinear.py#L60-L69) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        if x.numel() // x.shape[-1] > 8:
            weight = dequant_kbit(self.qweight, self._buffers[f'lut{w_bits}'], w_bits)
            x = torch.matmul(x, weight.T)
        else:
            x = matmul_kbit(x, self.qweight, self._buffers[f'lut{w_bits}'], w_bits)

        if self.bias is not None:
            x += self.bias

        return x
```

Both branches converge before bias handling. If the module has a bias, add its length-$N$ buffer in place, broadcasting over all leading axes. The output has shape $[\ldots,N]$. A bias-free module returns the multiplication result unchanged.

**Comparison — Release choice.** Bias is never clustered. It is added after the output of either multiplication has already been rounded. Folding it into an accumulator would change that rounding point.

## Separate dense export

### 40. Identify when the reference exporter can run

**Main body** · [p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=3) · §3.3, Fig. 1 motivates recovering a narrower model from the parent. The main body does not specify a separate exporter, directory naming convention or model repository map.

**Code**

[`fake_pack.py` · L1–L7](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/fake_pack.py#L1-L7) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
from any_precision.evaluate import eval
from any_precision.evaluate.helpers import utils

parents = utils.get_subdirs('./cache/upscaled')

for parent in parents:
    eval.fake_pack(parent, verbose=True)
```

[`any_precision/evaluate/helpers/utils.py` · L27–L31](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/helpers/utils.py#L27-L31) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def get_subdirs(path):
    if not os.path.exists(path):
        return []
    return [os.path.join(path, o) for o in sorted(os.listdir(path))
            if os.path.isdir(os.path.join(path, o))]
```

[`any_precision/quantization/main.py` · L77–L79](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/quantization/main.py#L77-L79) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    quantized_cache_path = (f"{cache_dir}/quantized/"
                          f"{'dns-' if dns else ''}({model_name})-w{parent_precision}_orig{seed_precision}"
                          f"-gc{group_count}-{dataset}_s{num_examples}_blk{seq_len}")
```

[`any_precision/evaluate/eval.py` · L20–L43](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/eval.py#L20-L43) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    if os.path.isdir('./cache/fake_packed'):
        for file in os.listdir('./cache/fake_packed'):
            if parent_path.split("/")[-1] in file:
                logprint(verbose, f"Faked packed model already exists for {parent_path.split('/')[-1]}. Skipping...")
                return

    # Check if D&S quantization is used
    dns = parent_path.split("/")[-1].startswith("dns")

    fields = name_splitter(parent_path)
    # get the field wrapped in ()
    for field in fields:
        if field.startswith('(') and field.endswith(')'):
            base_model_name = field[1:-1]
            break
    else:
        raise ValueError(f"Could not find base model name in {parent_path}")
    original_model_repo = base_model_name_to_hf_repo_name(base_model_name)
    tokenizer = AutoTokenizer.from_pretrained(original_model_repo)

    logprint(verbose, f"Loading original model from {original_model_repo}")
    # Load the model from the original model repo
    model = AutoModelForCausalLM.from_pretrained(original_model_repo, torch_dtype=torch.float16,
                                                 trust_remote_code=True)
```

[`any_precision/evaluate/helpers/utils.py` · L89–L111](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/helpers/utils.py#L89-L111) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def name_splitter(full_model_name):
    """ Split a model name into its components """
    model_name = full_model_name.split('/')[-1]

    # Find the indices of the separators, skipping over parentheses
    separator_indexes = []
    i = 0
    while i < len(model_name):
        if model_name[i] == '-':
            separator_indexes.append(i)
        elif model_name[i] == '(':
            i = find_matching_paren(model_name, i)
        i += 1

    # Split the model name into its components, based on previously found separators
    fields = []
    start = 0
    for end in separator_indexes:
        fields.append(model_name[start:end])
        start = end + 1
    fields.append(model_name[start:])

    return fields
```

[`any_precision/evaluate/helpers/utils.py` · L59–L72](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/helpers/utils.py#L59-L72) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
def base_model_name_to_hf_repo_name(base_model_name):
    """ Convert a base model name to the full HF repository name """
    if base_model_name == 'Llama-2-7b-hf':
        return 'meta-llama/' + base_model_name
    elif base_model_name == 'llama-7b':
        return 'huggyllama/' + base_model_name
    elif 'opt' in base_model_name:
        return 'facebook/' + base_model_name
    elif base_model_name == 'Mistral-7B-v0.1':
        return 'mistralai/' + base_model_name
    elif base_model_name == 'phi-2':
        return 'microsoft/' + base_model_name
    else:
        raise ValueError(f"Unknown base model name {base_model_name}")
```

[`run_eval.py` · L27–L28](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/run_eval.py#L27-L28) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
model_paths += utils.get_subdirs(f'{args.cache_dir}/fake_packed')
model_paths += utils.get_subdirs(f'{args.cache_dir}/packed')
```

The standalone script scans `./cache/upscaled`, while the CLI above writes intermediate fits to `cache/quantized` by default. The helper skips a parent if its last path component already occurs in an export name, infers DNS from the prefix and parses a base model name inside parentheses by splitting on hyphens outside them. It reloads the original model in FP16 through a hard-coded name map. The map includes the base Llama-2-7b model but lacks the README’s chat name. The evaluation driver enumerates existing exports and packed directories.

**Comparison — Separate code path.** The default recipe reaches the packed checkpoint and the demo uses that checkpoint. No automatic transition from that recipe to this exporter is established. Its right shift is an independent specification of the logical decoder for compatible inputs.

### 41. Decode the unpacked hierarchy and restore optional sparse values

**Main body** · [p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf#page=3) · §3.3, Fig. 1 truncates the parent to its upper bits and pairs each width with its own parameters. §4.2, Fig. 3 rounds each label to its centroid. The main body gives no rule for concatenating groups or reintroducing sparse exceptions.

**Code**

[`any_precision/evaluate/eval.py` · L47–L53](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/eval.py#L47-L53) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    files = os.listdir(parent_path + '/weights')
    layer_count = len(files)  # this should suffice
    qweights = [None] * layer_count
    for file in tqdm(files, desc="Loading qweights", disable=not verbose):
        # filenames should be 'l0.pt'
        l = int(re.match(r'l(\d+).pt', file).group(1))
        qweights[l] = torch.load(parent_path + '/weights/' + file, weights_only=False)
```

[`any_precision/evaluate/eval.py` · L57–L72](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/eval.py#L57-L72) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    dirs = os.listdir(parent_path)
    dirs.remove('weights')
    if dns:
        dirs.remove('sparse')
    luts = {}
    # Only the LUT directories should remain
    for lut_dir in dirs:
        # example: lut_3
        bit = int(re.match(r'lut_(\d+)', lut_dir).group(1))
        for file in tqdm(os.listdir(parent_path + '/' + lut_dir), desc=f"Loading {bit}-bit LUTs",
                         disable=not verbose):
            # example: l0.pt
            l = int(re.match(r'l(\d+).pt', file).group(1))
            if bit not in luts:
                luts[bit] = [None] * layer_count
            luts[bit][l] = torch.load(parent_path + '/' + lut_dir + '/' + file, weights_only=False)
```

[`any_precision/evaluate/eval.py` · L75–L80](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/eval.py#L75-L80) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    sparse_model_weights = []
    if dns:
        logprint(verbose, f"D&S quantization detected. Loading sparse weights...")
        for l in range(layer_count):
            sparse_weights = torch.load(parent_path + f'/sparse/l{l}.pt', weights_only=False)
            sparse_model_weights.append(sparse_weights)
```

[`any_precision/evaluate/eval.py` · L84–L118](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/eval.py#L84-L118) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
    max_bit = max(luts.keys())

    for bit in luts:
        state_dict = model.state_dict()
        for l in tqdm(range(layer_count), desc=f"Replacing qweights with {bit}-bit centroids", ):
            qweight = qweights[l]
            lut = luts[bit][l]
            for module_name in qweight:
                full_param_name_suffix = f".{l}.{module_name}.weight"
                matching_keys = [key for key in state_dict.keys() if key.endswith(full_param_name_suffix)]
                assert len(matching_keys) == 1, f"Expected 1 matching key, got {len(matching_keys)}"
                matching_key = matching_keys[0]

                module_qweight = qweight[module_name]
                module_lut = lut[module_name]
                module_weights = []
                for row_idx in range(module_qweight.shape[0]):
                    row_weights = []
                    for group_idx in range(module_qweight.shape[1]):
                        # fetch weights from the LUT
                        group_weights = module_lut[row_idx][group_idx][
                            module_qweight[row_idx][group_idx] >> (max_bit - bit)]
                        row_weights.append(torch.from_numpy(group_weights))
                    # join the group weights
                    row_weights = torch.cat(row_weights, dim=0)
                    module_weights.append(row_weights)
                module_weights = torch.stack(module_weights)
                # Add the sparse weights if they exist
                if dns:
                    sparse_weights = sparse_model_weights[l][module_name]
                    # get the indices of the sparse weights
                    sparse_indices = sparse_weights.indices()
                    # replace the weights with the sparse weights
                    module_weights[sparse_indices[0], sparse_indices[1]] = sparse_weights.values()
                state_dict[matching_key] = module_weights
```

[`any_precision/evaluate/eval.py` · L120–L124](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/any_precision/evaluate/eval.py#L120-L124) · `372c732ce326f74edd542c99d5a646c797ae7580`

```python
        save_path = f'./cache/fake_packed/fake_anyprec-p{bit}-{parent_path.split("/")[-1]}'
        os.makedirs(save_path, exist_ok=True)
        torch.save(state_dict, save_path + '/pytorch_model.bin')
        tokenizer.save_pretrained(save_path)
        model.config.save_pretrained(save_path)
```

Use layer numbers from filenames to load the finest label dictionaries and the table dictionaries. Take the largest available LUT width as $P$. For each available $b$ and each layer and module, identify exactly one weight key by suffix. For every row and group, shift the uint8 array right by $P-b$, gather the FP16 values from that group’s $C_b$, concatenate groups across columns and stack rows. With DNS, replace entries at the stored sparse coordinates with their saved values. Save one conventional dense checkpoint, tokenizer and configuration per width.

**Comparison — Agreement for the prefix decoder.** The assignment at sparse coordinates is replacement, despite the preceding comment referring to addition. Adding an outlier to the centroid at a masked zero would produce a different weight. This branch consumes intermediate labels and tables, without using the warp permutation or the custom CUDA multiply.

## Verification limits

- **Clustering.** All cited release files were readable. The checkout fixes the two solver calls but supplies neither the source nor a unique version of `flash1dkmeans`. An exact independent recreation of every seed and division point remains unverified, especially for ties, singleton intervals and nonempty intervals with zero mass.
- **Calibration.** The default random state is unset. Model, tokenizer and dataset revisions are not pinned by these calls. The loaded model implements the loss. Exact sampled indices and weights from a particular past run cannot be inferred from this source.
- **Inference.** The release specifies the fused arithmetic. It leaves the dense matrix multiplication backend and the order of split-K atomic additions open. The TensorRT-LLM integration cited in §6.3 is absent. No end-to-end model or CUDA execution is claimed.

## Source license

[`LICENSE` · L1–L21](https://github.com/SNU-ARC/any-precision-llm/blob/372c732ce326f74edd542c99d5a646c797ae7580/LICENSE#L1-L21) · `372c732ce326f74edd542c99d5a646c797ae7580`

```text
MIT License

Copyright (c) 2024 SNU ARC Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
