# ZeroQuant | What survives in the pinned DeepSpeed source?

**Zhewei Yao, Reza Yazdani Aminabadi, Minjia Zhang, Xiaoxia Wu, Conglong Li and Yuxiong He.** *ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers*, NeurIPS 2022. [Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf) · [Pinned source](https://github.com/microsoft/DeepSpeed/tree/f0a9f58c991130c9d6a7370dba37056383c236b0)

DeepSpeed contains related weight quantizers, packing code and inference kernels. The clearest executable example at this revision is an OPT-125M test for quantized weight initialization. It stores grouped low-bit weights, reconstructs them for floating operations and checks a hidden-state difference. That evidence covers one part of the design space. Reproducing ZeroQuant would also require dynamic activation ranges per token and the fused integer computation described in the paper. The distillation variant adds a separate training objective.

**Source boundary.** The checkout is `ptq/codebases/git-clones/microsoft/DeepSpeed/HEAD` at commit `f0a9f58c991130c9d6a7370dba37056383c236b0`. Its README cites the paper ([README.md, L246–L248](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/README.md#L246-L248)), and an earlier MII announcement describes INT8 inference with ZeroQuant ([docs/_posts/2022-10-11-mii.md, L44–L47](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/docs/_posts/2022-10-11-mii.md#L44-L47)). The compression package at this commit explicitly identifies the status of that library.

[deepspeed/compression/__init__.py, L5–L8](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/compression/__init__.py#L5-L8) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
"""Compatibility package for the removed compression library.

Import ``recursive_getattr`` / ``recursive_setattr`` from
``deepspeed.utils.module_utils`` instead. See
```

The remaining helper exports two attribute-access functions ([deepspeed/compression/helper.py, L12–L24](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/compression/helper.py#L12-L24)). This is a **related-component comparison**. It neither recovers the historical implementation from the announcement nor establishes a complete paper reproduction at this pin.

## 1. Separate the paper's three claims

**Main body.** Section 3.2, Eq. (1) ([p. 3](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=3), [p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=4)) uses a symmetric uniform quantizer with signed codes. Figure 2 and Section 4.1 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=5)) motivate two independent changes. Different output rows can have very different weight ranges, so weights get groups chosen with GPU matrix tiles in mind. Token ranges vary even within one layer, so activation extrema are recomputed for each token during inference. The W8A8 setting needs no offline activation calibration.

Section 4.2, Eq. (2) ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=6)) defines the additional layer-by-layer knowledge distillation (LKD) objective. The original and quantized versions of block `k` consume the same prefix output. Their output discrepancy drives updates local to that block. Section 4.3 and Figure 3 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=6), [p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=7)) then address latency. Activation quantization is fused with the producer, while the multiplication applies weight and token scales to integer accumulations before writing floating results.

Section 5 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=7)) distinguishes plain ZeroQuant from ZeroQuant-LKD. In `W4/8`, feed-forward weights use four bits and attention weights use eight. Choosing four bits for an entire model would be a different allocation even if its quantizer used the same arithmetic.

## 2. Start from an actual consumer of the remaining code

The unit test exposes two forms of evidence. A tensor test samples 32,768 groups of 64 values and bounds the mean and maximum reconstruction errors ([tests/unit/inference/quantization/test_intX_quantization.py, L31–L49](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L31-L49)). A separate model test selects ZeRO stage 3, FP16 and the following weight configuration ([tests/unit/inference/quantization/test_intX_quantization.py, L59–L83](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L59-L83)).

[tests/unit/inference/quantization/test_intX_quantization.py, L75–L82](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L75-L82) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
            'weight_quantization': {
                'quantized_initialization': {
                    'num_bits': bits,
                    'group_size': 32,
                    'group_dim': 1,
                    'symmetric': False
                },
            }
```

The fixture supplies four and eight bits in separate runs, including the case whose name mentions only INT4 ([tests/unit/inference/quantization/test_intX_quantization.py, L132–L135](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L132-L135), [tests/unit/inference/quantization/test_intX_quantization.py, L157–L165](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L157-L165)). The model test builds a half-precision reference, uses an all-ones token sequence and attention mask of shape `[1,16]`, then installs the Hugging Face DeepSpeed configuration before loading the second copy ([tests/unit/inference/quantization/test_intX_quantization.py, L105–L114](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L105-L114)).

[tests/unit/inference/quantization/test_intX_quantization.py, L116–L122](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L116-L122) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
    with torch.no_grad():
        dschf = HfDeepSpeedConfig(ds_config)
        model = AutoModel.from_pretrained('facebook/opt-125m', torch_dtype=torch.float16)
        model = model.eval()
        ds_engine = deepspeed.initialize(model=model, config_params=ds_config)[0]
        ds_engine.module.eval()
        model = ds_engine.module
```

The test calls `deepspeed.initialize`. The runtime reads the top-level `weight_quantization` dictionary into `WeightQuantConfig`, whose `quantized_initialization` field is forwarded into the ZeRO initialization context ([deepspeed/runtime/config.py, L596–L597](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/config.py#L596-L597), [deepspeed/inference/config.py, L94–L101](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/config.py#L94-L101), [deepspeed/runtime/zero/partition_parameters.py, L353–L355](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/zero/partition_parameters.py#L353-L355)). The model-library code that enters this context is an external dependency. The following steps describe what the local context does when active.

[deepspeed/runtime/zero/partition_parameters.py, L605–L610](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/zero/partition_parameters.py#L605-L610) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
            if self.quantized_initialization:
                print_rank_0("nn.functional.linear has been overridden with quantized linear version.", force=False)
                torch.nn.functional.linear = wrap_quantized_functional(torch.nn.functional.linear)
                torch.nn.functional.embedding = wrap_quantized_functional(torch.nn.functional.embedding)
                for cls in WEIGHT_QUANTIZATION_LAYERS:
                    cls._load_from_state_dict = wrap_load_from_state_dict(cls._load_from_state_dict)
```

Both linear and embedding functions are wrapped. So are the corresponding class loaders. During module initialization the weight conversion precedes parameter partitioning.

[deepspeed/runtime/zero/partition_parameters.py, L1265–L1268](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/zero/partition_parameters.py#L1265-L1268) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
                if name == 'weight' and self.quantized_initialization and type(module) in WEIGHT_QUANTIZATION_LAYERS:
                    _quantize_param(param, self.quantized_initialization)

                self._zero_init_param(param)
```

The exact-type check selects `nn.Linear` and `nn.Embedding` ([deepspeed/inference/quantization/utils.py, L264–L267](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L264-L267)). Biases fail the name test. The same dictionary reaches both layer types, with no attention versus feed-forward bit split. The separate `zero_quantized_weights` option controls quantized communication of weights during all-gather ([deepspeed/runtime/zero/partition_parameters.py, L1019–L1020](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/zero/partition_parameters.py#L1019-L1020), [deepspeed/runtime/zero/partition_parameters.py, L1451–L1458](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/zero/partition_parameters.py#L1451-L1458)). It answers a different question from the precision used for inference.

## 3. Identify the group, grid and actual storage

**Main body.** Equation (1) and Section 4.1 motivate checking both signedness and granularity. The test's quantizer accepts only asymmetric four- or eight-bit inputs and requires divisibility along the configured dimension ([deepspeed/inference/quantization/utils.py, L48–L58](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L48-L58)). A matrix of shape `[M,K]` becomes `[M,K/32,32]` for the test. Each contiguous 32-value segment within a row gets independent metadata ([deepspeed/inference/quantization/utils.py, L60–L74](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L60-L74)).

[deepspeed/inference/quantization/utils.py, L78–L87](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L78-L87) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
    def _quantize_int8(self, tensor: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        q_range = 2**self.config['num_bits'] - 1
        min_value = tensor.amin(dim=self.config['group_dim'] + 1, keepdim=True)
        max_value = tensor.amax(dim=self.config['group_dim'] + 1, keepdim=True)

        scale = q_range / (max_value - min_value)

        tensor = tensor.sub_(min_value).mul_(scale)
        tensor = tensor_round(tensor_clamp(tensor, 0, q_range)).to(torch.uint8)
        return tensor, scale, min_value
```

The stored `scale` is a multiplier. The integer grid starts at zero, maps the observed minimum to zero and has endpoints 15 or 255. Reconstruction divides by that multiplier and adds the minimum. This offset differs from the signed symmetric quantizer of Eq. (1). A constant group also makes the denominator zero. There is no explicit guard on this path, so a finite intermediate multiplier cannot be assumed for that case.

[deepspeed/inference/quantization/utils.py, L92–L98](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L92-L98) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
        new_data_shape = list(tensor.shape)
        new_data_shape[-1] = new_data_shape[-1] // 2

        data = torch.empty(new_data_shape, dtype=torch.uint8, device=tensor.device)
        data = torch.bitwise_or(tensor[..., 0::2].bitwise_left_shift(4), tensor[..., 1::2])

        return data
```

Two four-bit codes occupy one byte, with the earlier code in the high nibble. The packing method requires an even final dimension ([deepspeed/inference/quantization/utils.py, L89–L90](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L89-L90)). At 32 weights per group in FP16, the raw four-bit payload takes 16 bytes, plus two bytes each for the scale and minimum. That is 5 bits per weight before partition padding, temporary buffers or framework overhead. The same arithmetic gives 9 bits per weight for the eight-bit run.

[deepspeed/inference/quantization/utils.py, L203–L211](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L203-L211) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
    quantized_weight, quant_scale, quant_min = quantizer.quantize(param.data)

    quantized_weight = quantized_weight.view(param.dtype)
    quant_scale = quant_scale.view(param.dtype)
    quant_min = quant_min.view(param.dtype)

    quantized_compat_tensor = concat_to_compat_param(quantized_weight, quant_scale, quant_min)
    param.data = quantized_compat_tensor
    param.deconcat = quantized_compat_tensor.deconcat
```

The dtype views reinterpret the bytes so the code can concatenate the payload and metadata into a single compatible parameter. A closure records shapes and slices for later separation ([deepspeed/inference/quantization/utils.py, L165–L195](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L165-L195)). The parameter also receives quantizer, dequantizer and status attributes ([deepspeed/inference/quantization/utils.py, L213–L215](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L213-L215)). Its apparent dtype alone therefore says little about the storage format.

## 4. Follow the checkpoint into the first floating operator

The loader has to handle a newly initialized parameter and an incoming weight with different layouts. It checks a flag so that nested wrappers can coordinate the conversion ([deepspeed/inference/quantization/utils.py, L233–L244](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L233-L244)).

[deepspeed/inference/quantization/utils.py, L245–L249](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L245-L249) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
            if key in state_dict:
                quantized_weight, quant_scale, quant_min = model.weight.quantizer.quantize(state_dict[key])
                quantized_weight = quantized_weight.view(model.weight.dtype)
                quant_scale = quant_scale.view(model.weight.dtype)
                quant_min = quant_min.view(model.weight.dtype)
```

The loader temporarily replaces the dictionary entry with the concatenated form, calls the wrapped loader and restores the original entry after that call ([deepspeed/inference/quantization/utils.py, L251–L259](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L251-L259)). This handles an ordinary incoming weight. The test never exports the concatenation and reloads it as a self-describing compressed checkpoint.

[deepspeed/inference/quantization/utils.py, L221–L226](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L221-L226) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
    def wrapper(input: Tensor, weight: nn.Parameter, *args, **kwargs) -> Tensor:
        if hasattr(weight, 'weight_quantized') and getattr(weight, 'weight_quantized'):
            quantized_weight, quant_scale, quant_min = weight.deconcat(weight)
            temp_dequantized_weight = weight.dequantizer.dequantize(quantized_weight.view(torch.uint8), quant_scale,
                                                                    quant_min)
            return f(input, temp_dequantized_weight, *args, **kwargs)
```

The wrapper passes the input through unchanged and prepares a temporary floating weight. The general implementation unpacks nibbles where needed, restores the group axis, divides codes by the stored multiplier and adds the minimum ([deepspeed/inference/quantization/utils.py, L133–L162](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L133-L162)). For FP16 on the selected accelerator, with grouping on the last axis and group size divisible by eight, the code can use a compiled dequantizer ([deepspeed/inference/quantization/utils.py, L110–L131](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/quantization/utils.py#L110-L131)).

The INT4 binding explicitly allocates a half-precision tensor of shape `[num_group, group_size]` before launching the kernel ([csrc/quantization/pt_binding.cpp, L83–L101](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/quantization/pt_binding.cpp#L83-L101)). Four bytes produce eight half values. The CUDA unpacker restores the high nibble first ([csrc/quantization/quantize_intX.cu, L177–L189](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/quantization/quantize_intX.cu#L177-L189)).

[csrc/quantization/quantize_intX.cu, L209–L213](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/quantization/quantize_intX.cu#L209-L213) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```cpp
        AccessTypeOut output = int4_to_half(value);
        output = divide<half, 8>()(output, scale);
        output = plus<half, 8>()(output, min_value);

        reinterpret_cast<AccessTypeOut*>(data_out)[idx] = output;
```

INT8 has the same half-output boundary ([csrc/quantization/pt_binding.cpp, L103–L121](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/quantization/pt_binding.cpp#L103-L121), [csrc/quantization/quantize_intX.cu, L254–L265](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/quantization/quantize_intX.cu#L254-L265)). Accelerating this conversion still leaves a reconstructed weight tensor and the original activation as the inputs of the following function. Section 4.3 instead places dequantization after integer accumulation, inside the matrix operation.

## 5. Check whether the other INT8 branch supplies the missing steps

A second route begins at `init_inference`, which creates an inference engine. With kernel injection requested, the engine invokes transformer replacement ([deepspeed/__init__.py, L789–L795](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/__init__.py#L789-L795), [deepspeed/inference/engine.py, L155–L160](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/engine.py#L155-L160), [deepspeed/inference/engine.py, L411–L421](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/engine.py#L411-L421)). This is independent of the OPT initialization test. Two tempting pieces of source require checking their callers.

[deepspeed/inference/engine.py, L517–L520](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/engine.py#L517-L520) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
        if False:  #config.dtype is torch.int8 and self.quantization_scales is None:
            quantizer = WeightQuantization(mlp_extra_grouping=self.mlp_extra_grouping)
            model, self.quantization_scales = quantizer.model_quantize(self.module, self.injection_dict,
                                                                       self.quantize_bits, self.quantize_groups)
```

The runtime helper implements signed group quantization over flattened weights and has special grouping for feed-forward and BERT projections ([deepspeed/runtime/weight_quantizer.py, L21–L32](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/weight_quantizer.py#L21-L32), [deepspeed/runtime/weight_quantizer.py, L110–L130](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/runtime/weight_quantizer.py#L110-L130)). The literal false condition rules out this conversion through `_convert_to_dtype`. Checkpoint loading has a separate path that can pass a quantization request to a loader ([deepspeed/inference/engine.py, L477–L484](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/inference/engine.py#L477-L484)).

The replacement function computes an INT8 flag, constructs `GroupQuantizer` and attaches it to a container before tensor-parallel setup ([deepspeed/module_inject/replace_module.py, L202–L202](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/module_inject/replace_module.py#L202-L202), [deepspeed/module_inject/replace_module.py, L238–L264](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/module_inject/replace_module.py#L238-L264)). This quantizer defaults to one group per first-axis index and uses a signed scale based on maximum absolute value ([deepspeed/module_inject/replace_module.py, L42–L59](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/module_inject/replace_module.py#L42-L59)).

[deepspeed/module_inject/replace_module.py, L60–L65](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/module_inject/replace_module.py#L60-L65) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
        input_min = torch.min(input_flat, dim=1, keepdim=True)[0].float()
        input_max = torch.max(input_flat, dim=1, keepdim=True)[0].float()
        scale = torch.max(input_min.abs(), input_max.abs()) * 2.0 / (q_range)
        input_flat = (input_flat / scale).round().clamp(-q_range // 2, q_range // 2 - 1)
        inputs_q = input_flat.reshape(inputs.shape).to(torch.int8).contiguous()
        out = torch.nn.Parameter(inputs_q, requires_grad=False)
```

Its nominal grid is closer to Eq. (1) than the asymmetric OPT utility. But the base container's method for applying it to attention and feed-forward matrices ([deepspeed/module_inject/containers/base.py, L210–L223](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/module_inject/containers/base.py#L210-L223)) has a disabled call in the tensor-parallel setup.

[deepspeed/module_inject/containers/base.py, L234–L236](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/module_inject/containers/base.py#L234-L236) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
        # Apply weight quantization
        # TODO(cmikeh2): Re-enable this once verified
        #self.apply_weight_quantization()
```

Construction alone cannot establish that this routine supplied quantized weights to the next kernel. The operator can still be inspected conditionally, given INT8 weights and their scales.

## 6. Inspect the operands of the QKV multiplication

For LayerNorm and an INT8 configuration, the compiled Python binding selects `qkv_gemm_fp16` when available and forwards the weight scale and INT8 flag ([deepspeed/ops/transformer/inference/op_binding/qkv_gemm.py, L19–L33](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/ops/transformer/inference/op_binding/qkv_gemm.py#L19-L33), [deepspeed/ops/transformer/inference/op_binding/qkv_gemm.py, L80–L87](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/deepspeed/ops/transformer/inference/op_binding/qkv_gemm.py#L80-L87)). The C++ registration instantiates the FP16 entry with `__half`, and the entry calls `qkv_unfused_cublas` ([csrc/transformer/inference/csrc/pt_binding.cpp, L1848–L1848](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/transformer/inference/csrc/pt_binding.cpp#L1848-L1848), [csrc/transformer/inference/csrc/pt_binding.cpp, L1884–L1885](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/transformer/inference/csrc/pt_binding.cpp#L1884-L1885), [csrc/transformer/inference/csrc/pt_binding.cpp, L846–L880](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/transformer/inference/csrc/pt_binding.cpp#L846-L880)).

[csrc/transformer/inference/csrc/pt_binding.cpp, L739–L743](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/transformer/inference/csrc/pt_binding.cpp#L739-L743) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```cpp
    ds_layer_norm_internal<T>(workspace, input, gamma, beta, epsilon);

    if (q_int8) {
        quantized_gemm<T>(
            output.data_ptr(), workspace, weight, q_scale, q_scale.size(0), bsz, input.size(2));
```

The helper receives a floating normalization workspace. Its INT8 branch calls a routine named `quantized_gemm`. The order of operations inside that routine determines the actual precision.

[csrc/transformer/inference/csrc/pt_binding.cpp, L692–L697](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/transformer/inference/csrc/pt_binding.cpp#L692-L697) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```cpp
    auto tmp = torch::empty(weight.sizes(), options);
    T* weight16 = (T*)tmp.data_ptr();
    launch_dequantize(weight16,
                      (int8_t*)weight.data_ptr(),
                      (float*)qscale.data_ptr(),
                      weight.size(0),
```

The temporary tensor is half precision. The following cuBLAS call takes `weight16` and the input pointer as its operands ([csrc/transformer/inference/csrc/pt_binding.cpp, L687–L714](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/csrc/transformer/inference/csrc/pt_binding.cpp#L687-L714)). There is no per-token min/max reduction, activation code tensor or joint rescaling of INT32 accumulations along this branch. This observation applies to the inspected binding, without assuming every DeepSpeed backend follows it. Even the paper's GPT-NeoX exception in Section 5.4 ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=9)) retains INT8 activations outside the sensitive self-attention input.

## 7. Interpret what the test can establish

[tests/unit/inference/quantization/test_intX_quantization.py, L124–L129](https://github.com/microsoft/DeepSpeed/blob/f0a9f58c991130c9d6a7370dba37056383c236b0/tests/unit/inference/quantization/test_intX_quantization.py#L124-L129) · commit `f0a9f58c991130c9d6a7370dba37056383c236b0`

```python
    output = model(input_ids=input_ids, attention_mask=attention_mask)

    mean_diff = torch.mean(torch.abs(output.last_hidden_state - ref_output.last_hidden_state))

    # This threshold value is emperically selected.
    assert mean_diff < 0.4, f'Numeric error exceed threshold, relative error {mean_diff} (threshold 0.4)'
```

The test computes **mean absolute difference** despite the error message calling it relative. The comparison concerns a final hidden state for one fixed example. It does not update a quantized block against the original block on a shared prefix as Eq. (2) requires. The use of unlabeled inputs alone is insufficient evidence for LKD. Section 5.6 ([p. 10](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=10)) varies the input source while retaining the blockwise optimization.

**Verification limits.** The pin supplies related grouped weight arithmetic, storage and inference code. This inspection found no connected recipe for the 2022 token-wise activation scheme, fused W8A8 computation and optional LKD training. The test assertions are source evidence only. No downloaded code, compiled kernels, model tests, GLUE results or Table 6 latency measurements ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2022/file/adf7fa39d65e2983d724ff7da57f00ac-Paper-Conference.pdf#page=9)) were executed or reproduced.
