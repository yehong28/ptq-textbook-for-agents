# GPTAQ | Asymmetric calibration, from paired inputs to inference

**Yuhang Li, Ruokai Yin, Donghyun Lee, Shiting Xiao and Priyadarshini Panda.** *GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration*, ICML 2025, arXiv 2504.02692v3. [Paper](https://arxiv.org/pdf/2504.02692v3) · [Proceedings record](https://proceedings.mlr.press/v267/li25dn.html)

GPTAQ chooses decoded weights $Q$ so that a layer receiving the activations of a partly quantized network produces the output of the corresponding floating-point layer. It runs the same calibration tokens through two prefixes, accumulates their input mismatch, and feeds that mismatch into each column’s rounding update. The matrices fitted for this correction are discarded after calibration.

**Execution path.** This entry repeats the QuaRot/Llama example used in the earlier GPTAQ preview. The entry point is `fake_quant/run_llama.sh`, which invokes `fake_quant/main.py` from that directory. The source is `Intelligent-Computing-Lab-Panda/GPTAQ`, checkout `ptq/codebases/git-clones/Intelligent-Computing-Lab-Panda/GPTAQ/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`, exact HEAD **`d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`**. All code blocks are literal spans of that Git object. [Pinned source tree](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/tree/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced)

**Reading order.** Steps 1–9 prepare the model, its quantizers and its calibration tokens. Steps 10–13 obtain the paired statistics. Steps 14–21 fit the weight grid and run the solver. Steps 22–24 propagate the fitted weights, describe the optional checkpoint and produce inference logits.

**Notation.** $W$ has $m$ output rows and $n$ input columns. $X$ holds student inputs and $\widetilde X$ holds teacher inputs, each $n\times k$, with matching token positions in their columns. $D=(\widetilde X-X)X^\top$. The paper’s $L$ is lower triangular. The solver’s final `Hinv` variable is the upper factor $U=L^\top$. The residual-stream rotation has a separate name, $S$, below. All implementation slices have exclusive right endpoints. Algorithm 1 on p. 5 has no printed line numbers, so each reference identifies the particular operation in that algorithm.

## 1. Select the asymmetric objective and the executable recipe

**Main body.** §4 Eq. (4) minimizes $\|(w+\Delta w)X-w\widetilde X\|_F^2$ with $\Delta w=\hat w-w$. §4.1 Eq. (5) writes the same error as $\|\Delta w X-r\|_F^2$ with $r=w(\widetilde X-X)$. Teacher and student can differ because of earlier weights and because the current linear input is rounded. §5.1 enables activation quantization during weight calibration. §5.3 includes a W4A4 QuaRot/Llama configuration. [Main body, p. 3](https://arxiv.org/pdf/2504.02692v3#page=3)

**Released code.**

[fake_quant/run_llama.sh, L6–L22](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/run_llama.sh#L6-L22) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```bash
python main.py --model meta-llama/Meta-Llama-3-8B  \
 --w_bits 4 \
 --w_groupsize -1 \
 --w_clip \
 --a_bits 4 \
 --v_bits 16 \
 --k_bits 16 \
 --k_asym \
 --v_asym \
 --w_asym \
 --a_asym \
 --a_clip_ratio 0.9 \
 --k_clip_ratio 0.95 \
 --v_clip_ratio 0.95 \
 --asym_calibrate \
 --enable_aq_calibration \
 --rotate
```

[fake_quant/main.py, L99–L103](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L99-L103) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    if args.enable_aq_calibration:
        add_aq(model, args)

    if args.w_bits < 16:
        save_dict = {}
```

[fake_quant/main.py, L111–L121](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L111-L121) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        elif not args.w_rtn: # GPTQ Weight Quantization
            assert "llama" in args.model, "Only llama is supported for GPTQ!"
            
            trainloader = data_utils.get_loaders(
                args.cal_dataset, nsamples=args.nsamples,
                seed=args.seed, model=args.model,
                seqlen=model.seqlen, eval_mode=False
            )
            if args.asym_calibrate:
                quantizers = gptaq_utils.gptaq_fwrd(model, trainloader, utils.DEV, args)
                save_dict["w_quantizers"] = quantizers
```

With these switches the script enters `gptaq_fwrd` with input quantization already configured. The key and value bit counts refer to cache-related quantizers. The K and V **projection weights** still receive four bits. The solver represents the layer objective through two input statistics in step 13.

**Comparison.** Matches the teacher target and activation-first order. The shell command selects one of the language-model configurations in §5.3.

## 2. Load the pretrained network and establish its arithmetic

**Main body.** §5.1 names Hugging Face and PyTorch. §5.3 identifies the Llama family and 2,048-token sequences. These sections leave the loading dtype, library versions, random seed and matrix-multiply precision switches unspecified. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/requirements.txt, L1–L7](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/requirements.txt#L1-L7) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```text
transformers==4.38.0
torch==2.2.1
sentencepiece==0.2.0
wandb==0.16.3
huggingface-hub==0.20.3
accelerate==0.27.2
datasets==2.17.1
```

[fake_quant/utils.py, L25–L28](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L25-L28) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
# These flags disable using TensorFloat-32 tensor cores (to avoid numerical issues)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
```

[fake_quant/utils.py, L78](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L78) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    parser.add_argument('--seed', type=int, default=0, help='Random Seed for HuggingFace and PyTorch')
```

[fake_quant/main.py, L70–L77](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L70-L77) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    transformers.set_seed(args.seed)
    model = model_utils.get_model(args.model, args.hf_token)
    model.eval()

    # Rotate the weights
    if args.rotate:
        rotation_utils.fuse_layer_norms(model)
        rotation_utils.rotate_model(model, args)
```

[fake_quant/model_utils.py, L41–L50](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/model_utils.py#L41-L50) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def get_llama(model_name, hf_token):
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    model = transformers.LlamaForCausalLM.from_pretrained(model_name, torch_dtype='auto',
                                                          use_auth_token=hf_token,
                                                          low_cpu_mem_usage=True)
    model.seqlen = 2048
    logging.info('---> Loading {} Model with seq_len: {}'.format(model_name, model.seqlen))
    return model
```

Seed the framework before loading the model or drawing rotation signs. The loader skips three initializers, asks the checkpoint for its native dtype, fixes the calibration sequence length, then puts the model in evaluation mode. The solver later promotes its weight copy and statistics to FP32. TF32 is disabled. The named pretrained checkpoint is an input to this procedure.

**Comparison.** Matches the named model family, software stack and window length. The release fixes the load and arithmetic choices above.

## 3. Center embeddings and fold each normalization gain into its consumers

**Main body.** §5.3 names QuaRot incoherence processing. It gives no equation for centering the embedding table, folding normalization gains or implementing RMS normalization. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/rotation_utils.py, L16–L20](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L16-L20) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        linear_dtype = linear.weight.dtype

        # Calculating new weight and bias
        W_ = linear.weight.data.double()
        linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)
```

[fake_quant/rotation_utils.py, L52–L54](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L52-L54) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    for W in model_utils.get_embeddings(**kwargs):
        W_ = W.weight.data.double()
        W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)
```

[fake_quant/rotation_utils.py, L62–L64](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L62-L64) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        if model_type == model_utils.LLAMA_MODEL:
            fuse_ln_linear(layer.post_attention_layernorm, [layer.mlp.up_proj, layer.mlp.gate_proj])    
            fuse_ln_linear(layer.input_layernorm, [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj])
```

[fake_quant/rotation_utils.py, L78–L85](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L78-L85) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    fuse_ln_linear(model_utils.get_pre_head_layernorm(**kwargs), [model_utils.get_lm_head(**kwargs)])
    
    model_utils.replace_modules(
        model,
        transformers.models.llama.modeling_llama.LlamaRMSNorm if model_type == model_utils.LLAMA_MODEL else torch.nn.LayerNorm,
        lambda _: model_utils.RMSN(model.config.hidden_size),
        replace_layers=False,
    )
```

[fake_quant/model_utils.py, L171–L183](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/model_utils.py#L171-L183) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def __init__(self, mean_dim: int, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.mean_dim = mean_dim
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        if x.dtype == torch.float16:
            x = x.to(torch.float32)
        variance = x.pow(2).sum(-1, keepdim=True) / self.mean_dim
        x = x * torch.rsqrt(variance + self.eps)
        return x.to(input_dtype)
```

Subtract each vocabulary row’s mean over hidden features in FP64 and cast back. Multiply the input columns of Q/K/V by the input norm’s learned gain, the input columns of up/gate by the post-attention gain, and the vocabulary head’s columns by the final gain. Each fold multiplies in FP64 and stores in the weight dtype. Llama RMSNorm has no affine bias to fold. The replacement uses the configured hidden width as the divisor, an epsilon of 1e−5 and no learned multiplier in `forward`. It promotes FP16 inputs to FP32 for the RMS calculation. Other input dtypes take the branch visible above.

**Comparison.** The main body specifies preprocessing by name. The code supplies the operations that define the floating-point teacher as well as the starting student.

## 4. Draw one residual-stream basis and apply it on the correct side

**Main body.** §5.3 selects a finetuning-free QuaRot transform for this configuration. The GPTAQ main body supplies no rotation generator, seed or operand order. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/utils.py, L90–L94](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L90-L94) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    parser.add_argument('--rotate_mode', type=str, default='hadamard', choices=['hadamard', 'random'])
    parser.add_argument('--rotation_seed', type=int, default=-1,
                        help='Random Seed for generating random matrix!!')
    parser.add_argument('--fp32_had', action=argparse.BooleanOptionalAction, default=False,
                        help='Apply Hadamard rotation in FP32 (default: False)')
```

[fake_quant/rotation_utils.py, L107–L111](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L107-L111) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def get_orthogonal_matrix(size, mode, device=utils.DEV):
    if mode == 'random':
        return random_orthogonal_matrix(size, device)
    elif mode == 'hadamard':
        return random_hadamard_matrix(size, device)
```

[fake_quant/rotation_utils.py, L230–L236](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L230-L236) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def rotate_model(model, args):
    Q = get_orthogonal_matrix(model.config.hidden_size,
                                                args.rotate_mode)
    config = model.config
    num_heads = config.num_attention_heads
    model_dim = config.hidden_size
    head_dim = model_dim // num_heads
```

[fake_quant/rotation_utils.py, L239–L250](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L239-L250) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    model_type = model_utils.model_type_extractor(model)
    rotate_embeddings(model, Q)
    rotate_head(model, Q)
    utils.cleanup_memory()
    layers = model_utils.get_transformer_layers(model, 
                                                model_type=model_type)
    for idx, layer in enumerate(tqdm.tqdm(layers, unit="layer", desc="Rotating")):
        rotate_attention_inputs(layers[idx], Q, model_type)
        rotate_attention_output(layers[idx], Q, model_type)
        rotate_mlp_input(layers[idx], Q, model_type)
        rotate_mlp_output(layers[idx], Q, model_type)
        rotate_ov_proj(layers[idx], model_type, num_heads, head_dim)
```

[fake_quant/hadamard_utils.py, L58–L69](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L58-L69) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def matmul_hadU(X, transpose=False):
    n = X.shape[-1]
    hadK, K = get_hadK(n, transpose)
    input = X.clone().view(-1, n, 1)
    output = input.clone()
    while input.shape[1] > K:
        input = input.view(input.shape[0], input.shape[1] // 2, 2, input.shape[2])
        output = output.view(input.shape)
        output[:, :, 0, :] = input[:, :, 0, :] + input[:, :, 1, :]
        output[:, :, 1, :] = input[:, :, 0, :] - input[:, :, 1, :]
        output = output.view(input.shape[0], input.shape[1], -1)
        (input, output) = (output, input)
```

[fake_quant/hadamard_utils.py, L79](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L79) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    return input.view(X.shape) / torch.tensor(n).sqrt()
```

[fake_quant/hadamard_utils.py, L85–L90](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L85-L90) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def random_hadamard_matrix(size, device):
    # See https://cornell-relaxml.github.io/quip-sharp/ , Section "Randomized Hadamard Transformation"
    Q = torch.randint(low=0, high=2, size=(size,)).to(torch.float64)
    Q = Q * 2 - 1
    Q = torch.diag(Q)
    return matmul_hadU(Q).to(device)
```

[fake_quant/rotation_utils.py, L120–L123](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L120-L123) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    for W in model_utils.get_embeddings(model, model_type):
        dtype = W.weight.data.dtype
        W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)
```

[fake_quant/rotation_utils.py, L128–L131](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L128-L131) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    for W in [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]:
        dtype = W.weight.dtype
        W_ = W.weight.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)
```

[fake_quant/rotation_utils.py, L142–L147](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L142-L147) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)
```

[fake_quant/rotation_utils.py, L157–L160](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L157-L160) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    for W in mlp_inputs:
        dtype = W.weight.dtype
        W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
        W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)
```

[fake_quant/rotation_utils.py, L170–L176](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L170-L176) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)
    apply_exact_had_to_linear(W, had_dim=-1, output=False) #apply exact (inverse) hadamard on the weights of mlp output
    if W.bias is not None:
        b = W.bias.data.to(device=utils.DEV, dtype=torch.float64)
        W.bias.data = torch.matmul(Q.T, b).to(device="cpu", dtype=dtype)
```

[fake_quant/rotation_utils.py, L211–L214](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L211-L214) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    W = model_utils.get_lm_head(model, model_type=model_utils.model_type_extractor(model))
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(W_, Q).to(device="cpu", dtype=dtype)
```

Let $S$ denote the code’s rotation matrix named `Q`. Draw signs with CPU `torch.randint` from the seeded generator in its state after model loading, form their diagonal and apply the normalized Hadamard transform along its last axis. For the power-of-two hidden width, the transform recursively takes adjacent sums and differences and divides by $\sqrt n$. One $S$ serves the entire model. Right-multiply embeddings, vocabulary head, Q/K/V projections and up/gate weights by $S$. Left-multiply output and down projections by $S^\top$, including their biases if present. These products use FP64 and write back in the incoming weight dtype. The order of additional Hadamard operations on down, V and O matters because each write casts back. The generator receives no separate rotation seed.

**Comparison.** The paper and code select the same family of preprocessing. The code fixes a sign draw, one shared basis, and distinct input-side and output-side multiplications.

## 5. Transform the MLP bottleneck and attention value/output weights

**Main body.** §5.3 names the rotation method. The main body does not specify how the intermediate dimension and the value heads are transformed. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/rotation_utils.py, L170–L173](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L170-L173) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    dtype = W.weight.data.dtype
    W_ = W.weight.data.to(device=utils.DEV, dtype=torch.float64)
    W.weight.data = torch.matmul(Q.T, W_).to(device="cpu", dtype=dtype)
    apply_exact_had_to_linear(W, had_dim=-1, output=False) #apply exact (inverse) hadamard on the weights of mlp output
```

[fake_quant/rotation_utils.py, L216–L219](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L216-L219) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def rotate_ov_proj(layer, model_type, head_num, head_dim):
    v_proj = layer.self_attn.v_proj
    if model_type == model_utils.LLAMA_MODEL:
        o_proj = layer.self_attn.o_proj
```

[fake_quant/rotation_utils.py, L225–L226](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/rotation_utils.py#L225-L226) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    apply_exact_had_to_linear(v_proj, had_dim=head_dim, output=True)
    apply_exact_had_to_linear(o_proj, had_dim=-1, output=False)
```

[fake_quant/hadamard_utils.py, L35–L38](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L35-L38) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    elif n % 28 == 0: #llama-3 up
        assert (is_pow2(n // 28))
        K = 28
        hadK = get_had28().T if transpose else get_had28()
```

[fake_quant/hadamard_utils.py, L51–L55](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L51-L55) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    else:
        assert (is_pow2(n))
        K = 1

    return hadK, K
```

[fake_quant/hadamard_utils.py, L92–L101](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L92-L101) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def matmul_hadU_cuda(X, hadK, K):
    n = X.shape[-1]
    if K == 1:
        return fast_hadamard_transform.hadamard_transform(X.contiguous(), 1.0/torch.tensor(n).sqrt()) 
    # if transpose:
    #     hadK = hadK.T.contiguous()
    input = X.view(-1, K, n // K)
    input = fast_hadamard_transform.hadamard_transform(input.contiguous(), 1.0/torch.tensor(n).sqrt())
    input = hadK.to(input.device).to(input.dtype) @ input
    return input.reshape(X.shape)
```

[fake_quant/hadamard_utils.py, L115–L121](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L115-L121) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    W_ = module.weight.data
    dtype = W_.dtype
    dev = W_.device
    init_shape = W_.shape
    W_ = W_.float().cuda()
    
    if had_dim == -1:
```

[fake_quant/hadamard_utils.py, L125–L136](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L125-L136) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        if not output:
            had_K, K = get_hadK(in_features)
            W_ = matmul_hadU_cuda(W_, had_K, K)
    else:
        # Apply Hadamard to the last had_dim chunks of the weights
        if output:
            W_ = W_.t()
            transposed_shape = W_.shape
            W_ = fast_hadamard_transform.hadamard_transform(
                W_.reshape(-1, transposed_shape[-1]//had_dim, had_dim), 
                scale=1/math.sqrt(had_dim)
                ).reshape(transposed_shape).t()
```

[fake_quant/hadamard_utils.py, L141](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L141) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    module.weight.data = W_.to(device=dev, dtype=dtype)
```

The down projection receives a transform on all its input features after its residual-basis rotation. The value projection receives a transform on each head’s output coordinates: transpose the weight, reshape contiguous head-width chunks, transform the last axis with scale $1/\sqrt{d_{\rm head}}$, restore shape and transpose back. The attention output projection receives a full transform of its input axis. The additional weight transforms start in FP32 on CUDA and return to the previous device and dtype. For a power-of-two full width the CUDA helper uses one scaled Walsh–Hadamard transform. For the Llama-3 MLP intermediate width of $14{,}336=28\cdot512$, first transform each 512-wide group with scale $1/\sqrt{14336}$, then left-multiply the 28 groups by the fixed sign matrix. The same literal matrix is used online. Its row and column order determine the quantized weights.

<details>
<summary>Exact 28 × 28 sign matrix used by the down projection</summary>

[fake_quant/hadamard_utils.py, L277–L389](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/hadamard_utils.py#L277-L389) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def get_had28():
    return torch.FloatTensor([
        [
            +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, -1, +1, +1, +1, +1, +1, +1,
            +1, +1, +1, +1, +1, +1, +1],
        [
            +1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, +1, -1, +1, -1, +1, +1, -1, -1,
            -1, -1, +1, +1, -1, +1
        ],
        [
            +1, +1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, +1, -1, +1, -1, +1, +1,
            -1, -1, -1, -1, +1, +1, -1
        ],
        [
            +1, -1, +1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, +1, -1, +1, -1, +1, -1, +1,
            +1, -1, -1, -1, -1, +1, +1
        ],
        [
            +1, +1, -1, +1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, +1, -1, +1, -1, +1, -1,
            +1, +1, -1, -1, -1, -1, +1
        ],
        [
            +1, +1, +1, -1, +1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, +1, -1, +1, -1, +1,
            -1, +1, +1, -1, -1, -1, -1
        ],
        [
            +1, -1, +1, +1, -1, +1, +1, +1, -1, +1, +1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1,
            +1, -1, +1, +1, -1, -1, -1
        ],
        [
            +1, -1, -1, +1, +1, -1, +1, +1, +1, -1, +1, +1, -1, -1, +1, -1, -1, +1, +1, -1, +1,
            -1, +1, -1, +1, +1, -1, -1
        ],
        [
            +1, -1, -1, -1, +1, +1, -1, +1, +1, +1, -1, +1, +1, -1, +1, -1, -1, -1, +1, +1, -1,
            +1, -1, +1, -1, +1, +1, -1
        ],
        [
            +1, -1, -1, -1, -1, +1, +1, -1, +1, +1, +1, -1, +1, +1, +1, -1, -1, -1, -1, +1, +1,
            -1, +1, -1, +1, -1, +1, +1
        ],
        [
            +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, +1, +1, -1, +1, +1, +1, -1, -1, -1, -1, +1,
            +1, -1, +1, -1, +1, -1, +1
        ],
        [
            +1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, +1, +1, -1, +1, +1, +1, -1, -1, -1, -1,
            +1, +1, -1, +1, -1, +1, -1
        ],
        [
            +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, +1, +1, +1, -1, +1, +1, -1, -1, -1,
            -1, +1, +1, -1, +1, -1, +1
        ],
        [
            +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, +1, +1, +1, -1, +1, +1, -1, -1,
            -1, -1, +1, +1, -1, +1, -1
        ],
        [
            -1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1
        ],
        [
            +1, -1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, -1, -1, -1, +1, -1, -1, +1,
            +1, +1, +1, -1, -1, +1, -1
        ],
        [
            +1, +1, -1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, -1, -1, -1, -1, +1, -1, -1,
            +1, +1, +1, +1, -1, -1, +1
        ],
        [
            +1, -1, +1, -1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, -1, -1, -1, +1, -1,
            -1, +1, +1, +1, +1, -1, -1
        ],
        [
            +1, +1, -1, +1, -1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, -1, +1, -1, -1, -1, +1,
            -1, -1, +1, +1, +1, +1, -1
        ],
        [
            +1, +1, +1, -1, +1, -1, +1, -1, +1, +1, -1, -1, -1, -1, -1, -1, -1, +1, -1, -1, -1,
            +1, -1, -1, +1, +1, +1, +1
        ],
        [
            +1, -1, +1, +1, -1, +1, -1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, -1, +1, -1, -1,
            -1, +1, -1, -1, +1, +1, +1
        ],
        [
            +1, -1, -1, +1, +1, -1, +1, -1, +1, -1, +1, +1, -1, -1, -1, +1, +1, -1, -1, +1, -1,
            -1, -1, +1, -1, -1, +1, +1
        ],
        [
            +1, -1, -1, -1, +1, +1, -1, +1, -1, +1, -1, +1, +1, -1, -1, +1, +1, +1, -1, -1, +1,
            -1, -1, -1, +1, -1, -1, +1
        ],
        [
            +1, -1, -1, -1, -1, +1, +1, -1, +1, -1, +1, -1, +1, +1, -1, +1, +1, +1, +1, -1, -1,
            +1, -1, -1, -1, +1, -1, -1
        ],
        [
            +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, -1, +1, -1, +1, -1, -1, +1, +1, +1, +1, -1,
            -1, +1, -1, -1, -1, +1, -1
        ],
        [
            +1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, -1, +1, -1, -1, -1, -1, +1, +1, +1, +1,
            -1, -1, +1, -1, -1, -1, +1
        ],
        [
            +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, -1, +1, -1, +1, -1, -1, +1, +1, +1,
            +1, -1, -1, +1, -1, -1, -1
        ],
        [
            +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, +1, -1, +1, -1, -1, -1, +1, -1, -1, +1, +1,
            +1, +1, -1, -1, +1, -1, -1
        ]])
```

</details>

**Comparison.** The main body leaves head axes, constants and casts open. They determine the basis in which the grid is fitted.

## 6. Wrap the linears and rotate their live inputs

**Main body.** §5.3 prescribes rotated-model quantization. §5.1 applies quantization to linear input activations. Neither section defines the placement of the runtime transforms inside the linear wrapper. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/main.py, L80–L95](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L80-L95) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        quant_utils.add_actquant(model) #Add Activation Wrapper to the model
        qlayers = quant_utils.find_qlayers(model)
        for name in qlayers:
            if 'down_proj' in name:
                had_K, K = hadamard_utils.get_hadK(model.config.intermediate_size)
                qlayers[name].online_full_had = True
                qlayers[name].had_K = had_K
                qlayers[name].K = K
                qlayers[name].fp32_had = args.fp32_had
            if 'o_proj' in name:
                had_K, K = hadamard_utils.get_hadK(model.config.num_attention_heads)
                qlayers[name].online_partial_had = True
                qlayers[name].had_K = had_K
                qlayers[name].K = K
                qlayers[name].had_dim = model.config.hidden_size//model.config.num_attention_heads
                qlayers[name].fp32_had = args.fp32_had
```

[fake_quant/quant_utils.py, L189–L203](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L189-L203) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def __init__(self, module:torch.nn.Linear):
        super(ActQuantWrapper, self).__init__()
        assert isinstance(module, torch.nn.Linear)
        self.module = module
        self.weight = module.weight
        self.bias = module.bias
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()
        self.register_buffer('had_K', torch.tensor(0))
        self._buffers['had_K'] = None
        self.K = 1
        self.online_full_had = False
        self.online_partial_had = False
        self.had_dim = 0
        self.fp32_had = False
```

[fake_quant/quant_utils.py, L367–L375](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L367-L375) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def add_actquant(module, name='', layers=[torch.nn.Linear,
                                          ActQuantWrapper,
                                          transformers.models.falcon.modeling_falcon.FalconLinear]):
    if isinstance(module, ActQuantWrapper):
        return
    for attr in dir(module):
        tmp = getattr(module, attr)
        if type(tmp) in layers:
            setattr(module, attr, ActQuantWrapper(tmp))
```

[fake_quant/quant_utils.py, L392–L393](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L392-L393) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    for name1, child in module.named_children():
        add_actquant(child, name + '.' + name1 if name != '' else name1, layers)
```

[fake_quant/quant_utils.py, L216–L225](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L216-L225) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def forward(self, x):
        x_dtype = x.dtype

        # Rotate, if needed
        if self.online_full_had:
            
            if self.fp32_had: # Full Hadamard in FP32
                x = hadamard_utils.matmul_hadU_cuda(x.float(), self.had_K, self.K).to(x_dtype)
            else: # Full Hadamard in FP16
                x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)
```

[fake_quant/quant_utils.py, L233–L236](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L233-L236) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            init_shape = x.shape
            if self.K == 1:
                x = fast_hadamard_transform.hadamard_transform(x.reshape(-1, init_shape[-1]//self.had_dim, self.had_dim).transpose(1, 2),
                                                               scale=1/math.sqrt(init_shape[-1]//self.had_dim)).transpose(1, 2)
```

[fake_quant/quant_utils.py, L240–L249](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L240-L249) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            if self.fp32_had:
                x = x.to(x_dtype)
            x = x.reshape(init_shape)

        if self.quantizer.bits < 16: #Quantize, if needed
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)
```

Each target linear remains accessible as `.module`. Its wrapper aliases its weight and bias and carries distinct input and output quantizers. Down inputs take the same full-width transform as the down weights. For O, reshape to `(token, head, coordinate)`, transpose the head axis to the end, apply a normalized transform across heads, transpose back and restore the original shape. V has already transformed the within-head coordinates. The script leaves `fp32_had` false, so these live transforms receive the input dtype. Both teacher and student run the online transforms. The inner linear hook therefore observes a feature in the same basis as its stored weight.

**Comparison.** Matches rotated quantization at the method level. The release places the live transform before input rounding and before the inner linear observes its argument.

## 7. Assign input, output and cache precision

**Main body.** §5.1 prescribes per-token asymmetric input quantization with clipping ratio 0.9. §5.3 specifies W4A4. It does not enumerate per-module wrapper exceptions or the cache gates for this launch. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/utils.py, L100–L101](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L100-L101) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    parser.add_argument('--a_groupsize', type=int, default=-1, 
                        help='Groupsize for activation quantization. Note that this should be the same as w_groupsize')
```

[fake_quant/utils.py, L135–L136](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L135-L136) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    parser.add_argument('--int8_down_proj', action=argparse.BooleanOptionalAction, default=False,
                        help='Use INT8 for Down Projection! If this set, both weights and activations of this layer will be in INT8')
```

[fake_quant/main.py, L14–L26](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L14-L26) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def add_aq(model, args):
    # Add Input Quantization
    if args.a_bits < 16 or args.v_bits < 16:
        qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
        down_proj_groupsize = -1
        if args.a_groupsize > 0 and "llama" in args.model:
            down_proj_groupsize = utils.llama_down_proj_groupsize(model, args.a_groupsize)

        for name in qlayers:
            layer_input_bits = args.a_bits
            layer_groupsize = args.a_groupsize
            layer_a_sym = not(args.a_asym)
            layer_a_clip = args.a_clip_ratio
```

[fake_quant/main.py, L28–L45](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L28-L45) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            if 'v_proj' in name and args.v_bits < 16: #Set the v_proj precision
                qlayers[name].out_quantizer.configure(bits=args.v_bits,
                                              groupsize=args.v_groupsize,
                                              sym=not(args.v_asym),
                                              clip_ratio=args.v_clip_ratio)

            if 'lm_head' in name: #Skip lm_head quantization
                layer_input_bits = 16

            if 'down_proj' in name:  #Set the down_proj precision
                if args.int8_down_proj:
                    layer_input_bits = 8
                layer_groupsize = down_proj_groupsize

            qlayers[name].quantizer.configure(bits=layer_input_bits,
                                              groupsize=layer_groupsize,
                                              sym=layer_a_sym,
                                              clip_ratio=layer_a_clip)
```

[fake_quant/main.py, L47–L51](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L47-L51) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    if args.k_bits < 16:
        if args.k_pre_rope:
            raise NotImplementedError("Pre-RoPE quantization is not supported yet!")
        else:
            rope_function_name = model_utils.get_rope_function_name(model)
```

[fake_quant/quant_utils.py, L89–L92](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L89-L92) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(1))
        self.register_buffer('zero', torch.zeros(1))
        self.bits = 16
```

[fake_quant/quant_utils.py, L113–L119](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L113-L119) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def configure(self, bits, groupsize=-1, sym=False, clip_ratio=1.0):
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = bits
        self.groupsize = groupsize
        self.sym = sym
        self.clip_ratio = clip_ratio
        assert self.clip_ratio <= 1 and self.clip_ratio > 0, 'Clip ratio should be in (0, 1]'
```

Set each decoder linear’s input to four asymmetric bits, an ungrouped last dimension and clip 0.9. `down_proj` also uses four bits because the INT8 override is off. The vocabulary head keeps its input at 16. With V bits set to 16 the V-output quantizer stays at its pass-through default. With K bits set to 16 the release never installs the extra key/rotary-position wrapper. Thus neither of the shell script’s 0.95 cache clip ratios participates. Decoder Q/K/V inputs still take the four-bit input quantizer.

**Comparison.** Matches the per-token W4A4 input recipe. The precision gates explain which tensors in that model actually pass through a quantizer.

## 8. Fit and immediately decode one activation grid per token

**Main body.** §5.1 specifies the axis choice, asymmetric grid and clip ratio. It gives no equation for the zero point, endpoint treatment, zero-token fallback or rounding order. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/quant_utils.py, L12–L16](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L12-L16) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    else:
        maxq = torch.tensor(2**bits - 1)
        minq = 0

    return minq, maxq
```

[fake_quant/quant_utils.py, L143–L152](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L143-L152) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def find_params(self, x):
        if self.bits == 16:
            return

        dev = x.device
        self.maxq = self.maxq.to(dev)

        init_shape = x.shape

        if self.groupsize > 0:
```

[fake_quant/quant_utils.py, L158–L162](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L158-L162) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        reshaped_x = x.reshape((-1, x.shape[-1]))

        tmp = torch.zeros(reshaped_x.shape[0], device=dev)
        xmin = torch.minimum(reshaped_x.min(1)[0], tmp) * self.clip_ratio
        xmax = torch.maximum(reshaped_x.max(1)[0], tmp) * self.clip_ratio
```

[fake_quant/quant_utils.py, L170–L178](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L170-L178) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

            self.scale = self.scale.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
            self.zero = self.zero.unsqueeze(1).repeat(1, reshaped_x.shape[-1]).reshape(init_shape)
```

[fake_quant/quant_utils.py, L18–L28](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L18-L28) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero

def asym_dequant(q, scale, zero):
    return scale * (q - zero)

def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))
```

[fake_quant/quant_utils.py, L98–L104](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L98-L104) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def forward(self, x):
        x_dtype = x.dtype
        if self.bits == 16:
            return x
        elif self.sym:
            return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
        return asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)
```

[fake_quant/quant_utils.py, L244–L256](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L244-L256) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        if self.quantizer.bits < 16: #Quantize, if needed
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)

        if self.out_quantizer.bits < 16: #Quantize the output, if needed
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x
```

Collapse batch and sequence axes, leaving features last. Per token take $l=0.9\min(0,\min_c x_c)$ and $h=0.9\max(0,\max_c x_c)$. If both are zero, substitute $l=-1,h=1$. Use $s=(h-l)/15$ and $z=\mathrm{round}(-l/s)$. The code repeats both across the full feature row. Each element becomes $s[\mathrm{clamp}(\mathrm{round}(x/s)+z,0,15)-z]$ with PyTorch’s round-to-nearest, ties-to-even. The endpoints determine the grid; the clamp is on the integer code. The asymmetric activation branch has no minimum-width floor. Cast the decoded input to its incoming dtype, free the scale and zero point, and call the linear. This refit happens on every enabled student or inference forward.

**Comparison.** Matches the activation axis, asymmetric form and 0.9 shrink. The release supplies the all-zero case and exact encode/decode rule behind the paper’s description.

## 9. Construct the calibration windows

**Main body.** §5.1 and §5.3 prescribe 128 sequences of 2,048 tokens from WikiText-2 training text. The main body does not define the joining delimiter, tokenizer mode, random seed or sampling endpoints. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/utils.py, L121–L124](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L121-L124) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    parser.add_argument('--nsamples', type=int, default=128,
                        help='Number of calibration data samples for GPTQ.')
    parser.add_argument('--cal_dataset', type=str, default='wikitext2',
                        help='calibration data samples for GPTQ.', choices=supported_datasets)
```

[fake_quant/main.py, L114–L118](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L114-L118) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            trainloader = data_utils.get_loaders(
                args.cal_dataset, nsamples=args.nsamples,
                seed=args.seed, model=args.model,
                seqlen=model.seqlen, eval_mode=False
            )
```

[fake_quant/data_utils.py, L7–L10](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/data_utils.py#L7-L10) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    if hf_token is None:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model, use_fast=False)
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model, use_fast=False, use_auth_token=hf_token)
```

[fake_quant/data_utils.py, L17–L28](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/data_utils.py#L17-L28) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        traindata = datasets.load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
        trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')    
        random.seed(seed)
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader
```

[fake_quant/data_utils.py, L96–L100](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/data_utils.py#L96-L100) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def get_loaders(
    name, nsamples=128, seed=0, seqlen=2048, model='', hf_token=None, eval_mode=False
):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model, hf_token, eval_mode)
```

Use the slow tokenizer for the model, join the raw training entries with two newlines, and tokenize the joined text once with its default special-token behavior. Reseed Python’s RNG with 0. For each of 128 draws, sample an inclusive start from 0 through `number_of_ids − 2048 − 1` and slice exactly 2,048 IDs. Sampling permits overlap and repetition and excludes the final otherwise-valid start. The target masks all but the last token, but the calibration loop consumes only tuple element zero. The loader call shown supplies no explicit Hugging Face token for the tokenizer.

**Comparison.** Matches the split, count and window length. The release fixes how those windows, and hence both input statistics, are obtained.

## 10. Capture the first decoder input for both streams

**Main body.** Fig. 1 and §4 Eq. (4) require aligned teacher and student inputs for the same examples. Algorithm 1 (§4.2, p. 5) starts from a single linear layer’s inputs. The whole-transformer loop appears only in appendix Algorithm 2. The main body gives no catcher, mask or position-ID storage rule. [Main body, p. 3](https://arxiv.org/pdf/2504.02692v3#page=3)

**Released code.**

[fake_quant/gptaq_utils.py, L152–L153](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L152-L153) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
@torch.no_grad()
def gptaq_fwrd(model, dataloader, dev, args):
```

[fake_quant/gptaq_utils.py, L160–L173](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L160-L173) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    # model.model.rotary_emb = model.model.rotary_emb.to(dev)

    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
```

[fake_quant/gptaq_utils.py, L175–L195](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L175-L195) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    cache = {'i': 0, 'attention_mask': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['position_ids'] = kwargs['position_ids']
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
```

[fake_quant/gptaq_utils.py, L202–L216](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L202-L216) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    outs = torch.zeros_like(inps)

    attention_mask = cache['attention_mask']
    position_ids = cache['position_ids']

    quantizers = {}
    sequential = [
        ['self_attn.k_proj.module', 'self_attn.v_proj.module', 'self_attn.q_proj.module'],
        ['self_attn.o_proj.module'],
        ['mlp.up_proj.module', 'mlp.gate_proj.module'],
        ['mlp.down_proj.module']
    ]

    fp_inputs_cache = model_utils.FPInputsCache(sequential)
    fp_inps = inps.clone()
```

Temporarily disable the model’s use of the KV cache. Allocate `(128, 2048, hidden_size)` on the target device with the first parameter’s dtype. Replace block zero with a catcher, run each token window through the model, and stop that forward by raising `ValueError` immediately after recording its block input. Keep one attention mask and one position-ID tensor. Each capture overwrites both, so all replays use the pair from the last captured window. Equal-length, ordinary unpadded windows are the intended input here. Restore block zero, allocate a scratch output buffer, and clone the first-block inputs for the floating-point stream.

**Comparison.** Matches the alignment requirement. The release fixes the boundary, shared initial buffer values and reuse of the final window’s metadata.

## 11. Advance the floating-point teacher and cache its linear inputs

**Main body.** Fig. 1 and §4 Eq. (4) define $\widetilde X$ using the floating-point prefix. §5.1 enables activation quantization for the weight fit. The main body does not specify hook placement, buffer lifetime or the mechanism for the two passes. Whole-transformer scheduling and the CPU-offload discussion occur in the appendix. [Main body, p. 3](https://arxiv.org/pdf/2504.02692v3#page=3)

**Released code.**

[fake_quant/gptaq_utils.py, L215–L229](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L215-L229) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    fp_inputs_cache = model_utils.FPInputsCache(sequential)
    fp_inps = inps.clone()

    for i in range(len(layers)):
        print(f'\nLayer {i}:', flush=True, end=' ')
        layer = layers[i].to(dev)
        full = quant_utils.find_qlayers(layer, layers=[torch.nn.Linear])

        bits_config = quant_utils.disable_act_quant(layer)
        fp_inputs_cache.add_hook(full)

        for j in range(args.nsamples):
            fp_inps[j] = layer(fp_inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        fp_inputs_cache.clear_hook()
        quant_utils.enable_act_quant(layer, bits_config)
```

[fake_quant/quant_utils.py, L396–L405](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L396-L405) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def find_qlayers(module, layers=[torch.nn.Linear,
                                ActQuantWrapper], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_qlayers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res
```

[fake_quant/quant_utils.py, L408–L421](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L408-L421) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def disable_act_quant(module):
    bits_config = {}
    for name, m in module.named_modules():
        if isinstance(m, ActQuantWrapper):
            bits_config[name] = m.quantizer.bits
            m.quantizer.bits = 16

    return bits_config


def enable_act_quant(module, bits_config):
    for name, m in module.named_modules():
        if isinstance(m, ActQuantWrapper):
            m.quantizer.bits = bits_config[name]
```

[fake_quant/model_utils.py, L190–L209](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/model_utils.py#L190-L209) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def __init__(self, sequential):
        self.fp_cache = {}
        self.names = sequential[0]+sequential[1]+sequential[2]+sequential[3]
        for name in self.names:
            self.fp_cache[name] = []
        self.handles = []

    def cache_fp_input(self, m, inp, out, name):
        inp = inp[0].detach()
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        self.fp_cache[name] += [inp.t()]

    def add_hook(self, full):
        for name in self.names:
            self.handles.append(
                full[name].register_forward_hook(
                    functools.partial(self.cache_fp_input, name=name)
                )
            )
```

For each decoder block, before fitting any of its weights, find the inner `torch.nn.Linear` modules. Save the input bit widths, set them to 16, and register teacher hooks on all seven linears. Feed the teacher’s incoming state through the block once per sample and overwrite that sample with the resulting teacher state for the next block. Each hook takes `inp[0]`, detaches it, flattens batch/token axes, transposes to `[input feature, token]` and appends to that module’s list on its existing device. Remove the hooks and restore the original input bit widths. V-output and K-cache quantization are inactive in this script, so disabling only wrapper input quantizers suffices. Norm folding, embedding centering, rotations and native model arithmetic remain part of the teacher.

**Comparison.** Matches a floating-point prefix in the prepared model. The cached reference is the input to the inner projection after any online basis transform. The main body does not prescribe the hook or cache device.

## 12. Replay the student in four ordered projection groups

**Main body.** Algorithm 1 (§4.2, input line) consumes one layer’s current calibration input. §4 Eq. (4) includes changes introduced upstream. The main body does not give a Llama projection schedule or a policy for reusing statistics across sibling linears. [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/gptaq_utils.py, L208–L213](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L208-L213) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    sequential = [
        ['self_attn.k_proj.module', 'self_attn.v_proj.module', 'self_attn.q_proj.module'],
        ['self_attn.o_proj.module'],
        ['mlp.up_proj.module', 'mlp.gate_proj.module'],
        ['mlp.down_proj.module']
    ]
```

[fake_quant/gptaq_utils.py, L231–L249](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L231-L249) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        for names in sequential:
            subset = {n: full[n] for n in names}

            gptq = {}
            for name in subset:
                print(f'{name}', end='  ', flush=True)
                layer_weight_bits = args.w_bits
                layer_weight_sym = not (args.w_asym)
                if 'lm_head' in name:
                    layer_weight_bits = 16
                    continue
                if args.int8_down_proj and 'down_proj' in name:
                    layer_weight_bits = 8
                gptq[name] = GPTAQ(subset[name])
                gptq[name].quantizer = quant_utils.WeightQuantizer()
                gptq[name].quantizer.configure(
                    layer_weight_bits, perchannel=True, sym=layer_weight_sym, mse=args.w_clip
                )
                gptq[name].fp_inp = fp_inputs_cache.fp_cache[name]
```

[fake_quant/gptaq_utils.py, L251–L277](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L251-L277) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(inp[0].data, out.data)

                return tmp

            first_module_name = list(subset.keys())[0]
            handle = subset[first_module_name].register_forward_hook(add_batch(first_module_name))

            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
            handle.remove()

            # copy H and dXXT
            for name in subset:
                if name != first_module_name:
                    gptq[name].H = gptq[first_module_name].H
                    gptq[name].dXXT = gptq[first_module_name].dXXT

            for name in subset:
                layer_w_groupsize = args.w_groupsize
                gptq[name].fasterquant(
                    percdamp=args.percdamp, groupsize=layer_w_groupsize, actorder=args.act_order,
                    static_groups=args.static_groups
                )
                quantizers['model.layers.%d.%s' % (i, name)] = gptq[name].quantizer
                gptq[name].free()
```

Process key, value and query in that insertion order, then attention output, then MLP up and gate, then MLP down. Create a separate weight quantizer and attach the appropriate teacher-input list to each solver. Hook only the first inner linear in a group (key, output, up or down). Replay all student samples from the same block input. The block already contains any fitted earlier groups, and the activation wrapper has rounded its input before the hook runs. The hook passes both input and output, but `add_batch` uses only the input. Assign the first member’s `H` and `dXXT` tensors **by reference** to its siblings, then call the solver and install weights for each member in order. The other siblings’ teacher lists are never consumed for this fit. Group replay outputs here are scratch; step 22 obtains the state that advances the student.

**Comparison.** Matches calibration on the evolving student prefix. The main body leaves replay frequency and sharing unspecified. Reusing the actual tensor objects also affects dead channels and damping in steps 16–17.

## 13. Accumulate the student Gram matrix and the paired cross term

**Main body.** Algorithm 1 (§4.2, statistics line) sets $H=XX^\top$ and $D=(\widetilde X-X)X^\top$. §4.2 Eqs. (11)–(13) define $R=W(\widetilde X-X)$, describe a costly residual refresh, then decompose $R=\sum_q W_{:,q}(\widetilde X-X)_{q,:}$. The efficient path can precompute how each input channel’s mismatch projects onto student features. [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/gptaq_utils.py, L12–L13](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L12-L13) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

[fake_quant/gptaq_utils.py, L17–L26](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L17-L26) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.dXXT = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0
        self.fp_inp = []
```

[fake_quant/gptaq_utils.py, L28–L46](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L28-L46) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def add_batch(self, inp, out):

        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))

        inp = inp.t()

        self.H *= self.nsamples / (self.nsamples + tmp)
        self.dXXT *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())
        dX = self.fp_inp[0].float() * math.sqrt(2 / self.nsamples) - inp
        self.dXXT += dX.matmul(inp.t())

        del self.fp_inp[0]
```

Allocate two $n\times n$ zero matrices in the default floating dtype (FP32 on this path). For a 2-D input add a leading batch dimension. Count the batch before flattening batch and token axes, then transpose to feature-by-token. For an old count $N_0$ and new count $N$, multiply both old matrices by $N_0/N$. Convert new inputs to FP32 and multiply by $\sqrt{2/N}$. Accumulate the student outer product. Subtract the scaled student input from the oldest matching scaled teacher input, then multiply the difference on the right by the **scaled student transpose**. Pop that teacher sample. At completion $H_c=(2/N)XX^\top$ and $D_c=(2/N)(\widetilde X-X)X^\top$, where $N$ is the number of sequences, not token positions. The code never materializes a matrix of layer output residuals.

**Comparison.** Matches the two products, sign and orientation. The code applies the same scalar to both sums. With proportional damping and no dead-channel substitution, this scale cancels algebraically in the two feedback terms. The coefficient in step 18 is an additional change.

## 14. Initialize one affine weight grid per output row

**Main body.** §5.1 specifies asymmetric per-channel weight quantization. Algorithm 1 (§4.2, inner rounding line) calls $\mathrm{quant}(W_{:,j})$. The main body leaves implicit the initial scale, zero point and degenerate-range conventions. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/gptaq_utils.py, L244–L248](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L244-L248) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
                gptq[name] = GPTAQ(subset[name])
                gptq[name].quantizer = quant_utils.WeightQuantizer()
                gptq[name].quantizer.configure(
                    layer_weight_bits, perchannel=True, sym=layer_weight_sym, mse=args.w_clip
                )
```

[fake_quant/gptaq_utils.py, L48–L55](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L48-L55) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def fasterquant(
            self, blocksize=128, percdamp=.01, groupsize=-1, actorder=False, static_groups=False, alpha=0.25
    ):
        W = self.layer.weight.data.clone()
        W = W.float()

        if not self.quantizer.ready():
            self.quantizer.find_params(W)
```

[fake_quant/quant_utils.py, L263–L267](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L263-L267) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def __init__(self, shape=1):
        super(WeightQuantizer, self).__init__()
        self.register_buffer('maxq', torch.tensor(0))
        self.register_buffer('scale', torch.zeros(shape))
        self.register_buffer('zero', torch.zeros(shape))
```

[fake_quant/quant_utils.py, L269–L284](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L269-L284) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def configure(
        self,
        bits, perchannel=False, sym=True,
        mse=False, norm=2.4, grid=100, maxshrink=.8,
    ):
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        if sym:
            self.maxq = torch.tensor(2**(bits-1)-1)
        else:
            self.maxq = torch.tensor(2**bits - 1)
```

[fake_quant/quant_utils.py, L292–L301](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L292-L301) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        shape = x.shape
        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)

```

[fake_quant/quant_utils.py, L306–L311](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L306-L311) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)
```

[fake_quant/quant_utils.py, L362–L363](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L362-L363) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def ready(self):
        return torch.all(self.scale != 0)
```

The solver starts from a clone of the full projection weight converted to FP32. A fresh quantizer has zero scales, so it fits on **all unmodified columns before dead-channel handling or solver updates**. Flatten axes after axis 0. For row $r$, use $l_r=\min(0,\min_j W_{rj})$ and $h_r=\max(0,\max_j W_{rj})$. If both vanish substitute $[-1,1]$. Initialize $s_r=\max(h_r-l_r,10^{-5})/15$ and $z_r=\mathrm{round}(-l_r/s_r)$. The following clipping search may replace this initialization. Each row spans the full input width; the shell has weight group size −1.

**Comparison.** Matches the axis and asymmetric grid. The release specifies zero inclusion, the initial width floor and the timing of the fit relative to subsequent weight edits.

## 15. Search the clipped weight ranges and resolve ties

**Main body.** §5.1 describes selecting the per-channel clipping range by minimizing mean squared weight error. It does not specify the candidates or tie handling. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/quant_utils.py, L269–L273](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L269-L273) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def configure(
        self,
        bits, perchannel=False, sym=True,
        mse=False, norm=2.4, grid=100, maxshrink=.8,
    ):
```

[fake_quant/quant_utils.py, L313–L319](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L313-L319) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        if self.mse:
            best = torch.full([x.shape[0]], float('inf'), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

```

[fake_quant/quant_utils.py, L324–L338](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L324-L338) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
                else:

                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
```

[fake_quant/quant_utils.py, L345–L348](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L345-L348) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)
        return
```

[fake_quant/quant_utils.py, L18–L28](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L18-L28) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero

def asym_dequant(q, scale, zero):
    return scale * (q - zero)

def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))
```

Try $p=1.00,0.99,\ldots,0.21$ in that order. Multiply both endpoints by $p$. The candidate scale is $(ph_r-pl_r)/15$ with **no** width floor, including the first candidate. Compute its rounded zero point and fake-quantize the entire original row with the candidate. Sum $|\widehat W_{rj}-W_{rj}|^{2.4}$ over input columns. The initial best score is infinity. Replace scale and zero independently for each row only on a strictly smaller error. Thus an exact tie keeps the earlier, less-shrunken interval. Reshape the winning parameters to $[m,1]$ for a 2-D weight. With grouping disabled these parameters stay fixed while the solver modifies the columns it will round.

**Comparison.** Differs in objective. Exponent 2.4 changes the relative penalty for large errors and can change which grid wins. Summing across a fixed-width row instead of averaging would by itself leave the winner unchanged.

## 16. Handle unobserved coordinates and fix the column order

**Main body.** §4.1 Eqs. (6)–(10) derive a one-coordinate method. Eq. (8) sets the Lagrangian derivatives to zero. With $G=(XX^\top)^{-1}$ and $G_{-q}=G-G_{:,q}G_{q,:}/G_{qq}$ from §3.2 Eq. (3), Eq. (9) gives $\Delta w=(\hat w_q-w_q)G_{q,:}/G_{qq}+rX^\top G_{-q}$. Eq. (10) would score candidate coordinates. The efficient method in §4.2 Step 1, Eq. (11), chooses **first to last for every output row**. The main body supplies no special rule for a zero diagonal at this stage. [Main body, p. 4](https://arxiv.org/pdf/2504.02692v3#page=4)

**Released code.**

[fake_quant/utils.py, L125–L130](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L125-L130) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    parser.add_argument('--percdamp', type=float, default=.01,
                        help='Percent of the average Hessian diagonal to use for dampening.')
    parser.add_argument('--act_order', action=argparse.BooleanOptionalAction, default=False,
                        help='act-order in GPT(A)Q')
    parser.add_argument('--static_groups', action=argparse.BooleanOptionalAction, default=False,
                        help='static groups in GPT(A)Q')
```

[fake_quant/gptaq_utils.py, L57–L77](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L57-L77) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        self.dXXT[:, dead] = 0

        if static_groups:
            import copy
            groups = []
            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)
                quantizer.find_params(W[:, i:(i + groupsize)])
                groups.append(quantizer)

        if actorder:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]
            self.dXXT = self.dXXT[perm][:, perm]
            invperm = torch.argsort(perm)
```

[fake_quant/gptaq_utils.py, L93–L95](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L93-L95) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1
```

[fake_quant/gptaq_utils.py, L104–L106](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L104-L106) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]
```

Hold a reference to the shared H. At exactly zero diagonal entries, set the corresponding diagonal to 1, zero the local working weight columns, and zero the corresponding **columns** of the cross term. On the active path, `actorder` and `static_groups` are false. Walk columns in the original order. There is no per-row minimization of the Eq. (10) score. If the grouped key/value/query solver encounters a dead coordinate, key zeroes its column and changes the shared diagonal. Value and query subsequently see a positive diagonal and do not zero their own columns via this mask. Up/gate has the same first-member effect. Zeroing a column of D does not in general make its corresponding row zero.

**Comparison.** Matches the common left-to-right order in the efficient method. Dead-channel replacement and its interaction with sharing are code choices that can affect stored weights.

## 17. Damp the Gram matrix and factor its inverse

**Main body.** §4.2 Lemma 4.1 and Eq. (16) use a lower Cholesky factor $L$ of the inverse. The trailing factor after eliminating columns through $q$ describes the inverse on the remaining coordinates. Algorithm 1 factors the inverse of $H+\lambda I$. The paragraph following Algorithm 1 specifies damping by 1% of the mean diagonal. [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/gptaq_utils.py, L57–L62](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L57-L62) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        self.dXXT[:, dead] = 0
```

[fake_quant/gptaq_utils.py, L82–L87](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L82-L87) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        Hinv = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(Hinv)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
```

[fake_quant/gptaq_utils.py, L264–L275](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L264-L275) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            # copy H and dXXT
            for name in subset:
                if name != first_module_name:
                    gptq[name].H = gptq[first_module_name].H
                    gptq[name].dXXT = gptq[first_module_name].dXXT

            for name in subset:
                layer_w_groupsize = args.w_groupsize
                gptq[name].fasterquant(
                    percdamp=args.percdamp, groupsize=layer_w_groupsize, actorder=args.act_order,
                    static_groups=args.static_groups
                )
```

Let $\mu$ be the mean diagonal of the matrix **as it exists on entry to this factorization**, including any dead-channel replacement. Add $0.01\mu$ in place to all diagonal entries. Compute the lower Cholesky of the resulting Gram, invert from that factor, then compute an **upper** Cholesky of the inverse. The final variable `Hinv` satisfies $U^\top U=(H_{\rm damped})^{-1}$. Cholesky and inversion return separate tensors, but the diagonal addition mutated the shared original. Relative to the first member’s pre-damping mean $\mu_0$, the cumulative diagonal shifts for key, value and query are $0.01\mu_0$, $0.0201\mu_0$, and $0.030301\mu_0$. Up and gate see the first two shifts. Each singleton group starts with its own collected Gram.

**Comparison.** Matches the factorization after transposing the paper’s lower-factor convention. The paper specifies one 1% shift for a layer. Refactoring an aliased, already-damped matrix changes the factors of later siblings.

## 18. Fuse the inherited-error correction

**Main body.** §4.2 Eqs. (13)–(15) use only the $q$th component $W_{:,q}\Delta X_{q,:}$ of the inherited residual at iteration $q$. Eq. (14) fits free columns $q:$ against this component with the rounded pivot fixed. Eq. (15) has both the rounding feedback and the product of the already-adjusted pivot with an input-statistics row. Lemma 4.1 and Eq. (16) obtain that row from the trailing factor after eliminating $q$. Theorem 4.2, Eq. (17), and Algorithm 1 express all rows as $P=\mathrm{triu}(DL,1)L^\top$. [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/gptaq_utils.py, L48–L50](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L48-L50) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def fasterquant(
            self, blocksize=128, percdamp=.01, groupsize=-1, actorder=False, static_groups=False, alpha=0.25
    ):
```

[fake_quant/gptaq_utils.py, L85–L91](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L85-L91) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        Hinv = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(Hinv)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)

        # scale it by alpha due to collection of dXXT axnd H
        P = alpha * ((self.dXXT @ Hinv.T).triu_(diagonal=1)) @ Hinv
        del self.dXXT
```

[fake_quant/gptaq_utils.py, L270–L275](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L270-L275) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            for name in subset:
                layer_w_groupsize = args.w_groupsize
                gptq[name].fasterquant(
                    percdamp=args.percdamp, groupsize=layer_w_groupsize, actorder=args.act_order,
                    static_groups=args.static_groups
                )
```

Using the released upper factor $U$, compute $D_c U^\top$, zero the diagonal and everything below it, multiply the masked intermediate by $\alpha=0.25$, then multiply by $U$ on the right. The mask is on the first product. The result is strictly upper triangular, so the inherited-error term changes only later columns. The caller passes no `alpha` override. A zero teacher–student difference gives $D_c=P=0$, leaving the rounding-feedback recurrence for the same grid and factor.

**Comparison.** Matches the factor orientation and strict mask. Eq. (17) has unit coefficient. Holding the matrices fixed, the release scales only the inherited-error term to one quarter of its printed value.

## 19. Partition columns and allocate the block state

**Main body.** Algorithm 1 (§4.2, initialization and outer loop) takes block size $B$ as an input, allocates the decoded matrix $Q$ and the block error matrix $E$, and processes consecutive blocks from left to right. §4.2 Step 4 delays writes to all columns beyond the active block. The main-body pseudocode leaves the numerical choice of $B$ and final partial-block bounds open. [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/gptaq_utils.py, L48–L50](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L48-L50) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def fasterquant(
            self, blocksize=128, percdamp=.01, groupsize=-1, actorder=False, static_groups=False, alpha=0.25
    ):
```

[fake_quant/gptaq_utils.py, L79–L80](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L79-L80) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)
```

[fake_quant/gptaq_utils.py, L93–L111](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L93-L111) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]
            P1 = P[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if not static_groups:
                        if (i1 + i) % groupsize == 0:
                            self.quantizer.find_params(W[:, (i1 + i):(i1 + i + groupsize)])
```

[fake_quant/gptaq_utils.py, L270–L275](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L270-L275) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            for name in subset:
                layer_w_groupsize = args.w_groupsize
                gptq[name].fasterquant(
                    percdamp=args.percdamp, groupsize=layer_w_groupsize, actorder=args.act_order,
                    static_groups=args.static_groups
                )
```

Use width 128 by default. For each start `i1`, set `i2=min(i1+128,n)`. Clone the current global slice into `W1`, which includes all tail updates from preceding blocks. Allocate local decoded values `Q1`, scaled errors `Err1`, and loss scratch. Slice the diagonal blocks of U and P using the same half-open bounds. `groupsize` remains −1, so the guarded grid refit is skipped. The 128-column block sets update timing, while each row’s fixed quantization grid still covers the entire projection.

**Comparison.** Matches the block decomposition. The code supplies the numerical size, clones the working slice and bounds the last block.

## 20. Round the current pivot and update the rest of its block

**Main body.** Algorithm 1 (§4.2, three inner-loop assignments) sets $Q_{:,j}=\mathrm{quant}(W_{:,j})$ and $e_j=(W_{:,j}-Q_{:,j})/L_{jj}$. With $b$ the exclusive end of the block, it updates $W_{:,j:b}\leftarrow W_{:,j:b}-e_j(L^\top)_{j,j:b}+W_{:,j}P_{j,j:b}$. All output rows use the same pivot. The second outer product applies the per-channel residual from Eq. (15). [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/gptaq_utils.py, L104–L106](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L104-L106) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]
```

[fake_quant/gptaq_utils.py, L118–L124](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L118-L124) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0)) - w.unsqueeze(1).matmul(P1[i, i:].unsqueeze(0))
                Err1[:, i] = err1
```

[fake_quant/quant_utils.py, L351–L357](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L351-L357) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    def quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            if self.sym:
                return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
            return asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)
        return x
```

[fake_quant/quant_utils.py, L18–L28](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L18-L28) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero

def asym_dequant(q, scale, zero):
    return scale * (q - zero)

def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))
```

Read the **current**, previously compensated FP32 column as a view. Add a singleton axis so the $[m,1]$ row scales cannot broadcast into an $m\times m$ matrix. For each row compute $q=s[\mathrm{clamp}(\mathrm{round}(w/s)+z,0,15)-z]$, flatten, and save that decoded pivot in `Q1`. Compute $e=(w-q)/U_{jj}$. With both right-hand products evaluated before the in-place write, subtract $e\,U_{j,j:b}-w\,P_{j,j:b}$; the second contribution is added. Both products use the pre-write view’s values, including the already-adjusted, unrounded pivot in the inherited term. The slice includes the pivot. Since $P_{jj}=0$, the updated working pivot is algebraically $q$ in exact arithmetic. Store $e$ for the block-end update. The squared-error scratch above does not select a pivot or a grid.

**Comparison.** Matches the inner-loop operations and signs when the release’s own P is used. Its smaller inherited correction can change the working value presented to the next rounding decision.

## 21. Apply the block update to later columns and install the decoded weights

**Main body.** §4.2 Step 4, Eq. (18), and the post-inner-loop assignment in Algorithm 1 apply both feedbacks to the tail. For block $I=[a,b)$, the printed algorithm writes $W_{:,b:}\leftarrow W_{:,b:}-E(L^\top)_{I,b:}+W_{:,I}P_{I,b:}$. The inner loop has already updated the block appearing in the last product. Algorithm 1’s output array contains the rounded columns. [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/gptaq_utils.py, L126–L138](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L126-L138) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:]) - W1.matmul(P[i1:i2, i2:])

        torch.cuda.synchronize()

        if actorder:
            Q = Q[:, invperm]

        self.layer.weight.data = Q.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)
        if torch.any(torch.isnan(self.layer.weight.data)):
            logging.warning('NaN in weights')
```

Copy `Q1` to the saved decoded matrix and use two matrix products to update the global tail. `Err1` contains the scaled errors recorded when each pivot was rounded. The operand `W1` has a different lifetime: it contains the working block **after all in-block writes**. Feeding an untouched global slice or an archive of unrounded pivots into the second product changes it. Even substituting `Q1` there can change floating-point arithmetic. The next block is cloned from the newly updated tail. After the last block, the active path leaves the columns in their original order. Reshape the decoded $m\times n$ matrix and replace the linear weight’s data after casting to its original dtype. The stored tensor is dense floating-point reduced to grid levels, with a possible further rounding from the cast.

**Comparison.** Matches the printed lazy tail update, including use of the finished working block. The inherited term carries the release coefficient. The main body leaves the dtype and model-storage representation unspecified.

## 22. Advance the fully quantized block and repeat

**Main body.** Fig. 1 and §4 Eq. (4) require the next student layer to see the quantized prefix and the next teacher layer to see the floating-point prefix. The main body does not define the buffer swaps or final replay. The model-level pseudocode is appendix Algorithm 2. [Main body, p. 3](https://arxiv.org/pdf/2504.02692v3#page=3)

**Released code.**

[fake_quant/gptaq_utils.py, L270–L288](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L270-L288) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            for name in subset:
                layer_w_groupsize = args.w_groupsize
                gptq[name].fasterquant(
                    percdamp=args.percdamp, groupsize=layer_w_groupsize, actorder=args.act_order,
                    static_groups=args.static_groups
                )
                quantizers['model.layers.%d.%s' % (i, name)] = gptq[name].quantizer
                gptq[name].free()

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]

        fp_inputs_cache.clear_cache()
        layers[i] = layer.cpu()
        del layer
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps
```

[fake_quant/gptaq_utils.py, L290–L294](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/gptaq_utils.py#L290-L294) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    model.config.use_cache = use_cache
    utils.cleanup_memory(verbos=True)
    logging.info('-----GPTAQ Quantization Done-----\n')

    return quantizers
```

After each projection fit, save its fitted quantizer under the block index and full inner-module name. Once all four groups are installed, replay the entire block on each incoming student window with its active wrappers. This extra forward includes the newly fitted down projection. Clear the teacher cache for this block, move the fitted block back to CPU, and swap student input and scratch arrays. For the next block the teacher state is the one advanced in step 11, before fitting the previous block’s weights. Repeat through the decoder and restore the original `use_cache` setting.

**Comparison.** Matches the two-prefix objective across block boundaries. The release fixes exactly which replay feeds each stream into the next block.

## 23. Define the optional checkpoint and its reload inputs

**Main body.** Algorithm 1 (§4.2) constructs $Q$. The main body supplies no checkpoint schema, packed-code layout or reload algorithm for the QuaRot/Llama path. [Main body, p. 5](https://arxiv.org/pdf/2504.02692v3#page=5)

**Released code.**

[fake_quant/utils.py, L159–L163](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L159-L163) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    # Save/Load Quantized Model Arguments
    parser.add_argument('--load_qmodel_path', type=str, default=None,
                        help='Load the quantized model from the specified path!')
    parser.add_argument('--save_qmodel_path', type=str, default=None, 
                        help='Save the quantized model to the specified path!')
```

[fake_quant/main.py, L104–L109](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L104-L109) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        if args.load_qmodel_path: # Load Quantized Rotated Model
            assert args.rotate, "Model should be rotated to load a quantized model!"
            assert not args.save_qmodel_path, "Cannot save a quantized model if it is already loaded!"
            print("Load quantized model from ", args.load_qmodel_path)
            save_dict = torch.load(args.load_qmodel_path)
            model.load_state_dict(save_dict["model"], strict=False)
```

[fake_quant/main.py, L119–L121](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L119-L121) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
            if args.asym_calibrate:
                quantizers = gptaq_utils.gptaq_fwrd(model, trainloader, utils.DEV, args)
                save_dict["w_quantizers"] = quantizers
```

[fake_quant/main.py, L129–L134](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/main.py#L129-L134) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        if args.save_qmodel_path:
            save_dict["model"] = model.state_dict()
            torch.save(save_dict, args.save_qmodel_path)

    if not args.enable_aq_calibration:
        add_aq(model, args)
```

With the supplied shell command, both paths are unset. The fitted model stays in memory for inference. If saving is enabled, serialize the model state dictionary together with the map of fitted weight-quantizer objects. If loading instead, build the rotated, wrapped model first and load only the `model` member with `strict=False`. The forward path reads the decoded projection weights, not the separately serialized weight quantizers. Input precision, clipping and online-transform flags are runtime attributes reconstructed by configuration; a compatible model and wrapper setup are therefore inputs to reload. The activation quantizers recompute per-token parameters at each forward.

**Comparison.** The main body leaves persistence open. This script can save dense decoded weights; it does not call the repository’s integer packing helpers or create a quantized checkpoint by default.

## 24. Compute inference logits with the fitted model

**Main body.** §5.1 specifies quantized weights and per-token quantized linear inputs. §5.3 places the language model in the QuaRot basis. The main body gives no separate inference correction involving the calibration inputs, Hessian or cross term. [Main body, p. 6](https://arxiv.org/pdf/2504.02692v3#page=6)

**Released code.**

[fake_quant/utils.py, L79–L83](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/utils.py#L79-L83) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    parser.add_argument('--eval_dataset', type=str, default='wikitext2',
                        help='Dataset for Evaluation (default: wikitext2)', choices=supported_datasets,)
    parser.add_argument('--hf_token', type=str, default=None)
    parser.add_argument('--bsz', type=int, default=32,
                        help='Batch-size for PPL evaluation (default:32)')
```

[fake_quant/data_utils.py, L12–L15](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/data_utils.py#L12-L15) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    if eval_mode:
        testdata = datasets.load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
        return testenc
```

[fake_quant/eval_utils.py, L24–L25](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/eval_utils.py#L24-L25) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    use_cache = model.config.use_cache
    model.config.use_cache = False
```

[fake_quant/eval_utils.py, L43–L49](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/eval_utils.py#L43-L49) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    input_ids = testenc.input_ids  # (1, text_len)
    nsamples = input_ids.numel() // model.seqlen  # The tail is truncated.
    input_ids = input_ids[:, :nsamples * model.seqlen].view(nsamples, model.seqlen).to(dev)  # (nsamples, seqlen)

    batch_size = args.bsz
    input_ids = [input_ids[i:i + batch_size] for i in range(0, nsamples, batch_size)]
    nbatches = len(input_ids)
```

[fake_quant/eval_utils.py, L62–L69](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/eval_utils.py#L62-L69) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            if llama_type:
                cache['position_ids'] = kwargs['position_ids']
            raise ValueError
    layers[0] = Catcher(layers[0])
```

[fake_quant/eval_utils.py, L71–L77](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/eval_utils.py#L71-L77) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
    for i in range(nbatches):
        batch = input_ids[i]
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module
```

[fake_quant/eval_utils.py, L88–L96](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/eval_utils.py#L88-L96) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        position_ids = cache['position_ids']

    torch.cuda.empty_cache()
    outs = [0] * nbatches
    attention_mask = cache['attention_mask']

    for i in tqdm(range(len(layers)), desc="(Eval) Layers"):
        layer = layers[i].to(dev)
```

[fake_quant/eval_utils.py, L106–L114](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/eval_utils.py#L106-L114) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        for j in range(nbatches):
            if opt_type:
                outs[j] = layer(inps[j], attention_mask=attention_mask)[0]
            elif llama_type:
                outs[j] = layer(inps[j], attention_mask=attention_mask, position_ids=position_ids)[0]
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps
```

[fake_quant/eval_utils.py, L136–L139](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/eval_utils.py#L136-L139) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        elif llama_type:
            if model.model.norm is not None:
                hidden_states = model.model.norm(hidden_states)
        lm_logits = model.lm_head(hidden_states)
```

[fake_quant/quant_utils.py, L244–L256](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/quant_utils.py#L244-L256) · commit `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced`

```python
        if self.quantizer.bits < 16: #Quantize, if needed
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)

        if self.out_quantizer.bits < 16: #Quantize the output, if needed
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x
```

At each decoder linear apply its online transform if configured, fit and decode the active token grid, then multiply using the ordinary inner linear with the stored dense weights and any bias. The V-output gate is inactive. The model supplies the usual rotary attention, residual connections and gated MLP around those linears. Neither H, D nor P is an inference input. The script’s logits path disables the KV cache, tokenizes the double-newline-joined WikiText-2 raw test text, uses full 2,048-token windows in batches of up to 32, and drops a short final tail. It captures block-zero inputs in batches, retains the last mask and position IDs for replay, runs each fitted decoder block, applies the prepared final RMS norm, and sends each hidden state through the vocabulary head. The head weights underwent gain folding and residual-basis rotation, but the GPTAQ loop fitted only decoder projections and the head’s input quantizer is bypassed.

**Comparison.** Matches inference using quantized decoder projections and token-wise input grids. The code supplies the transform order, final head treatment, and dense arithmetic used to produce the logits.

## Source coverage and remaining gaps

The paper comparisons use the main body of arXiv 2504.02692v3, especially Fig. 1, §§3.2–4.2 and §§5.1, 5.3, 5.5.2. The local manuscript preserves the layout of Algorithm 1 on p. 5. Appendix Algorithm 2 is identified only to distinguish it from what the main body actually specifies. [Manuscript pp. 1–3](https://arxiv.org/pdf/2504.02692) · [Manuscript pp. 4–6](https://arxiv.org/pdf/2504.02692) · [Manuscript pp. 7–9](https://arxiv.org/pdf/2504.02692)

The earlier standalone draft already identified the quarter-strength correction, the 2.4 clipping exponent, the 128-column blocks and repeated damping. It did not specify embedding-row centering, the input and output axes of the live Hadamards, reuse of the last captured window’s metadata, the unequal scale floors in the two weight-grid fits, strict tie handling, or the change in the dead-channel mask between siblings. These details are now explicit in steps 3–6, 10 and 14–17. Earlier standalone GPTAQ preview (workspace file `outputs/eight-paper-preview-20261227/GPTAQ-methods.md`) · Earlier three-step comparison (workspace file `preview-eight/algorithms.md`)

The main-body algorithm and all cited files on the selected execution path were accessible. The Git commit identifies the quantization source. It does not identify the revision of the pretrained weights, tokenizer, WikiText-2 data or external CUDA Hadamard kernel used by the authors. The unmodified decoder forward is provided by the pinned Transformers dependency. The external model artifacts and kernel were not run or verified here, so bit-for-bit reproduction of a published checkpoint is unverified. The repository also exposes separate SpinQuant, vision-model and external GPTQModel routes. The earlier preview and this entry trace the QuaRot/Llama launcher. [Runtime dependencies](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/fake_quant/README.md#L7-L16) · [Repository routes](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ/blob/d6bd2e41e9abc8f22a76d6ea789c450b6c143ced/README.md#L139-L145)
