# SmoothQuant's two calibration passes and the OPT export

[Implementation guide](../README.md) · [Paper](https://arxiv.org/abs/2211.10438v7) · mit-han-lab/smoothquant at `c61476d728e42ae0d8a35e7e78494edcac3237b5`

Start with a floating-point OPT model, tokenizer and calibration documents. The first pass saves one **vector** per observed linear layer. The second pass measures **scalars** after smoothing and builds an INT8 model or an export for another backend. Neither pass trains weights. This is a source trace and a hand calculation. Runtime, numerical agreement and cache behavior were not tested.

## Follow the two files through the scripts

This instantiates the [README template](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/README.md#L56-L69) for the exporter's default checkpoint. The commands assume a compatible environment and a local Pile validation file.

```sh
python examples/generate_act_scales.py --model-name facebook/opt-13b --output-path act_scales/opt-13b.pt
python examples/export_int8_model.py --model-name facebook/opt-13b --act-scales act_scales/opt-13b.pt
```

**Check the model name twice.** [examples/generate_act_scales.py L13–61](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/generate_act_scales.py#L13-L61) defaults to OPT-1.3B, while [examples/export_int8_model.py L16–44](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py#L16-L44) defaults to OPT-13B. Running both unchanged can consume an unrelated pre-existing file or miss the file entirely. A filename does not certify tokenizer revision, checkpoint, sequence length or sample order. Keep those with the file.

### Pass one measures the input side of each matrix

The generator loads FP16 weights with sequential placement. [smoothquant/calibration.py L13–51](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L13-L51) registers forward hooks on every `nn.Linear`. For an input of shape `[B,T,d]`, `stat_tensor` views it as `[BT,d]`, takes absolute maxima down the token axis and copies the result to CPU float32. The running statistic for layer ℓ is `a[ℓ,j]=max over all observed tokens of |x[j]|`. Only executed layers get entries. A width of 4,096 costs 16 KiB per vector before serialization overhead. Even identical Q/K/V inputs yield three named vectors.

The JSON dataset is shuffled with seed 42. Each of the first 512 documents is independently tokenized and truncated to at most 512 tokens. Short documents stay short. The call uses a split named `train` on the supplied JSON file, so the path determines the actual corpus. No gradients or labels enter the statistic. A GPU model can discard each sample once its hooks have run.

### Follow one shared scale through the graph

[Equation 4](https://arxiv.org/pdf/2211.10438v7#page=4) balances channel maxima instead of putting all of the range into one operand. [The paper's comparison](https://arxiv.org/pdf/2211.10438v7#page=2) credits LLM.int8() with identifying activation outliers and treating them with a separate higher-precision path. SmoothQuant uses their persistent channel locations to move scale offline. The central implementation is short enough to audit directly in [smoothquant/smooth.py L18–45](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L18-L45).

For each consumer r, PyTorch stores `Wᵣ[out,in]`. Let `b[j]` be the largest absolute weight in column j across **all rows and all consumers** of the normalized tensor. The code floors b at 10⁻⁵, casts the activation statistic to the first consumer's device and dtype, then forms

```text
s[j] = max(10⁻⁵, a[j]^α / b[j]^(1−α))
γ' = γ / s      β' = β / s      Wᵣ' = Wᵣ diag(s)
```

An affine LayerNorm output x becomes `x/s`. Every projection then computes `(x/s)Wᵣ'ᵀ + biasᵣ = xWᵣᵀ + biasᵣ` in exact arithmetic. Linear biases remain unchanged. The equalities require modifying **every** consumer. The code asserts widths but cannot discover a hidden residual consumer, a post-normalization architecture, or a separately placed projection on another device. A near-zero s can overflow a half-precision normalization gain. Check finiteness and pre-quantization logits after folding.

**Worked example.** One shared channel has maximum input magnitude 16. Its largest Q, K and V weights are 1, 4 and 0.25. With α = 0.5 the common factor is 2. For a token with value 12, the new value 6 multiplies weights 2, 8 and 0.5, giving the original contributions 12, 48 and 3. Only K reaches the shared weight bound of 8. Deriving s from Q alone gives 4 and makes K's largest weight 16. Using different input divisors for Q and K is impossible with a single folded norm.

[smoothquant/smooth.py L74–90](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L74-L90) takes the Q input statistic for OPT's three attention projections, and the FC1 input statistic for the feed-forward norm. Neither FC2 nor the output projection gets a direct fold here. For RMSNorm the [bias-free helper](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L48-L71) divides only the gain. In [Mixtral](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L142-L160) the shared consumer list includes the router and every expert's w1 and w3. Leaving out the router would change routing even before quantization.

### Pass two fixes the inference scales

The exporter hardcodes α = 0.5. [smoothquant/calibration.py L54–130](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/calibration.py#L54-L130) repeats sampling on the smoothed model, keeping one absolute maximum each for the whole input and output tensor of each linear. Seven values per decoder layer are divided by 127. These cover the shared attention input, Q/K/V outputs, output projection input, FC1 input and FC2 input. Unlike the smoothing vector these divisions have no explicit positive floor. A zero statistic deserves inspection before conversion.

[examples/export_int8_model.py L45–56](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/examples/export_int8_model.py#L45-L56) branches after collecting both dictionaries.

- With `--export-FT`, the script saves the smoothed floating model and a separate file of raw input/output maxima. Conversion and execution in FasterTransformer are outside this path.
- Otherwise, `Int8OPTForCausalLM.from_float` replaces decoder blocks and reuses the LM head and embeddings. `save_pretrained` writes a directory whose name ends in `.pt`. See [smoothquant/opt.py L379–389](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L379-L389) and [smoothquant/opt.py L464–470](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L464-L470). [The advertised loader](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/README.md#L43-L54) can skip both passes with a prepared checkpoint. The linear, fused norm and batched matrix multiplication implementations come from external `torch_int`, as [the imports](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L15-L18) show. Their exact internal packing requires a separate inspection.

## Follow attention and test what rounding changes

[smoothquant/opt.py L54–85](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L54-L85) multiplies Q weights, bias and output scale by the attention scaling constant. Applying that constant again to logits would double count it. The QK product produces floating scores. After masking and softmax, [smoothquant/opt.py L135–207](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L135-L207) rounds `127P` to int8 for PV. The PV scale combines `1/127`, V's output step and the output projection input step. [smoothquant/opt.py L239–257](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L239-L257) pairs FC1 with ReLU and routes FC2 through a floating-output module. Both residual additions cast back to the residual dtype in [smoothquant/opt.py L286–308](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L286-L308).

**A proposed control.** For a uniform attention row over 512 visible positions, every entry rounds to zero because `127/512 < 0.5`. Constant all-one values would yield a floating weighted average of one and zero after probability rounding. Compare PV with identical quantized Q/K/V, masks and output scaling, switching only probability rounding. Measure actual row sums, PV error and held-out log loss on diffuse and concentrated heads. If the error is confined to synthetic diffuse rows and held-out loss is stable, this example alone gives little reason to change the kernel.

The [perplexity script](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/ppl_eval.py#L65-L85) loads BF16 and explicitly requests per-output-row weight rounding, per-token activation rounding and Q/K/V output rounding. [smoothquant/fake_quant.py L6–45](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L6-L45) mutates floating tensors in place. [smoothquant/fake_quant.py L103–135](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L103-L135) calls dense linear algebra. Even [direct OPT conversion](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L141-L180) with per-tensor defaults recomputes activation ranges at runtime and leaves softmax probabilities floating. Neither result verifies static O3 kernels. The [generic dispatcher](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py#L313-L351) also lacks BLOOM despite a smoothing branch.

**Separate cache check.** [smoothquant/opt.py L403–426](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L403-L426) pads input length to a multiple of 16 and trims only the returned last hidden state there. [Attention appends K/V](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/opt.py#L122-L138). For a 17-token prompt, inspect returned cache length and the next token's logits against unpadded recomputation before claiming decode equivalence.

## What fits on one 80 GB GPU?

[Table 11](https://arxiv.org/pdf/2211.10438v7#page=9) reports PyTorch OPT-30B, batch four and length 256, at 343.0 ms FP16 versus 227.6 ms O3, about 1.51×. The [real OPT demo](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/README.md#L45-L54) targets this single-A100 scale. An OPT-1.3B fold and PV test would need far less model storage. Evaluation of a prepared 30B checkpoint says little about the peak while both source and converted modules coexist. The [530B serving experiment](https://arxiv.org/abs/2211.10438v7) used eight GPUs for INT8 and sixteen for FP16. One card cannot reproduce it. Neither one calibration's wall time nor total campaign hours are established here.

[Compare implementations](../calibration.md) · [Check the arithmetic](../checks/calibration.py)
