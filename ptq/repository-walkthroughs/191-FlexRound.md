# 191 · FlexRound: Learnable Rounding based on Element-wise Division for Post-Training Quantization

[ICML 2023 manuscript](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf) · [Local manuscript text](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf) · [robotseye/FlexRound_LRQ at `59d4665145e340c0dd69627467799c53009f0833`](https://github.com/robotseye/FlexRound_LRQ/tree/59d4665145e340c0dd69627467799c53009f0833)

## The two roles of a scale

[Section 3.2, Eq. 1, p. 4](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=4) gives one symbol to the interval between adjacent reconstructed values and another to the divisor that determines the integer assigned to an individual weight. For a linear map the paper minimizes the output discrepancy $\|WX-\widehat W\widetilde X\|_F^2$. A useful rounding choice can depend on the input reaching a partially quantized model. An equally close choice in weight space may produce a larger output error.

The [linear case of Eq. 2 and Figure 2, p. 4](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=4) writes the divisor as the product of a spacing, a full matrix and an output-channel vector. The two modifiers start at one. They can subsequently change the integer assignment even while neighboring decoded levels remain exactly one grid interval apart. The release contains two methods, FlexRound and LRQ ([README.md L1–3](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/README.md#L1-L3)). The Llama 2 example makes the choice explicit.

[scripts/FlexRound/Llama-2-7b-hf-FlexRound-w4a16.sh L4–18](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/scripts/FlexRound/Llama-2-7b-hf-FlexRound-w4a16.sh#L4-L18)

```bash
channel_wise=True
dataset=c4
do_train=False
epoch=0
mode='flexround'
iters_w=5000
model_name_or_path=meta-llama/Llama-2-7b-hf
n_bits_w=4
num_samples=512
output_dir=$YOUR_OUTPUT_PATH
quantization_dataset=train
symmetric=False
clipping=False
transformer_block_size=1
w_lr=3e-3
```

The command at [scripts/FlexRound/Llama-2-7b-hf-FlexRound-w4a16.sh L20–42](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/scripts/FlexRound/Llama-2-7b-hf-FlexRound-w4a16.sh#L20-L42) overrides the parser's LRQ mode, clipping switch and learning rate ([run_clm.py L171–186](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L171-L186)). The shell invokes `python run_clm.py` by relative path. That file is at the checkout root, whereas the README first changes into the script directory ([README.md L26–35](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/README.md#L26-L35)). The trace assumes the root as working directory and populated cache and output paths. It concerns this later Llama implementation of the general linear rule.

## Build the two streams of hidden states

An ordinary training epoch count of zero leaves reconstruction enabled by the separate quantization switch ([run_clm.py L167–170](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L167-L170), [run_clm.py L602–613](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L602-L613)). The C4 path takes a training slice from the first English training shard when validation needs to be populated ([run_clm.py L355–370](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L355-L370)). Texts are concatenated and split into token blocks ([run_clm.py L519–537](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L519-L537)). Thus the sample budget counts prepared examples, which can cross document boundaries.

[run_clm.py L615–620](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L615-L620)

```python
        if model_args.num_samples is not None:
            origin_len = len(quantization_dataset)
            max_eval_samples = min(origin_len, model_args.num_samples)
            quantization_dataset = quantization_dataset.select(range(max_eval_samples))
            print('###### Using sample of total dataset ####### ')
            print('{} of {}'.format(len(quantization_dataset), origin_len))
```

[run_clm.py L625–633](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L625-L633)

```python
        quantization_source_dataloader = DataLoader(
                    quantization_dataset, shuffle=False, collate_fn=default_data_collator, batch_size=training_args.per_device_train_batch_size)
            
        model.eval()
        fp_model.eval()
        reconstruction = REM_fast(
                            model = model, fp_model = fp_model, data_loader = quantization_source_dataloader, 
                            w_lr= model_args.w_lr, iters = model_args.iters_w, num_samples = model_args.num_samples,
                            fp16 = model_args.recon_fp16, n_bits = model_args.n_bits_w, mode = model_args.mode, batch_size=training_args.per_device_train_batch_size, channel_wise = model_args.channel_wise, symmetric = model_args.symmetric, clipping = model_args.clipping,
```

The initial loader visits the selected prefix in order. The wrapper at [quant/REM_fast.py L75–97](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L75-L97) intercepts the first decoder block, then advances through the decoder one block at a time. At the first block both paths start from the same inputs ([quant/cached_loader_fast.py L24–39](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/cached_loader_fast.py#L24-L39)). Later the reference cache takes its previous full-precision output as the next input ([quant/cached_loader_fast.py L46–64](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/cached_loader_fast.py#L46-L64)). The candidate cache advances separately by running the block whose weights have just been installed ([quant/REM_fast.py L139–143](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L139-L143), [quant/cached_loader_fast.py L82–92](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/cached_loader_fast.py#L82-L92)).

[quant/cached_loader_fast.py L99–103](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/cached_loader_fast.py#L99-L103)

```python
    def __getitem__(self, index):
        return self.cached_q_input[index], self.cached_fp_output[index], self.cached_fp_input[index] 

    def __len__(self):
        return len(self.cached_q_input)
```

The tuple order matters. Its first item already contains accumulated quantization effects. The second is the target from the reference network. The third is the reference input. Although `input_prob` defaults to 0.5 ([quant/REM_fast.py L23–27](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L23-L27)), the training loop below reads item three into `cur_sym` and sends only the first item into the block. The nonzero option enables caching. There is no 50–50 mixture of inputs in this update.

[quant/REM_fast.py L99–103](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L99-L103)

```python
            cached_dataloader = DataLoader(
                cached_data,
                shuffle=True,
                batch_size = max(self.data_loader.batch_size, 2)
                )
```

The outer loader's batch size is one. This inner shuffled loader uses at least two cached entries per step. Given 512 entries, that yields 256 reconstruction batches per pass. The wrapper reuses positions and a mask constructed from the first loader batch ([quant/REM_fast.py L68–73](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L68-L73)), an assumption worth retaining for fixed-length calibration.

## Initialize a grid per output row

The independent decoder block receives the attention module, MLP and normalization modules of the candidate ([quant/REM_fast.py L105–120](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L105-L120)). The replacement list at [quant/REM_fast.py L194–210](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L194-L210) covers the query, key, value, output, gate, down and up projections. Each wrapper retains the original weight and delegates to its own quantizer ([quant/UniformQuantizationLinear.py L18–23](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformQuantizationLinear.py#L18-L23), [quant/UniformQuantizationLinear.py L37–50](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformQuantizationLinear.py#L37-L50)). The objective is applied after all seven projections have acted.

[Equation 1, p. 4](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=4) permits replacing a scalar spacing by a vector for per-channel quantization. This script uses that extension. For a mixed-sign matrix, the initialization selects the two-dimensional search routine ([quant/UniformAffineQuantizer.py L216–226](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L216-L226)), takes row extrema and includes zero in the range ([quant/UniformAffineQuantizer.py L169–180](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L169-L180)). The number of search iterations is zero with clipping disabled ([quant/UniformAffineQuantizer.py L56–58](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L56-L58), [quant/UniformAffineQuantizer.py L181–193](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L181-L193)). The original extrema therefore survive. Disabling the search does not remove code saturation in the forward pass.

[quant/UniformAffineQuantizer.py L133–142](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L133-L142)

```python
    def calculate_qparams(self, min_val, max_val):
        quant_min, quant_max = 0., self.n_levels - 1
        min_val_neg = torch.min(min_val, torch.zeros_like(min_val))
        max_val_pos = torch.max(max_val, torch.zeros_like(max_val))
        
        if not self.sym:
            scale = (max_val_pos - min_val_neg) / float(quant_max - quant_min)
            scale = torch.max(scale, self.eps)
            zero_point = quant_min - torch.round(min_val_neg / scale)
            zero_point = torch.clamp(zero_point, quant_min, quant_max)
```

For four bits the denominator is 15. The zero code is the rounded distance from the lower bound to zero measured in steps, bounded to the available range. The initializer reshapes both outputs to one column per output row ([quant/UniformAffineQuantizer.py L232–241](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L232-L241)).

[quant/UniformAffineQuantizer.py L66–72](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L66-L72)

```python
        if not self.inited:
            self.delta, self.zero_point = self.init_quantization_scale(org_weight.detach(), self.channel_wise)

            if self.mode == 'flexround':
                self.delta1 = torch.nn.Parameter( torch.log(self.delta).detach() )
                self.delta2 = torch.nn.Parameter(torch.zeros_like(org_weight)) 
                self.delta3 = torch.nn.Parameter(torch.zeros_like(org_weight[:, 0].unsqueeze(-1)))
```

If $W$ is $m\times d$, the three log parameters have shapes $m\times1$, $m\times d$ and $m\times1$. Their exponentials are respectively the learned spacing $s_i$, element modifier $a_{ij}$ and row modifier $b_i$. Zero log modifiers implement the paper's initialization to one. The zero code itself is outside these three trainable tensors.

## Encode, saturate and reconstruct

The fourth and fifth offsets start absent ([quant/UniformAffineQuantizer.py L46–51](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L46-L51)). The FlexRound branch leaves them that way. Consequently the expression after the conditional's `else` is the active divisor. The matrix product in the other arm belongs to a separate parameterization.

[quant/UniformAffineQuantizer.py L109–113](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L109-L113)

```python
    def forward(self, x: torch.Tensor):
        if not self.sym:
            x_int = round_ste.apply(x / (self.delta1 + torch.matmul(self.delta2, self.delta3) + self.delta4 + self.delta5).exp()) if self.delta4 is not None else round_ste.apply(x / (self.delta1 + self.delta2 + self.delta3).exp())
            x_quant = torch.clamp(x_int, -self.zero_point, self.n_levels - 1 - self.zero_point)
            x_dequant = x_quant * self.delta1.exp()
```

For a row with fixed zero code $z_i$ this computes

$$
q_{ij}=\operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W_{ij}}{s_i a_{ij} b_i}\right),-z_i,15-z_i\right),\qquad
\widehat W_{ij}=s_i q_{ij}.
$$

Shifting the saturation interval saves adding the integer offset before clamping and subtracting it afterward. Only the spacing appears in the decoder. For example, at spacing 0.25 and weight 0.6 the unmodified code is two. Halving the element modifier changes the ratio from 2.4 to 4.8. If the row permits code five, the reconstruction moves from 0.5 to 1.25. A learned divisor can select a level outside the two adjacent to the original weight.

[quant/UniformAffineQuantizer.py L8–15](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformAffineQuantizer.py#L8-L15)

```python
class round_ste(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs):
        return torch.round(inputs)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output 
```

[Proposition 3.1, p. 4](https://proceedings.mlr.press/v202/lee23h/lee23h.pdf#page=4) relates the gradient to the original weight. With a straight-through rounding derivative and an unsaturated code, differentiating the implemented reconstruction with respect to $\log a_{ij}$ gives $-W_{ij}/(a_{ij}b_i)$. The upstream output gradient still multiplies this term. At saturation the clamp can suppress it. The row modifier also aggregates contributions from multiple entries. Those qualifications explain why a large weight need not move farther in every update.

## Which error is optimized?

[quant/REM_fast.py L229–236](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L229-L236)

```python
        for name, module in block_q.named_modules():
            if isinstance(module, UniformAffineQuantizer):
                print(f'Weight: {name}')
                w_para += [getattr(module, 'delta' + str(idx+1)) for idx in range(5) if getattr(module, 'delta' + str(idx+1)) is not None]

        all_params = [ {'params': w_para, 'lr': self.w_lr}]
        optimizer = torch.optim.Adam(all_params)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.iters, eta_min=0.)
```

The optimizer visits the nonempty offsets in all seven quantizers together. In this branch each has three. Original weights and normalization parameters are absent from the Adam group. The schedule starts at the launcher's 0.003 and anneals to zero over the requested iterations. Integer division and a remainder implement the loop ([quant/REM_fast.py L245–252](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L245-L252)). With the cache size above, 5,000 iterations consist of 19 full passes and 136 additional batches.

[quant/REM_fast.py L254–265](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L254-L265)

```python
                cur_inp, cur_sym = batch[0].squeeze(1).to(device), batch[-1].squeeze(1).to(device)
                cur_out = batch[1].to(device)

                optimizer.zero_grad()
                
                with torch.cuda.amp.autocast(enabled = self.fp16):
                    if 'llama' in self.modelName:
                        out_quant = block_q(hidden_states=cur_inp.float(), attention_mask=self.attention_mask, position_ids=self.position_ids)
                    else:
                        out_quant = block_q(hidden_states=cur_inp.float())
                    cur_out = cur_out.squeeze(1)
                    err = loss_func(out_quant, cur_out)
```

The selected MSE branch at [quant/loss.py L38–42](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/loss.py#L38-L42) delegates to a function whose reduction depends on tensor shape.

[quant/loss.py L4–13](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/loss.py#L4-L13)

```python
def lp_loss(pred, tgt, p=2.0, reduction='none'):
    if 'tuple' in str(type(pred)):
        pred = pred[0]
    if 'tuple' in str(type(tgt)):
        tgt = tgt[0]

    if reduction == 'none':
        return (pred - tgt).abs().pow(p).sum(1).mean()
    else:
        return (pred - tgt).abs().pow(p).mean()
```

For a decoder output shaped batch by sequence by hidden width, the sum is over sequence and the mean is over batch and width. This is a constant multiple of the squared Frobenius discrepancy for fixed shapes. The mode called `relaxation` contributes exactly zero to the returned loss ([quant/loss.py L52–64](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/loss.py#L52-L64)). Mixed-precision scaling, backward, optimizer and scheduler calls follow at [quant/REM_fast.py L267–273](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L267-L273). There is no extra learned rounding penalty in this path.

## What the saved model contains

The driver casts the block to half precision before materializing its weights ([quant/REM_fast.py L123–133](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L123-L133)). The key projection illustrates the destructive conversion.

[quant/REM_fast.py L156–160](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L156-L160)

```python
                block.self_attn.k_proj.quantized_weight = nn.Parameter(block.self_attn.k_proj.weight_quantizer(block.self_attn.k_proj.org_weight).clone().detach(), requires_grad=False)
                delattr(block.self_attn.k_proj, 'org_weight')
                for i in range(5):
                    delattr(block.self_attn.k_proj.weight_quantizer, 'delta' + str(i+1))
                delattr(block.self_attn.k_proj, 'weight_quantizer')
```

The same pattern continues through [quant/REM_fast.py L161–190](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/REM_fast.py#L161-L190). The fitted offsets disappear and the detached reconstructed tensor becomes the projection parameter. A later call takes the second branch below.

[quant/UniformQuantizationLinear.py L30–35](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/quant/UniformQuantizationLinear.py#L30-L35)

```python
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.quantized_weight is None:
            weight = self.weight_quantizer(self.org_weight)
        else:
            weight = self.quantized_weight
        return F.linear(inputs, weight, self.bias)
```

After evaluation the trainer saves the custom model at [run_clm.py L679–680](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/run_clm.py#L679-L680). The conversion script is under `util` in this revision, though the example at [README.md L48–56](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/README.md#L48-L56) says `utils`. It reads a sharded checkpoint and copies the reconstructed tensors into ordinary projection weights ([util/transform.py L70–87](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/util/transform.py#L70-L87)), then saves the converted model ([util/transform.py L103–103](https://github.com/robotseye/FlexRound_LRQ/blob/59d4665145e340c0dd69627467799c53009f0833/util/transform.py#L103-L103)). Four bits constrain each row's rounding rule. The shown serialization holds dense decoded values and establishes no four-bit packing or integer inference kernel.
