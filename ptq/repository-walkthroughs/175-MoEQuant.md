# 175 · MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance

[ICML 2025 manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf) · [chenzx921020/MoEQuant at `d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0`](https://github.com/chenzx921020/MoEQuant/tree/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0)

MoEQuant changes two different distributions in calibration. Expert-balanced self-sampling (EBSS) changes which text reaches the model. Affinity-guided quantization (AGQ) changes how much a routed token contributes to one expert's reconstruction objective. The second change can act on any calibration corpus. The released Mixtral example exposes enough of the pipeline to distinguish the two, including several breaks between the advertised command and the supplied functions.

## 1. Resolve the command before interpreting the switches

The root README still describes forthcoming instructions ([README.md L30–38](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/README.md#L30-L38)). The nested instructions give a concrete command from the `code` directory.

[code/README.md L26–26](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/README.md#L26-L26)

```bash
CUDA_VISIBLE_DEVICES=0 python fake_quant/main.py --model /ssd/model/mixtral_8x7b_v1 --fp32_had  --a_bits 16 --w_bits 4 --v_bits 16 --k_bits 16 --bsz 1 --w_clip --save_qmodel_path ./moequant_mixtral_base.pth --quant_test --nsamples 128  --human_res ./res_moe_mixtral_base --EBSS_calib --calib_path ./gen_data/EBSS_mixtral_8x7b.json  --rotate --AGQ_GPTQ
```

The parser treats the model name as a choice from a list including the indicated absolute path ([code/fake_quant/utils.py L19–28](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/utils.py#L19-L28), [code/fake_quant/utils.py L81–84](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/utils.py#L81-L84)). The Mixtral branch loads the bundled model class in FP16, fixes a sequence length of 2,048 and creates a tokenizer ([code/fake_quant/main.py L129–143](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L129-L143)). The example asks for four-bit weights, 16-bit activations, keys and values, weight clipping, rotation, 128 sequences and both MoE switches.

[code/fake_quant/main.py L145–151](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L145-L151)

```python
    # Rotate the weights
    if args.rotate:
        rotation_utils.fuse_layer_norms(model)
        rotation_utils.rotate_model(model, args)      
        utils.cleanup_memory(verbos=True)
        qlayers = model.model.layers
        if args.online_hadamard:
```

At this revision `rotation_utils` has neither a definition nor an import for `fuse_layer_norms`. The direct attribute call precedes the defined rotation function ([code/fake_quant/rotation_utils.py L1–11](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/rotation_utils.py#L1-L11), [code/fake_quant/rotation_utils.py L214–237](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/rotation_utils.py#L214-L237)). Thus even with the listed model and dependencies, the printed rotated path encounters a missing helper. Reading the available rotation code separately, the router, expert gate projection and expert up projection receive the same right-side change of coordinates. The expert down projections receive the transpose on the left ([code/fake_quant/rotation_utils.py L107–119](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/rotation_utils.py#L107-L119), [code/fake_quant/rotation_utils.py L138–150](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/rotation_utils.py#L138-L150)). The independent `online_hadamard` switch defaults off ([code/fake_quant/utils.py L91–102](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/utils.py#L91-L102)), so the `fp32_had` argument alone would not enter the online setup.

The following stages describe the source after that call, conditional on supplying its missing prerequisite. They do not establish a successful execution.

## 2. Distinguish self-sampling from reading a sample file

**Main body.** [§4.2, pp. 4–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=4) aims to improve coverage of rarely activated experts. [Eqs. 11–14, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=5) accumulate token log probabilities, extend a bounded number of candidate prefixes and prune paths using a term for expert imbalance. The [deferred calculation on p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=6) evaluates balance on the parent sequence. All token extensions of a given parent therefore share the balance term at that step, avoiding one model evaluation per possible next token.

[code/fake_quant/main.py L186–195](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L186-L195)

```python
            if args.EBSS_calib:
                dataset = []
                cnt = 0
                with open(args.calib_path, encoding='utf-8') as file:
                    for line in file:
                        dataset.append(json.loads(line))
                        cnt = cnt +1
                        if cnt==args.nsamples:
                            break
                trainloader = torch.utils.data.DataLoader(dataset, batch_size=1,shuffle=True) 
```

The `EBSS_calib` branch consumes precomputed JSON records, stops at the requested count and shuffles the resulting subset in a batch-size-one loader. A shuffle after this loop cannot introduce record 129 into a 128-record subset. The documented file path is `./gen_data/EBSS_mixtral_8x7b.json`. The bundled example is `code/EBSS_data/EBSS_mixtral.jsonl` ([code/README.md L16–17](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/README.md#L16-L17)). The latter has 600 records, each with a `text` field. The command's path is absent from the checkout. The text supplies candidate calibration samples, without the per-step expert counts or probabilities needed to verify the search that generated them.

[code/fake_quant/main.py L204–209](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L204-L209)

```python
            bit_settings = None
            if args.AGQ_GPTQ:
                quantizers = gptq_utils_moe.gptq_fwrd(model, tokenizer, trainloader, utils.DEV, args, bit_settings)
            else:
                quantizers = gptq_utils.gptq_fwrd(model, tokenizer, trainloader, utils.DEV, args, bit_settings)
            save_dict["w_quantizers"] = quantizers
```

The second flag independently chooses the solver. The regular data-loader branch is also available ([code/fake_quant/main.py L196–201](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L196-L201)). Neither the solver name nor the presence of text records establishes that Eqs. 13–14 ran in this invocation.

## 3. Check the interface into the first decoder block

The expert-aware driver turns off caching and allocates a tensor with sample, sequence and hidden axes. A catcher stores the first block's input, attention mask and position IDs ([code/fake_quant/gptq_utils_moe.py L187–212](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L187-L212)). The next choice uses a different argument name from the loader.

[code/fake_quant/gptq_utils_moe.py L213–220](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L213-L220)

```python
    for batch in dataloader:
        try:
            if args.llmqat_calib:
                texts = batch["text"]
                queries = [build_prompt(query) for query in texts]
                tokenizer.pad_token = tokenizer.eos_token# for mixtral
                inputs = tokenizer(queries, return_tensors="pt", truncation=True, max_length=model.seqlen,padding=True).to(dev)
                inputs['input_ids'] =  F.pad(inputs['input_ids'],(0,model.seqlen-inputs['input_ids'].shape[1]))
```

[code/fake_quant/gptq_utils_moe.py L223–228](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L223-L228)

```python
                model(inputs['input_ids'])
            else:
                # model(batch.to(dev))
                model(batch[0].to(dev))
        except ValueError:
            pass
```

The parser registers `AGQ_GPTQ`, `EBSS_calib` and `calib_path` ([code/fake_quant/utils.py L140–142](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/utils.py#L140-L142)). It does not define `llmqat_calib`, which the worker accesses directly. The driver obtains its namespace from that parser ([code/fake_quant/main.py L98–100](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L98-L100), [code/fake_quant/utils.py L203–234](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/utils.py#L203-L234)). A missing attribute would raise an exception outside the shown `ValueError` handler. A false value would instead index the dictionary batch with 0. The text branch expects the actual field, passes it through an identity prompt builder ([code/fake_quant/gptq_utils_moe.py L176–177](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L176-L177)), pads the token IDs to the model sequence length and passes those IDs alone. It does not supply the tokenizer's attention mask in that call. Padding can therefore affect both expert traffic and the fitted statistics. The stored replay mask and position IDs are taken from a shared cache after the loop ([code/fake_quant/gptq_utils_moe.py L236–238](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L236-L238)).

## 4. Locate the router relative to the rounding decisions

**Paper.** [Eqs. 15–17, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=6) express a routed contribution as $c_i E(x_i)$ and discuss how the gate affects the expert projections. In the bundled model `w1` feeds the activation, `w3` supplies its elementwise partner and `w2` maps the product back to the residual stream ([code/mixtral_model/modeling_mixtral.py L799–808](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/mixtral_model/modeling_mixtral.py#L799-L808)).

[code/fake_quant/gptq_utils_moe.py L269–279](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L269-L279)

```python
        elif 'mixtral' in args.model.lower():
            seq1 = []
            seq2 = []
            for element in sequential:
                if "w2" in element:
                    seq2.append(element)
                else:
                    seq1.append(element)
            sequential = seq1+seq2
        for k in range(len(sequential)):
            sequential[k]=[sequential[k]]
```

The solver discovers linear layers recursively ([code/fake_quant/gptq_utils_moe.py L247–253](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L247-L253), [code/fake_quant/quant_utils.py L405–414](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/quant_utils.py#L405-L414)). Mixtral registers the gate before its expert list ([code/mixtral_model/modeling_mixtral.py L834–841](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/mixtral_model/modeling_mixtral.py#L834-L841)). The reordering defers all `w2` entries, and the singleton lists mean each module is calibrated and replaced separately. The input to a down projection thus reflects already rounded upstream weights.

[code/fake_quant/gptq_utils_moe.py L346–357](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L346-L357)

```python
            for jjj in range(args.nsamples):
                outs[jjj] = layer(inps[jjj].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids,cur_sample=jjj)[0]
            for h in handles:
                h.remove()
            for name in subset:
                layer_w_groupsize = args.w_groupsize
                gptq[name].fasterquant(
                    percdamp=args.percdamp, groupsize=layer_w_groupsize, actorder=args.act_order, static_groups=False
                )
                quantizers['model.layers.%d.%s' % (i, name)] = gptq[name].quantizer
                gptq[name].free()
                if name=='mlp.gate' or name == 'block_sparse_moe.gate':
```

[code/fake_quant/gptq_utils_moe.py L366–371](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L366-L371)

```python
                    def save_gate_res_mixtral(module, inp, out):
                        routing_score = F.softmax(out, dim=1, dtype=torch.float)
                        routing_score, selected_expert = torch.topk(routing_score, 2, dim=-1)
                        routing_score /= routing_score.sum(dim=-1, keepdim=True)
                        routing_scores.append(routing_score.tolist())
                        selected_experts.append(selected_expert.tolist())
```

The router is itself processed by `fasterquant` **before** its replay hook collects scores ([code/fake_quant/gptq_utils_moe.py L372–384](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L372-L384)). The hook computes a float softmax, keeps two experts per token and renormalizes the pair. For example, a token with selected probabilities 0.45 and 0.15 contributes weights 0.75 and 0.25. This agrees with the two-expert configuration of the model's own normalization ([code/mixtral_model/modeling_mixtral.py L859–865](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/mixtral_model/modeling_mixtral.py#L859-L865)). The Qwen hook retains four raw probabilities and DeepSeek reads the indices and scores returned by its gate ([code/fake_quant/gptq_utils_moe.py L358–365](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L358-L365)). Different model branches should not be assigned a common normalization without checking their hooks.

## 5. Match a score to its expert input and derive the metric

The Mixtral hook is restricted to names under `block_sparse_moe.experts`. The expert number comes from the third component of the dotted name ([code/fake_quant/gptq_utils_moe.py L313–317](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L313-L317), [code/fake_quant/gptq_utils_moe.py L330–335](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L330-L335)). Replay passes the sample index through the block. The model places it on all three expert projections, gathers the selected rows and combines routed outputs ([code/mixtral_model/modeling_mixtral.py L880–897](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/mixtral_model/modeling_mixtral.py#L880-L897), [code/mixtral_model/modeling_mixtral.py L964–964](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/mixtral_model/modeling_mixtral.py#L964-L964)).

[code/fake_quant/gptq_utils_moe.py L40–48](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L40-L48)

```python
    def add_batch_score(self, routing_scores,selected_experts,expert_num, expert_sum,inp, out):
        expert_mask = torch.nn.functional.one_hot(selected_experts[self.layer.cur_sample], num_classes=expert_sum).permute(2, 1, 0)
        idx, top_x = torch.where(expert_mask[expert_num])
        s = routing_scores[self.layer.cur_sample][top_x, idx, None].to(inp.device)
        s1 = torch.sqrt(s)
        inp = inp*s1
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
```

The one-hot tensor is permuted to expert, selected slot and token axes. The model and accumulator use the same `where` convention. The paired token and slot indices recover the matching score even if a given expert was the runner-up for one token and the winner for another.

[code/fake_quant/gptq_utils_moe.py L50–57](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L50-L57)

```python
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        # self.H += 2 / self.nsamples * inp.matmul(inp.t())
        self.H += inp.matmul(inp.t())
```

For the routed input columns $X=[x_1,\ldots,x_b]$, scaling each by $\sqrt{c_i}$ gives the statistic in [Eq. 19, p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=7), up to the implementation's running factor $2/N$,

$$
(X\operatorname{diag}(\sqrt c))(X\operatorname{diag}(\sqrt c))^\top
=\sum_i c_i x_i x_i^\top.
$$

For a two-dimensional expert input the added leading axis makes `tmp` one. The normalization then counts calls rather than the sum of selected affinities. The weighting inside the product matches [Eq. 18, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25aa/chen25aa.pdf#page=6), a linear weighting of squared reconstruction error. Squaring the already gated output difference would introduce $c_i^2$. With inputs $(2,0)$ and $(0,2)$ and affinities 0.75 and 0.25 the unnormalized diagonals are $(3,1)$, compared with $(2.25,0.25)$ under that alternative.

## 6. Follow the weighted statistic into the saved model

The defaults leave activation ordering off, grouping at −1, symmetric weights on and damping at 1% ([code/fake_quant/utils.py L120–136](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/utils.py#L120-L136)). The solver configures a per-output-row quantizer with the requested clipping search ([code/fake_quant/gptq_utils_moe.py L286–299](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L286-L299)). Four bits give signed codes −8 through 7. Initial scale is maximum absolute value divided by seven, with a small lower bound on the maximum ([code/fake_quant/quant_utils.py L30–39](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/quant_utils.py#L30-L39), [code/fake_quant/quant_utils.py L279–315](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/quant_utils.py#L279-L315)).

[code/fake_quant/quant_utils.py L323–331](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/quant_utils.py#L323-L331)

```python
        if self.mse:
            best = torch.full([x.shape[0]], float('inf'), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                if self.sym:
                    scale1 = xmax1 / self.maxq
```

[code/fake_quant/quant_utils.py L340–348](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/quant_utils.py#L340-L348)

```python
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

The default grid tests 80 factors from 1 to 0.21. Its rowwise clipping loss uses power 2.4. The gate weights enter the feedback statistic, while this grid fit sees the weight tensor. The fitter runs before the zero-diagonal repair ([code/fake_quant/gptq_utils_moe.py L82–93](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L82-L93)).

[code/fake_quant/gptq_utils_moe.py L112–118](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L112-L118)

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

[code/fake_quant/gptq_utils_moe.py L144–155](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L144-L155)

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

The damped inverse factor propagates the normalized rounding residual inside the working block and into later blocks. The routine writes a reconstructed dense weight in the original dtype ([code/fake_quant/gptq_utils_moe.py L159–162](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L159-L162)). A final forward pass supplies inputs for the next decoder block, and the original cache setting is restored ([code/fake_quant/gptq_utils_moe.py L399–413](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/gptq_utils_moe.py#L399-L413)).

[code/fake_quant/main.py L215–217](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L215-L217)

```python
        if args.save_qmodel_path:
            save_dict["model"] = model.state_dict()
            torch.save(save_dict, args.save_qmodel_path)
```

The save dictionary includes the state and quantizer objects. The separate reload option reads the model state with non-strict matching ([code/fake_quant/main.py L174–181](https://github.com/chenzx921020/MoEQuant/blob/d77ba1b7f31f4131a90798f5a6df5bf5d3b414b0/code/fake_quant/main.py#L174-L181)). This is evidence for simulated low-bit reconstruction. The command does not demonstrate a packed four-bit expert kernel, and the rotation, data path and argument mismatches above leave the complete published recipe unverified.
