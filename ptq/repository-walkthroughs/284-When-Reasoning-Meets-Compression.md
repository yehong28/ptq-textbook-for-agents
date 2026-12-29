# When Reasoning Meets Compression | What does a module score measure?

**Nan Zhang et al.** *When Reasoning Meets Compression: Understanding the Effects of LLMs Compression on Large Reasoning Models*, ICLR 2026. [Paper](https://openreview.net/pdf?id=2za3iNkwXn) · [Archived text](https://openreview.net/pdf?id=2za3iNkwXn) · [Pinned source](https://github.com/psunlpgroup/Compression-Effects/tree/92c6fb45380c178ff198368631eabb76d3e6328c)

The paper asks which parts of a reasoning model lose importance after compression. The released example starts with saved answers and behavior annotations for a four-bit AWQ model. It computes directions in activation space and projects loss gradients onto one such direction. The most consequential implementation choices concern which tokens, spans and examples count toward each mean.

**Source boundary.** The checkout is `ptq/codebases/git-clones/psunlpgroup/Compression-Effects/92c6fb45380c178ff198368631eabb76d3e6328c` at commit `92c6fb45380c178ff198368631eabb76d3e6328c`. The README identifies the example model as AWQ-quantized R1-Distill-Llama-8B and gives two commands ([README.md, L12–L28](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/README.md#L12-L28)). The first writes four direction files. The second consumes the backtracking file. The release does not build the quantized model, regenerate the annotations or run the full benchmark comparison.

## 1. The analysis pool contains 120 prompt–answer pairs

**Main body.** The mechanistic interpretation section ([p. 3](https://openreview.net/pdf?id=2za3iNkwXn#page=3)) uses GPT-4o to mark four behaviors across 30 instances from each of four benchmarks. The data files distinguish the larger benchmark output pool from the subset with annotation.

[compute_u.py, L32–L32](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L32-L32) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
all_d = ['AIME_2024', 'FOLIO', 'temporal_sequences', 'MuSiQue100']
```

[compute_u.py, L90–L97](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L90-L97) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
for z in range(len(all_d)):
    for j in range(30):
        print(j)
        with open("output/AWQ_R1_Distill_Llama_8B/" + all_d[z] + "/" + str(j) + ".txt", "r", encoding="utf-8") as f:
            original = total_input_all[z][j] + f.read()

        with open("output/AWQ_R1_Distill_Llama_8B_output_annotated/" + all_d[z] + "/" + str(j) + ".txt", "r", encoding="utf-8") as f:
            annotated = f.read()
```

The program constructs AIME prompts from the training split of the named dataset and FOLIO prompts from its validation split. It reads Temporal Sequences and MuSiQue from local JSON files ([compute_u.py, L35–L64](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L35-L64)). The prompt is concatenated with the saved response for indexing. The first 30 integer filenames are used for each benchmark. There is no fresh generation or random subsampling in this loop.

An independent count of the pinned [output directories](https://github.com/psunlpgroup/Compression-Effects/tree/92c6fb45380c178ff198368631eabb76d3e6328c/output) gives the following inventory. The last two columns count matches of the six-label section pattern used by the scripts, before testing whether each snippet aligns to the original response.

| Dataset | Saved outputs | Annotations | Files with backtracking | Backtracking sections |
|---|---:|---:|---:|---:|
| AIME 2024 | 30 | 30 | 25 | 579 |
| FOLIO | 203 | 30 | 20 | 63 |
| Temporal Sequences | 250 | 30 | 9 | 112 |
| MuSiQue | 100 | 30 | 0 | 0 |
| Total | 583 | 120 | 54 | 754 |

Equal numbers of annotated examples do not imply equal influence on a span average. Before alignment, AIME alone contributes 579 of 754 candidate backtracking sections. The number of retained spans depends on the matching procedure.

## 2. The span boundaries differ from an inclusive reading

The first script loads a local compressed model and a separate tokenizer. Its hooks detach the outputs of Q, K, V and attention output projections plus MLP gate, up and down projections ([compute_u.py, L11–L29](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L11-L29)). The accumulation arrays assume 32 layers, with widths 4,096, 1,024 and 14,336 depending on the projection ([compute_u.py, L67–L85](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L67-L85)). This yields 224 module sites.

[compute_u.py, L114–L119](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L114-L119) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
        labels = [
            "initializing", "deduction", "adding-knowledge",
            "example-testing", "uncertainty-estimation", "backtracking",
        ]
        seg_re = re.compile(r'\["(' + "|".join(labels) + r')"\]\s*(.*?)\s*\["end-section"\]', re.DOTALL)
        segments = [{"label": m.group(1), "text": m.group(2).strip()} for m in seg_re.finditer(annotated)]
```

The parser recognizes six labels, including initializing and deduction. The later loop retains only the four selected behaviors. It uses a fast tokenizer's character offsets and checks the length against the recorded activation sequence ([compute_u.py, L121–L133](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L121-L133)). The aligner chooses the largest contiguous exact match between the marked text and the original prompt plus output.

[compute_u.py, L143–L150](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L143-L150) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
                sm  = difflib.SequenceMatcher(None, original, raw)
                # find the longest matching contiguous block
                match = max(sm.get_matching_blocks(), key=lambda b: b.size)

                # how much of the snippet did we cover?
                coverage = match.size / len(raw)
                if coverage < threshold:
                    continue
```

The threshold is 0.90 of the marked snippet's character length. Failed matches are skipped. For accepted snippets, only the matched substring determines the token bounds. The final offset test identifies the token *containing* the last matched character ([compute_u.py, L156–L171](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L156-L171)).

[compute_u.py, L172–L176](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L172-L176) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
            if flag:
                D_plus_count[c] += 1
                rows = []
                for indices in target_indices:
                    rows += list(range(indices[0]-5, indices[1]))
```

The range includes the five preceding tokens specified on [p. 3](https://openreview.net/pdf?id=2za3iNkwXn#page=3), but its upper endpoint is exclusive. For matched tokens 20 through 23, the code takes rows 15 through 22. It omits token 23. Overlapping ranges can contribute duplicate rows, and a start earlier than token five can yield negative tensor indices. These are properties of the indexing rule. Their incidence in the data remains unmeasured.

## 3. Four behavior slots share one positive accumulator

**Main body.** The difference-of-means formula ([p. 3](https://openreview.net/pdf?id=2za3iNkwXn#page=3), [p. 4](https://openreview.net/pdf?id=2za3iNkwXn#page=4)) forms a separate direction for each behavior. The intended positive statistic averages the marked rows in each qualifying instance. The background averages all instances, including positives. The direction is then rescaled to the norm of a global token mean.

The background calculation does maintain two different sums. The first gives one mean per instance, and the second pools all tokens for normalization ([compute_u.py, L99–L110](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L99-L110)). The positive side has a more serious issue.

[compute_u.py, L73–L78](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L73-L78) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
        if m in ["q_proj", "o_proj", "down_proj"]:
            D_plus_act[l_m] = [torch.zeros(4096, device=torch.device('cuda'))] * 4
            D_minus_act[l_m] = torch.zeros(4096, device=torch.device('cuda'))
            total_sum[l_m] = torch.zeros(4096, device=torch.device('cuda'))
        elif m in ["k_proj", "v_proj"]:
            D_plus_act[l_m] = [torch.zeros(1024, device=torch.device('cuda'))] * 4
```

Python list repetition copies references. Each of the four positions in one module's positive list therefore points to the **same tensor**. The gate and up projections use the same initialization pattern ([compute_u.py, L81–L84](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L81-L84)). The subsequent update mutates that tensor in place.

[compute_u.py, L177–L180](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L177-L180) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
                for layer in range(32):
                    for m in all_modules:
                        l_m = "layer_" + str(layer) + "_" + m
                        D_plus_act[l_m][c] += torch.mean(activations[l_m][rows, :], 0).cuda()
```

Suppose one positive instance contributes vector b to backtracking and another contributes vector e to example testing. The shared storage holds b + e in both slots. The per-behavior counts remain separate. In the actual four-way loop, the common numerator accumulates contributions from every behavior. This differs from four independently accumulated positive means.

[compute_u.py, L191–L194](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L191-L194) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
            temp_u = D_plus_act[l_m][c] / D_plus_count[c] - D_minus_act[l_m] / 120
            a_overall_mean = total_sum[l_m] / total_len
            u[l_m] = temp_u * (torch.norm(a_overall_mean, p=2) / torch.norm(temp_u, p=2))
            u[l_m] = u[l_m].cpu()
```

Different denominators and subtraction of the common background can still yield different directions. Different output files therefore do not establish isolation of the behaviors. The background denominator is also fixed at 120 even if the token-length mismatch branch stops a dataset early. Normalization divides by the direction's norm without an explicit zero guard. These observations concern the pinned script. The release alone cannot establish whether the authors used the same version for the published plots.

## 4. Attribution is averaged per accepted span

**Main body.** The attribution formula ([p. 4](https://openreview.net/pdf?id=2za3iNkwXn#page=4)) pairs the normalized direction with the derivative of sequence cross-entropy with respect to a module's activation. This is a first-order estimate around the current model. It does not directly measure an accuracy change after replacing a weight matrix.

The first command writes CPU direction dictionaries under `all_u` ([compute_u.py, L185–L198](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_u.py#L185-L198)). The second explicitly opens one of them.

[compute_attpatching.py, L12–L13](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L12-L13) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
with open('all_u/backtracking_u_AWQ_Llama_8B_new.pkl', 'rb') as f:
    u_dict = pickle.load(f)
```

It rebuilds the same prompts, loads the compressed model with automatic placement and registers hooks at the same projections. These hooks keep the graph so that gradients on intermediate tensors are available ([compute_attpatching.py, L15–L51](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L15-L51), [compute_attpatching.py, L62–L81](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L62-L81)).

[compute_attpatching.py, L54–L60](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L54-L60) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
def make_hook(name):
    def hook(module, input, output):
        # store the activation *with* grad
        acts[name] = output
        output.retain_grad()
        return None
    return hook
```

After redoing character alignment, it selects backtracking and enters a separate loop for each matched span ([compute_attpatching.py, L85–L110](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L85-L110), [compute_attpatching.py, L112–L143](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L112-L143)). Changing only the filename would leave this behavior predicate unchanged.

[compute_attpatching.py, L144–L152](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L144-L152) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
        if flag:
            for indices in target_indices:
                count += 1
                tokenized_input = tokenizer(original, return_tensors="pt", return_offsets_mapping=True)
                input_ids = tokenized_input["input_ids"][:, :indices[1]].to(model.device)
                attention_mask = tokenized_input["attention_mask"][:, :indices[1]].to(model.device)

                labels = input_ids.clone()
                labels[0, :indices[0]] = -100
```

This pass truncates the sequence before the token identified as the inclusive end. It masks all labels before the marked start. The preceding five context tokens from the first pass can still condition subsequent tokens, but they are outside the explicit loss target and gradient averaging slice. For a standard shifted causal language-model loss, the activation immediately before the first target helps predict it. Starting the activation slice at the first target omits that preceding row.

[compute_attpatching.py, L154–L162](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L154-L162) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                model.zero_grad()
                loss.backward()

                for name, act in acts.items():
                    grad = torch.squeeze(acts[name].grad)[indices[0]:indices[1], :]
                    grad_mean = torch.mean(grad, 0)
                    total[name] += torch.abs(torch.dot(u_dict[name].to(grad_mean.device), grad_mean))
```

The scalar is the absolute value of the dot product after averaging the activation gradients over positions. Opposing token gradients can cancel within one span. Opposite-signed span scores cannot cancel across spans because the absolute value is already taken. The denominator increments once per accepted span, unlike the first stage's count of qualifying outputs.

## 5. The serialized scores precede the paper's comparison

[compute_attpatching.py, L168–L174](https://github.com/psunlpgroup/Compression-Effects/blob/92c6fb45380c178ff198368631eabb76d3e6328c/compute_attpatching.py#L168-L174) · commit `92c6fb45380c178ff198368631eabb76d3e6328c`

```python
for layer in range(32):
    for m in all_modules:
        l_m = "layer_" + str(layer) + "_" + m
        total[l_m] = (total[l_m] / count).cpu()

with open('attpaching/backtracking_entropy_attpatch_AWQ_Llama_8B.pkl', 'wb') as f:
    pickle.dump(total, f)
```

The final dictionary contains mean absolute projections for one model and one behavior. The output directory is spelled `attpaching` in this script. The local model, tokenizer, `all_u` and result directories are external prerequisites. The two commands do not create the missing directories.

The paper defines relative importance by dividing each module score by the sum over all modules, then compares model variants and suppresses increases in the plotted change ([p. 4](https://openreview.net/pdf?id=2za3iNkwXn#page=4)). Figure 3 ([p. 9](https://openreview.net/pdf?id=2za3iNkwXn#page=9)) and Section 5.1 ([p. 10](https://openreview.net/pdf?id=2za3iNkwXn#page=10)) use that comparison to highlight middle-layer gate projections and the final layer. A relative decrease can occur even when the raw score rises if the total grows faster. Interpreting a single saved score as a decrease would skip both normalization and the reference run.

Section 5.2 and Table 4 ([p. 10](https://openreview.net/pdf?id=2za3iNkwXn#page=10)) test a separate intervention. Restoring the final MLP's 16-bit weights in a three-bit AWQ model raises the reported average accuracy from 46.00 to 52.57. That 6.57-point difference comes from the manuscript. Neither the three-bit model construction nor the restoration is performed by the two attribution scripts.

**Verification limits.** All 703 output and annotation text files were checked against the pinned Git objects, and the section counts above were computed from their text. These counts precede alignment and do not validate the labels. The model, tokenizer, gradient projections, cross-model plots and protection experiment were not run or reproduced. No downloaded code was executed.
