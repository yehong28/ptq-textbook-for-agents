# 159 · Prompt-based Depth Pruning of Large Language Models

[ICML 2025 manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf) · [tada0347/PuDDing at `1d80dabeba431d03e08949acf7ac4f26925ebaf8`](https://github.com/tada0347/PuDDing/tree/1d80dabeba431d03e08949acf7ac4f26925ebaf8)

PuDDing predicts a set of Transformer blocks to bypass for an input. Its learned parameter is a router, while the language model supplies the scores for training that router. Connecting the two requires a stable ordering of omission sets. A coordinate in the target vector has meaning only if the same coordinate still denotes the same list of blocks at inference.

## 1. Identify the intended workflow and the released example

**Main body.** [§5.1, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf#page=4) constructs the set of possible routes and [Figure 3 and §5.2, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf#page=5) describe training and selection. [§6.1, p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf#page=6) specifies 128 randomly drawn training examples per task, two losses and five tasks, with BoolQ held out. The repository splits the process into four scripts ([README.md L47–89](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/README.md#L47-L89)). They require intermediate data preparation.

[_1_layerset_llama.sh L5–6](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/_1_layerset_llama.sh#L5-L6)

```bash
CUDA_VISIBLE_DEVICES=2 python codes/4_layerset/_4_sleb_piqa_likelihood.py --result_folder result/9_llama/data/4_analysis/piqa --model_name meta-llama/Meta-Llama-3.1-8B --eval_ppl True --num_remove_blocks 7 &
CUDA_VISIBLE_DEVICES=3 python codes/4_layerset/_4_sleb_piqa_likelihood_diff.py --result_folder result/9_llama/data/4_analysis/piqa --model_name meta-llama/Meta-Llama-3.1-8B --eval_ppl True --num_remove_blocks 7 &
```

These two invocations illustrate the paired criteria on PIQA for a seven-block reduction of Llama-3.1-8B. The launcher also schedules other searches, including BoolQ and an additional WinoGrande variant ([_1_layerset_llama.sh L3–8](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/_1_layerset_llama.sh#L3-L8), [_1_layerset_llama.sh L13–19](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/_1_layerset_llama.sh#L13-L19)). The instructions call for manually collecting ten sets into a CSV, then combining the task-specific router records into a second file ([README.md L51–55](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/README.md#L51-L55), [README.md L62–76](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/README.md#L62-L76)). The scripts alone do not uniquely determine which searches supply the ten rows.

The supplied omission table ([codes/llama_layer_list_6_advanced_tasks.csv L1–11](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/llama_layer_list_6_advanced_tasks.csv#L1-L11)) has ten IDs from 0 to 9, each containing seven block indices. Its labels pair MathQA, medical, SciQ, ARC-Easy and WinoGrande with their difference variants. This is a different task mixture from the main experiment. The dataset launcher sends the same table to the five data generators, including PIQA ([_2_dataset_llama.sh L10–15](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/_2_dataset_llama.sh#L10-L15)). A PIQA sample can train a choice between routes derived from other tasks.

## 2. Track a single greedy decision

**Paper.** [Eqs. 8–10, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf#page=4) score just the answer suffix. Write $L_y$ for mean log probability of the correct continuation and $L_w$ for that of an incorrect one. The two losses to minimize are $-L_y$ and $-L_y+L_w$.

The PIQA code forms a question followed by an answer marker and the continuation. It searches for the first occurrence of two token IDs corresponding to `Answer` and `:`. A missing marker raises an error ([codes/4_layerset/_4_sleb_piqa_likelihood.py L43–63](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L43-L63)).

[codes/4_layerset/_4_sleb_piqa_likelihood.py L64–70](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L64-L70)

```python
    target_ids = inputs["input_ids"][:, answer_start_index:].contiguous()
    logits = logits[:, answer_start_index - 1:-1, :] 
    decoded_answer = tokenizer.decode(target_ids[0], skip_special_tokens=True)
    log_probs = torch.log_softmax(logits, dim=-1)
    log_likelihood = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1))
    log_likelihood = log_likelihood.squeeze(-1) 
    return log_likelihood.mean()
```

The one-position shift aligns the first answer token with the last prompt logit. The mean is over answer tokens. Although the model call also passes labels, this calculation takes its logits and computes the wanted suffix likelihood explicitly. Both answer choices are evaluated.

[codes/4_layerset/_4_sleb_piqa_likelihood.py L90–95](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L90-L95)

```python
        if correct_choice ==1:
            float_sum+= float(log_likelihood_1)
        else:
            float_sum+= float(log_likelihood_2)

    return -float_sum
```

[codes/4_layerset/_4_sleb_piqa_likelihood_diff.py L95–100](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood_diff.py#L95-L100)

```python
        if correct_choice ==1:
            float_sum+= float(log_likelihood_1)-float(log_likelihood_2)
        else:
            float_sum+= float(log_likelihood_2)-float(log_likelihood_1)

    return -float_sum
```

The negation in each return makes the two sums consistent with the paper's signs. Omitting a final division by the number of examples preserves the ranking for a common sample count. The difference script uses the same answer alignment ([codes/4_layerset/_4_sleb_piqa_likelihood_diff.py L56–76](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood_diff.py#L56-L76)). If a candidate changes $(L_y,L_w)$ from $(-2,-2.2)$ to $(-2.1,-3)$, its correct-answer loss worsens by 0.1 while the difference loss improves from −0.2 to −0.9. The two criteria can choose different blocks.

[codes/4_layerset/_4_sleb_piqa_likelihood.py L129–135](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L129-L135)

```python
    dataloader = get_trainloaders(dataset,
                                  nsamples=nsamples,
                                 seed=seed,
                                 model=model_name,
                                 )

    dataset = load_dataset("piqa", split='train')
```

[codes/4_layerset/_4_sleb_piqa_likelihood.py L77–81](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L77-L81)

```python
    total = len(testenc)
    float_sum=0
    for item in tqdm(testenc.select(range(nsamples))):
        context = item['goal']
        choice1 = item['sol1']
```

The seeded loader is constructed, but the search calls `get_loss` on the separately loaded training split ([codes/4_layerset/_4_sleb_piqa_likelihood.py L150–157](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L150-L157)). Its selector takes the first 128 entries under the defaults ([codes/4_layerset/_4_sleb_piqa_likelihood.py L97–108](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L97-L108)). This particular script does not substantiate random sampling of those entries.

[codes/4_layerset/_4_sleb_piqa_likelihood.py L152–162](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L152-L162)

```python
        for j in range(early_barrier, search_bound-latter_barrier):

            # kill j-th alive block
            turn_off(model, alive_list[j])

            loss = get_loss(model, dataset,nsamples, bs=1, device=torch.device("cuda:0"))
            torch.cuda.empty_cache()
            
            if loss < min_loss:
                min_loss = loss
                min_loss_idx = j
```

The first and last surviving positions are protected by default. Each trial disables one more block, evaluates the score, and re-enables the block. Strict improvement favors the earliest trial on a tie. The winning original block ID is then disabled and removed from the list of live IDs ([codes/4_layerset/_4_sleb_piqa_likelihood.py L167–181](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/4_layerset/_4_sleb_piqa_likelihood.py#L167-L181)). With 32 initial blocks and seven removals, this examines $30+29+\cdots+24=189$ candidate extensions per criterion.

## 3. Build the ten-dimensional training target

**Main body.** [Eq. 11, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf#page=5) gives one correct-answer loss for every candidate route. The PIQA generator iterates over the training split and reads candidates in CSV order ([codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py L67–72](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py#L67-L72), [codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py L134–161](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py#L134-L161)). For every route, it disables the listed blocks and scores the correct continuation.

[codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py L165–170](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py#L165-L170)

```python
                if correct_choice ==1:
                    log_likelihood = float(loglikelihood(temp_model, context, choice1))
                elif correct_choice ==2:
                    log_likelihood = float(loglikelihood(temp_model, context, choice2))
                else:
                    print(no_correct_choice)
```

[codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py L175–178](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py#L175-L178)

```python
                diff_values.append({'idx': idx, 'Set': removal_list, 'diff': log_likelihood})
                diff_list.append(log_likelihood) 
                for i in range(len(removal_list)):
                    turn_on(temp_model, removal_list[i])
```

The raw vector contains log probabilities, the negative of the paper's loss vector. Softmax scores, a second normalized variant and a winning index are additional columns ([codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py L182–198](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py#L182-L198)). They are distinct from the regression targets.

[codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py L204–210](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/codes/5_dataset/1_log/_5_adaptive_cluster_log_piqa.py#L204-L210)

```python
            inputs1 = f"Question: {context}\nAnswer: {choice1}"
            new_row1 = {'inputs': inputs1, 'max_idx': max_idx, 'max_set': max_set,'softmax': softmax_values, 'minmax_softmax': softmax_minmax_values,'likelihood': diff_list }
            inputs2 = f"Question: {context}\nAnswer: {choice2}"
            new_row2 = {'inputs': inputs2, 'max_idx': max_idx, 'max_set': max_set,'softmax': softmax_values, 'minmax_softmax': softmax_minmax_values,'likelihood': diff_list }
            
            writer.writerow(new_row1)
            writer.writerow(new_row2)
```

Both possible completions become router inputs and receive the same target vector. Thus this generator supplies more than a question prefix during training. If rows are later randomly split, paired completions can fall on opposite sides. No question-level grouping occurs in the trainer's split ([3_train_BERT_likelihood_MSE.py L82–92](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L82-L92), [3_train_BERT_likelihood_MSE.py L95–102](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L95-L102)).

**Independent file check.** The [source check](source_checks.py) compares the two CSV files with their pinned Git blobs before parsing every record of `result/9_llama/data/6_adavanced_tasks/all_log.csv`. All 132,314 records have ten scores. Every saved `max_set` agrees with the set indexed by `max_idx`. Two records ending on physical lines 121006 and 150350 have a different maximum in the score vector. Both store ID 4 while ID 5 has the largest score. Multiline fields make physical line numbers different from record numbers. This checks internal agreement of the bundled data only. The discrepancy does not change which vector the trainer reads.

## 4. Resolve the sign and the entry-point problem

[_3_train_router_MSE.sh L2–2](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/_3_train_router_MSE.sh#L2-L2)

```bash
CUDA_VISIBLE_DEVICES=0 python 6_train_BERT_likelihood_MSE.py --epochs 10 --csv_files result/9_llama/data/6_adavanced_tasks/all_log.csv --output_dir result/9_llama/router
```

The launcher names `6_train_BERT_likelihood_MSE.py`. That file is absent at the pinned revision. The available implementation is `3_train_BERT_likelihood_MSE.py`. The following comparison describes that file independently of the broken invocation.

[3_train_BERT_likelihood_MSE.py L38–45](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L38-L45)

```python
                for idx, row in enumerate(reader):
                    prompt = row["inputs"]
                    likelihood = row["likelihood"]

                    try:
                        likelihood = ast.literal_eval(likelihood)
                        if not isinstance(likelihood, list) or not all(isinstance(x, float) for x in likelihood):
                            raise ValueError("Parsed likelihood is not a list of floats.")
```

It requires ten floating-point values and pairs the parsed vector with the text in `inputs` ([3_train_BERT_likelihood_MSE.py L46–50](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L46-L50)). The default encoder is BERT-base-uncased, with truncation, batch padding and a sequence-classification head of width ten ([3_train_BERT_likelihood_MSE.py L152–160](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L152-L160), [3_train_BERT_likelihood_MSE.py L174–185](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L174-L185)).

[3_train_BERT_likelihood_MSE.py L136–143](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L136-L143)

```python
        labels = inputs.get("labels")
        # print('labels: ',labels)
        outputs = model(**inputs)
        logits = outputs.get("logits")
        # print(logits)
        loss = F.mse_loss(logits, labels)

        return (loss, outputs) if return_outputs else loss
```

The objective is the mean squared error of all ten logits, matching the regression in [Eq. 12](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wee25a/wee25a.pdf#page=5) up to fixed normalization and the sign convention of the target. It does not classify `max_idx`. The supplied trainer reserves 20% of rows with seed 42, sets the learning rate to $10^{-5}$, per-device batch size to 32, warmup to 500 steps and weight decay to 0.01. It writes the final model and tokenizer beneath the epoch count ([3_train_BERT_likelihood_MSE.py L165–172](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L165-L172), [3_train_BERT_likelihood_MSE.py L186–213](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/3_train_BERT_likelihood_MSE.py#L186-L213)).

## 5. Determine what is actually routed

The evaluation launcher points at the ten-epoch directory ([_4_eval_router.sh L2–2](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/_4_eval_router.sh#L2-L2)). The entry module spells a Boolean default `Ture` with no corresponding binding before the function definition ([v23_eval.py L1–26](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_eval.py#L1-L26)). With imports otherwise available this prevents the module from defining the function. The zero-shot section also replaces its task list with MMLU ([v23_eval.py L64–74](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_eval.py#L64-L74)). The wrapper below is a separate source trace, conditional on construction of the router and model ([v23_adaptSLEB.py L170–192](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L170-L192)).

[v23_adaptSLEB.py L112–120](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L112-L120)

```python
        if skip_layer is None:
            with torch.no_grad():
                input_text = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)[0]
                
                answer_index = input_text.find("Answer")

                if answer_index != -1:
                    question_input = input_text[:answer_index]
                else:
```

[v23_adaptSLEB.py L125–129](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L125-L129)

```python
                        words = input_text.split()
                        question_input = " ".join(words[:7])

                if question_input in self.input_set:       
                    skip_layer = self.input_set[question_input]
```

The wrapper decodes just the first batch item. The cache key is text before `Answer`, a matched fragment following a colon or the first seven words ([v23_adaptSLEB.py L120–126](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L120-L126)). On a miss it tokenizes the **full** decoded first item, capped at 512 tokens, and stores the selected list under the shorter key ([v23_adaptSLEB.py L133–149](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L133-L149)). A second answer option with the same key can inherit the first option's route. Unrelated prompts sharing a fallback key can collide too.

[v23_adaptSLEB.py L66–67](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L66-L67)

```python
        _, topk_indices = torch.topk(probabilities, 1, dim=-1, largest=True)
        predicted_label = topk_indices.item()  # (1,1) -> int
```

The largest log probability corresponds to the smallest negative log probability, so this direction agrees with the paper's minimization once the sign of the stored labels is accounted for. The wrapper finds a CSV row by its numeric ID ([v23_adaptSLEB.py L74–89](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L74-L89)). During dataset generation values were appended in file order. Reordering that CSV while retaining its old IDs could break this correspondence.

## 6. Follow a skip through the decoder

[v23_adaptSLEB.py L153–159](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L153-L159)

```python
        for idx in skip_layer:
            turn_off(self.model, idx)
        outputs = self.model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        for idx in skip_layer: 
            turn_on(self.model, idx)
```

The same set applies to the entire model call. The Llama switch changes a Boolean on each wrapped block ([utils/onoff_utils/onoff.py L14–30](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/utils/onoff_utils/onoff.py#L14-L30), [utils/onoff_utils/onoff_llama.py L16–24](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/utils/onoff_utils/onoff_llama.py#L16-L24)). Its bypass returns the input hidden states directly and, if requested, passes along the existing cache ([utils/onoff_utils/onoff_llama.py L51–60](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/utils/onoff_utils/onoff_llama.py#L51-L60)). The model retains the underlying block weights so the next request can choose another route.

This wrapper calls the base model with input IDs and attention mask, then returns logits without passing back a key/value cache ([v23_adaptSLEB.py L155–167](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L155-L167)). Supplying an explicit `skip_layer` also reaches a read of the uninitialized local `skip_mask` ([v23_adaptSLEB.py L105–112](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L105-L112), [v23_adaptSLEB.py L148–153](https://github.com/tada0347/PuDDing/blob/1d80dabeba431d03e08949acf7ac4f26925ebaf8/v23_adaptSLEB.py#L148-L153)). The traced code establishes a conditional forward pass and question-keyed reuse. It does not verify one independently routed, cache-preserving generation stream per batch element.
