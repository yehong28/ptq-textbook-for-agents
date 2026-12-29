# 325 · Progressive Mixed-Precision Decoding for Efficient LLM Inference

[ICLR 2025 manuscript](https://openreview.net/pdf?id=OVxmpus9NA) · [Local manuscript text](https://openreview.net/pdf?id=OVxmpus9NA) · [SamsungLabs/PMPD at `909cdf9fa648c9dcb964bf883fffba0d8cd48fae`](https://github.com/SamsungLabs/PMPD/tree/909cdf9fa648c9dcb964bf883fffba0d8cd48fae)

## Choose the available weight precisions

PMPD spends more precision on prompt processing and the early part of generation. [Sections 4.1–4.2, p. 5](https://openreview.net/pdf?id=OVxmpus9NA#page=5) separate the choice of supported precisions from the decision of when to switch. For a given set, [Eqs. 1–3 and Algorithm 1, p. 6](https://openreview.net/pdf?id=OVxmpus9NA#page=6) seek early switch points subject to the quality floor $q_{\rm ref}-\epsilon$, the generation horizon and a descending order of precisions. The lowest precision handles the remaining positions. A switch changes the weights used to extend an existing cache.

The MobileLLaMA example delegates weight preparation to AnyPrecision with a three-bit seed and four-bit parent ([README.md L136–145](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/README.md#L136-L145)). The wrapper also accepts separate checkpoints through a JSON configuration ([README.md L118–133](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/README.md#L118-L133), [pmpd/modules/model.py L30–48](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/model.py#L30-L48)). Either branch requires prepared weights. Neither performs the paper's search over candidate precision sets inside generation.

[pmpd/eval/evaluate_generation.py L230–237](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/evaluate_generation.py#L230-L237)

```python
    if not use_fp:
        all_precisions = list(set(precisions))
        if prefill_bit is not None and prefill_bit not in precisions:
            all_precisions.append(prefill_bit)
        model = PMPDForCausalLM(model_path, precisions=all_precisions, use_anyprec=use_anyprec).eval().cuda()
        precisions = precisions
        kw_dict = {}
        kw_dict['precisions'] = precisions
```

The loaded model can include an extra precision for prefill. The scheduler receives only the decoding list. A four-bit prefill could therefore lead to an entirely three-bit decoder if three is the sole entry in that list.

## Select a fixed schedule offline

The static policy in [§4.3, pp. 6–7](https://openreview.net/pdf?id=OVxmpus9NA#page=6) uses validation examples to choose one schedule per task. For CNN/DM the documented command supplies candidate high-precision durations explicitly.

[README.md L155–164](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/README.md#L155-L164)

```bash
python3 pmpd/eval/eval.py \
    --model-id MobileLLaMA \
    --model-path anyprec-model-path \
    --bench-name cnn_dm \
    --precision-high 4 \
    --precision-low 3 \
    --steps 0,85,170 \
    --gpus 1,2,3 \
    --answer-file-dir data/anyprec/ \
    --static-search 
```

The parser replaces its default grid with these integers ([pmpd/eval/eval.py L255–260](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/eval.py#L255-L260), [pmpd/eval/eval.py L278–288](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/eval.py#L278-L288)). The search branch distributes one validation generation job per candidate ([pmpd/eval/eval.py L213–217](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/eval.py#L213-L217), [pmpd/eval/eval.py L51–66](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/eval.py#L51-L66)). The next example requires an integer chosen from the validation exercise ([README.md L173–189](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/README.md#L173-L189)). The fixed-policy job forwards that integer ([pmpd/eval/eval.py L194–208](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/eval.py#L194-L208)). These commands leave the quality tolerance and final decision to the person choosing the schedule.

[pmpd/modules/scheduler/naive_scheduler.py L14–19](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/naive_scheduler.py#L14-L19)

```python
    def schedule(self, **kwargs):
        index = kwargs['index']
        if index < self.high_precision_steps:
            return self.high_precision
        else:
            return self.low_precision
```

The default scheduler name is `naive` ([pmpd/eval/evaluate_generation.py L536–540](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/evaluate_generation.py#L536-L540)). This policy limits its input to two precisions and takes their extrema ([pmpd/modules/scheduler/naive_scheduler.py L7–12](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/naive_scheduler.py#L7-L12)). Its boundary is strict. Exactly what an index of zero means depends on when the generator first calls the policy.

## Construct labels for the learned alternative

The task-agnostic option in [§4.3, p. 7](https://openreview.net/pdf?id=OVxmpus9NA#page=7) predicts a schedule from the prompt without downstream reference labels. The two-stage procedure in [README.md L234–250](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/README.md#L234-L250) samples English C4 validation entries, truncates to randomly selected prefixes and saves the FP16 model's decoded continuations ([pmpd/train/generate_train_dataset.py L16–39](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/generate_train_dataset.py#L16-L39)). The second stage creates a quantized model, chooses switch pairs and calls the dataset class ([pmpd/train/generate_train_dataset.py L42–60](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/generate_train_dataset.py#L42-L60)). The default is `train_scheduler.SupervisedDataset` ([pmpd/train/generate_train_dataset.py L81–82](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/generate_train_dataset.py#L81-L82)).

[pmpd/train/train_scheduler.py L295–304](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L295-L304)

```python
            for data in tqdm(dataset[:size]):
                high_prec_steps = [0, 255 // 3, 255 // 3 * 2]
                mix_outputs = [None] * len(high_prec_steps)
                mix_input_ids = [None] * len(high_prec_steps)
                with torch.inference_mode():
                    input_ids = data['input_ids'].cuda()
                    input_len = input_ids.shape[1]
                    outputs = model.model(input_ids, precision=high_bit, past_key_values=None, use_cache=True)  
                    # low_bit_outputs = model.model(input_ids, precision=low_bit, past_key_values=None, use_cache=True)  
                    inputs.append(clone_past_key_values(outputs['past_key_values'][-1:], device='cpu')[0])
```

The training input is the **last layer of the prefill cache**. The reference trajectory inside the loop uses the higher quantized precision. Each candidate inherits its prefix, then continues greedily at the lower precision.

[pmpd/train/train_scheduler.py L310–321](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L310-L321)

```python
                    while new_token < 256:
                        input_id = outputs['logits'][:, -1:].argmax(dim=-1)
                        outputs = model.model(input_id, 
                                                precision=high_bit, 
                                                use_cache=True, 
                                                past_key_values=outputs['past_key_values'])
                        input_ids = torch.cat([input_ids, input_id], dim=-1)
                        for i, step in enumerate(high_prec_steps):
                            if new_token == step:
                                mix_outputs[i] = {'logits': outputs['logits'].clone(), 
                                                'past_key_values': clone_past_key_values(outputs['past_key_values'])}
                                mix_input_ids[i] = input_ids.clone()
```

The fork occurs after a high-precision call and before incrementing the counter. For a long enough example, the branches inherit 1, 86 and 171 such calls for indices 0, 85 and 170. The low-precision branches advance on later iterations ([pmpd/train/train_scheduler.py L322–328](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L322-L328)). Their common stopping condition follows the high-precision sequence and checks its entire first row, including the prompt ([pmpd/train/train_scheduler.py L331–335](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L331-L335)).

[pmpd/train/train_scheduler.py L339–351](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L339-L351)

```python
                high_bit_rouge = rouge.compute(predictions=[high_bit_tokens], references=[data['fp16_output']])['rougeL']
                # print(f'high bit rouge: {high_bit_rouge}')
                step_candidates = [len(high_prec_steps)]
                for i, mix_outputs_i in enumerate(mix_outputs):
                    if mix_outputs_i is None:
                        continue
                    mix_bit_tokens = model.tokenizer.decode(mix_input_ids[i][0, input_len:], skip_special_tokens=True)
                    # print(f'mix bit tokens {i}:\n', mix_bit_tokens)
                    mix_bit_rouge = rouge.compute(predictions=[mix_bit_tokens], references=[data['fp16_output']])['rougeL']
                    # print(f'mix bit rouge {i}: {mix_bit_rouge}')
                    if round(high_bit_rouge, 3) <= round(mix_bit_rouge, 3):
                        step_candidates.append(i)
                labels.append(min(step_candidates))
```

Both trajectories are scored against the same FP16 continuation. After rounding ROUGE-L to three decimals, a tie suffices. The smallest eligible class wins. Class three survives when none qualifies, including cases where a branch was never reached. This is an explicit per-example proxy for the quality constraint. It has no configurable $\epsilon$ in this comparison.

## Fit and reload the cache classifier

The paper's attention pooling takes a learned query, a key matrix and a value matrix. At [pmpd/modules/scheduler/kv_cache_scheduler.py L72–87](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L72-L87) the query parameter has shape $[H,H,D]$ for $H$ key/value heads of dimension $D$. The code averages over the original head axis before attention.

[pmpd/modules/scheduler/kv_cache_scheduler.py L95–105](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L95-L105)

```python
    B, H, T, D = key.shape
    
    # Convert key and value to the same dtype as query
    key = key.to(torch.float32).mean(dim=1)
    value = value.to(torch.float32).mean(dim=1)

    # Expand query to match the batch size and add a dimension for time
    query = self.query.expand(B, -1, -1, -1).to(key.device)

    # Compute attention scores
    att = torch.matmul(query, key.transpose(-2, -1)) * (1.0 / (D ** 0.5))
```

For a single prompt the query bank yields $H$ groups of $H$ distributions over the $T$ cache positions. After softmax and dropout, the code averages attended values over the query axis, transposes the two remaining feature axes, then flattens to $HD$ coordinates ([pmpd/modules/scheduler/kv_cache_scheduler.py L107–119](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L107-L119)). For batches larger than one, ordinary matrix multiplication aligns the leading batch dimension of the averaged key with a query head axis. The one-prompt interpretation cannot be assumed to extend to arbitrary batches.

[pmpd/modules/scheduler/kv_cache_scheduler.py L121–128](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L121-L128)

```python
    # Project the attended values to x
    project = self.project.to(attended_value.device)
    ln = self.ln.to(attended_value.device)
    logit = project(ln(attended_value))

    ret = torch.softmax(logit, dim=-1)

    return ret
```

Preprocessing produces four-way targets and resamples the represented classes ([pmpd/train/train_scheduler.py L542–563](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L542-L563)). The training function creates classifiers for adjacent precisions ([pmpd/train/train_scheduler.py L566–579](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L566-L579)), selects their parameters for Adam and constructs cross entropy ([pmpd/train/train_scheduler.py L594–598](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L594-L598)). It takes row zero of the classifier's returned probabilities ([pmpd/train/train_scheduler.py L613–619](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L613-L619)).

[pmpd/train/train_scheduler.py L626–634](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L626-L634)

```python
                label = torch.tensor(labels, dtype=pred.dtype).cuda()
                loss = criterion(pred, label)
                avg_train_loss += loss.cpu().item()
                loss = loss / accumulation_steps
                loss.backward()
                
                if (i + 1) % accumulation_steps == 0 or i == len(train_dataset) - 1:
                    optimizer.step()
                    optimizer.zero_grad()
```

Consequently the loss uses $\operatorname{logsoftmax}(\operatorname{softmax}(z))$ for projection scores $z$. This differs from ordinary cross entropy on the projection scores, even though softmax preserves their argmax. Gradients accumulate until the prescribed count or the final example.

There are two obstacles to treating the training example as a complete command. [README.md L254–266](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/README.md#L254-L266) supplies `--model_name_or_path` and `--output_dir`, while [pmpd/train/train_scheduler.py L661–672](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L661-L672) requires `--model_path` and declares no output-directory option. Also, [pmpd/train/train_scheduler.py L675–679](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L675-L679) calls `train` with four arguments and [pmpd/train/train_scheduler.py L566–566](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L566-L566) requires five, including `all_layers`. The intended save path and filenames are visible at [pmpd/train/train_scheduler.py L681–687](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/train/train_scheduler.py#L681-L687). Loading expects a state dictionary per precision pair and puts each module in evaluation mode ([pmpd/modules/scheduler/kv_cache_scheduler.py L19–29](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L19-L29)).

## Resolve the decision at generation time

The short learned-scheduler example still asks for `naive` ([README.md L215–229](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/README.md#L215-L229)). The evaluation launcher explicitly requests `kv_cache` ([pmpd/eval/eval.py L155–166](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/eval.py#L155-L166)). It builds only adjacent switch pairs, sets the head dimensions from the model and passes the generation limit into the scheduler ([pmpd/eval/evaluate_generation.py L239–251](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/evaluate_generation.py#L239-L251), [pmpd/eval/evaluate_generation.py L261–267](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/evaluate_generation.py#L261-L267)). For limit $N$ its four classes map to $0,\lfloor N/3\rfloor,2\lfloor N/3\rfloor,N$ ([pmpd/modules/scheduler/kv_cache_scheduler.py L16–21](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L16-L21)).

[pmpd/modules/scheduler/kv_cache_scheduler.py L41–50](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L41-L50)

```python
        if (current_precision, current_precision - 1) in self.classifiers:
          classifier = self.classifiers[(current_precision, current_precision - 1)]
          if self.high_bit_steps is None:
            with torch.no_grad():
              score = classifier(key, value)
            self.high_bit_steps = self.high_prec_steps[score[0].argmax().item()]
            print('Score:', score.cpu().tolist(), 'High bit steps:', self.high_bit_steps)
          if index >= self.high_bit_steps:
            return current_precision - 1
        return current_precision
```

A direct four-to-two switch has no adjacent pair in the list $[4,2]$. For $[4,3,2]$ the first decision is cached until reset ([pmpd/modules/scheduler/kv_cache_scheduler.py L53–59](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/scheduler/kv_cache_scheduler.py#L53-L59)). After a four-to-three transition the next eligible call can immediately take three to two using the same threshold. A fresh per-pair prediction would require clearing that field. Row zero controls the shared decision.

## Count forward calls and interpret the precision log

The quantized evaluator calls `generate` and returns both the generated count and that count minus one ([pmpd/eval/evaluate_generation.py L103–105](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/evaluate_generation.py#L103-L105), [pmpd/eval/evaluate_generation.py L354–360](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/eval/evaluate_generation.py#L354-L360)). The wrapper processes the prompt at the override or the highest model precision, initializes decoding at the highest scheduler precision and clears its state ([pmpd/modules/model.py L56–76](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/model.py#L56-L76)). The first token is the greedy prediction from prefill ([pmpd/modules/model.py L80–81](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/model.py#L80-L81)).

[pmpd/modules/model.py L90–101](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/model.py#L90-L101)

```python
        outputs = self.model(input_id, precision=current_bit, use_cache=True, past_key_values=outputs.past_key_values)
        if isinstance(self.scheduler, ActScheduler):
          for h in hooks.values():
              h.remove()
        input_ids = torch.cat([input_ids, input_id], dim=-1)
        new_token += 1

        # End generation if the EOS token is generated for any sequence in the batch
        if self.tokenizer.eos_token_id in input_ids[0, input_len:].tolist():
            break
        if new_token > max_new_tokens:
            break
```

[pmpd/modules/model.py L103–107](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/model.py#L103-L107)

```python
        # Schedule the next precision
        schedule_dict['index'] = new_token
        schedule_dict['past_key_values'] = outputs.past_key_values[-1]
        schedule_dict['logits'] = outputs.logits
        schedule_dict['precision'] = current_bit
```

[Algorithm 1, p. 6](https://openreview.net/pdf?id=OVxmpus9NA#page=6) computes the learned schedule before decoding. Here the first possible classifier input already includes **one more position** than the prompt-only training feature. Even a static threshold of zero incurs one high-precision extension. For a threshold of 85 and a sufficiently long sequence, inference makes 85 high-precision extensions, while the corresponding training fork inherits 86.

[pmpd/modules/model.py L117–125](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/model.py#L117-L125)

```python
        current_bit = self.scheduler.schedule(**schedule_dict)
        precision_log[current_bit] += 1
           
    self.scheduler.reset()
    return ModelOutput(
        input_ids=input_ids,
        new_token=new_token,
        precision_log=precision_log,
        past_key_values=outputs.past_key_values
```

Each log entry records the precision chosen for the *next* forward call. With a limit of three, a static threshold of two and no EOS, the forward precisions for a four/three pair are $4,4,3,3$. The log counts $4,3,3$. The strict greater-than stopping rule allows four generated tokens and the EOS check examines only row zero's generated suffix. The streaming interface instead yields the current precision before testing for termination ([pmpd/modules/model.py L145–170](https://github.com/SamsungLabs/PMPD/blob/909cdf9fa648c9dcb964bf883fffba0d8cd48fae/pmpd/modules/model.py#L145-L170)). The same prompt can therefore produce different apparent precision counts depending on the reporting path.
