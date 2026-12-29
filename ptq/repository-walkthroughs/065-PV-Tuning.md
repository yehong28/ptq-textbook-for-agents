# 065 · PV-Tuning

[NeurIPS manuscript, Q467](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf) · [Vahe1994/AQLM, PV-Tuning revision `a35bcf137cd8654953709fa756d53416ed7dc81e`](https://github.com/Vahe1994/AQLM/tree/a35bcf137cd8654953709fa756d53416ed7dc81e) · [Separate AQLM calibration walkthrough](006-AQLM.md)

The training problem has two coupled variables. A table gives the values available to a compressed weight group, and an integer code selects its table entry. A change to one table entry affects every group assigned to it. A reassignment can change one group without changing its neighbors. PV-Tuning reuses the gradient of a dense decoded model for both operations. A persistent continuous target can accumulate small updates while the actual lookup still returns the same vector.

## 1. Specify the feasible set before interpreting the optimizer

**Main body.** [§3.1, pp. 3–4 and Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=4) define a partition $P$ by equal coordinates and a set $V$ of values. The P step permits movement of shared values without splitting a class. The V step fixes the available values and can change membership. [Eqs. (4)–(6), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=5) complete the square in a local approximation of the objective, giving a nearest-point problem around $y-\nabla\phi(y)/L$.

**Release.** The weight representation used for this reading comes from the Llama-2-7B example. [README.md L81–88](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L81-L88) sets 16 bits per codebook and an input group of 16. [README.md L96–119](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L96-L119) requests a single codebook and a one-row group.

[README.md L99–107](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L99-L107)

```bash
    --nsamples=2048 \
    --val_size=256 \
    --model_seqlen=4096 \
    --num_codebooks=1 \
    --nbits_per_codebook=$NBITS_PER_CODEBOOK \
    --out_group_size=1 \
    --in_group_size=$GROUP_SIZE \
    --beam_size=1 \
    --relative_mse_tolerance=0.01 \
```

The continuous codebook and discrete indices have different gradient flags.

[src/aq.py L109–115](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L109-L115)

```python
        self.codebooks = nn.Parameter(
            codebooks, requires_grad=True
        )  # [num_codebooks, codebook_size, out_group_size, in_group_size]
        self.codes: Optional[nn.Parameter] = nn.Parameter(
            codes.to(code_dtype), requires_grad=False
        )  # [num_out_groups, num_in_groups, num_codebooks]
        self.codes_storage: Optional[IntCodes] = None  # storage for FSDP compatibility
```

**Comparison.** Each $1\times16$ vector receives one of 65,536 indices. Before costs for tables, scales and other weights, that is one bit of index data per weight. A shared vector entry and a separate scale jointly determine the decoded values. [main.py L694–696](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/main.py#L694-L696) defaults `scale_nbits` to zero. [src/aq.py L75–91](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L75-L91) therefore takes a single norm over all input groups of each output row. Two identical codes in different rows can decode to different vectors after scaling. The paper's scalar partition picture is a starting point for the vector implementation.

**Input boundary.** The initial calibration command declares `SAVE_PATH` but passes `$SNAPSHOT_PATH` at [README.md L91–119](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L91-L119). The PV step assumes an existing calibrated checkpoint. The subsequent analysis starts at that checkpoint and does not assume the shell excerpt can produce it unchanged.

## 2. Resolve the refinement switches and dataset

**Main body.** [§3.4, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=7) introduces adaptive updates, restricted subspaces and the option to combine PV with straight-through estimation. Algorithm 3 takes a quantized model as input.

**Release.** [README.md L178–194](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L178-L194) selects the older checkpoint loader, BF16 load and mixed precision, unsigned 16-bit codes and an FP32 straight-through buffer. The launcher enables all three update families.

[README.md L195–201](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L195-L201)

```bash
    --update_codes --update_codebooks_and_scales --update_non_quantized_parameters \
    --lamb --debias --lr 3e-4 --adam_beta1 0.9 --adam_beta2 0.95 \
    --code_lr 3e-3 --code_beta1 0.0 --code_beta2 0.95 --beam_size 1 --delta_decay 0 \
    --max_code_change_per_step 1e-2 --code_trust_ratio 1e-2 --code_selection_temperature 0 \
    --batch_size=256 --microbatch_size=8 --max_epochs 10 --gradient_checkpointing \
    --print_every_steps=1 --verbose_optimizer --wandb  --eval_every_steps=10 --keep_best_model \
    --save $SNAPSHOT_PATH --save_every_steps 100
```

[finetune_fsdp.py L390–410](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L390-L410) loads a dataset from disk if the supplied path exists. A dataset with `input_ids` returns after a rank-zero length check on the first example. With the supplied paths this bypasses the text tokenizer and chunking logic at [finetune_fsdp.py L412–443](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L412-L443).

**Comparison.** The active path assumes pretokenized examples of length 4,096. The preprocessing chunk length given again in the refinement command does not establish how that file was created. The temperature, trust ratio and change fraction belong to different decisions. The selected variant combines PV with a persistent buffer, so the parameters for the theoretical memoryless step do not describe this command.

## 3. Separate the teacher, student and compressed parameter objects

**Main body.** [Algorithm 3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=6) starts from a decoded model so ordinary weight gradients can be accumulated. §3.4 allows sharding.

**Release.** [finetune_fsdp.py L446–461](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L446-L461) loads an unquantized base in evaluation mode, freezes its parameters and disables its cache. [finetune_fsdp.py L464–481](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L464-L481) loads the compressed student through the old pickle branch, sets training mode, disables caching and enables gradient checkpointing. [finetune_fsdp.py L484–496](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L484-L496) verifies index capacity, wraps codes for distributed training and builds a separate dense student.

[src/pv_utils.py L53–60](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_utils.py#L53-L60)

```python
            dequantized_module = nn.Linear(
                module.in_features, module.out_features, bias=module.bias is not None,
                dtype=dequantized_dtype if dequantized_dtype is not None else quantized_weight.get_codebooks().dtype,
                device=next(quantized_weight.parameters()).device
            )
            with torch.no_grad():
                dequantized_module.weight[...] = quantized_weight()
                dequantized_module.weight.requires_grad = any(p.requires_grad for p in quantized_weight.parameters())
```

[src/pv_utils.py L68–91](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_utils.py#L68-L91) records each module's original quantized weight by name, reuses the remaining parameters when requested and uses a copy with the specified replacements. [finetune_fsdp.py L522–529](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L522-L529) wraps the dense student with original parameters exposed. [finetune_fsdp.py L716–734](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L716-L734) links names and, for several ranks, distributes complete quantized matrices to owners.

**Comparison.** The forward pass uses BF16 dense weights reconstructed from the compressed state. A second representation retains the integer assignments and trainable tables. FSDP can split a dense gradient across devices while a complete quantized weight has one owner. These layouts explain the aggregation before an update and redistribution afterward.

## 4. Accumulate one token-level gradient

**Main body.** [Algorithm 3 lines 2–5 and §3.4](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=6) accumulate a common gradient. The main discussion on [p. 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=2) names distillation by KL as an example of a global objective.

**Appendix detail.** [Appendix K, p. 30](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=30) describes matching predictions of the pre-quantization teacher for the comparison in §4.2. The input and target ordering is explicit in source.

[finetune_fsdp.py L535–545](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L535-L545)

```python
    with torch.no_grad():
        teacher_logprobs = F.log_softmax(base_model(**batch).logits, dim=-1)
    with torch.cuda.amp.autocast(enabled=amp_dtype is not None, dtype=amp_dtype):
        student_logprobs = F.log_softmax(quantized_model(**batch).logits, dim=-1)
        loss = F.kl_div(
            input=student_logprobs.flatten(0, -2),
            target=teacher_logprobs.flatten(0, -2),
            log_target=True,
            reduction="batchmean",
        ).mean()
    return loss
```

[finetune_fsdp.py L663–668](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L663-L668) requires integer divisibility. For $r$ ranks the command gives $256/(8r)=32/r$ microbatches per step. [finetune_fsdp.py L793–808](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L793-L808) divides every loss by the accumulation count, backpropagates and acts only once the count is reached.

**Comparison.** Flattening through the penultimate axis makes positions the rows of a vocabulary distribution. `log_target=True` and the target order give $D_{\rm KL}(p_{\rm teacher}\Vert p_{\rm student})$, averaged over those rows. The trailing scalar mean has no further averaging effect. The shown function uses no position shift or explicit padding mask. The signal is the full distribution on the same inputs for both updates.

**Which batches count.** [finetune_fsdp.py L766–780](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L766-L780) initializes the progress counter to zero before a possible resume. [finetune_fsdp.py L841–842](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L841-L842) resets it to zero at each epoch boundary. The loop tests a zero-based index with an inclusive comparison.

[finetune_fsdp.py L788–793](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L788-L793)

```python
        batch_iter = tqdm(train_dataloader, desc=f"Training epoch #{current_epoch}") if rank == 0 else train_dataloader
        for batch_index, batch in enumerate(batch_iter):
            if batch_index <= metadata['microbatches_since_epoch_start']:
                continue  # skip batches processed before checkpoint
            metadata['microbatches_since_epoch_start'] += 1
            metadata['total_microbatches'] += 1
```

On a fresh epoch, batch zero is skipped. Batch one meets a counter of zero and is processed, which increments the counter to one. Batch two is then processed as well. The nominal size of a complete optimizer step remains unchanged, while one microbatch per rank is absent from each fresh epoch.

## 5. Route that gradient twice

**Main body.** [Algorithm 3 lines 6–13, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=6) differentiates the reconstruction to train the values and uses the dense gradient to prepare a discrete update. §3.4 shares that expensive gradient.

**Release.** The execution order is fixed by the optimizer.

[src/pv_optimizer.py L181–190](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L181-L190)

```python
    def step(self, *args, **kwargs):
        with print_runtime_stats("_propagate_grads_to_optimized_parameters", enabled=self.verbose):
            self._propagate_grads_to_optimized_parameters()
        with print_runtime_stats("super().step", enabled=self.verbose):
            original_output = super().step(*args, **kwargs)
        with print_runtime_stats("_optimize_quantized_weights", enabled=self.verbose):
            self._optimize_quantized_weights()
        with print_runtime_stats("_update_dequantized_weights", enabled=self.verbose):
            self._update_dequantized_weights()
        return original_output
```

[src/pv_optimizer.py L192–218](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L192-L218) assembles gradients. [src/pv_optimizer.py L235–247](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L235-L247) sets the straight-through parameter gradient to the aggregated weight gradient, cast to the destination device and dtype. For the table and scales the code makes a fresh differentiable reconstruction.

[src/pv_optimizer.py L260–266](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L260-L266)

```python
        if self.should_update_codebooks_and_scales:
            # propagate gradients from dequantized weights to quantization parameters so they can be updated in step;
            # if sharded, every rank propagates gradients only for the QuantizedWeight instances owned by this rank
            with torch.enable_grad():
                for name, quantized_weight in self.quantized_weights_by_name.items():
                    if isinstance(quantized_weight, QuantizedWeight):
                        quantized_weight.forward().backward(aggregated_grads_by_name[name])
```

[src/aq.py L199–209](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L199-L209) reconstructs using the current indices, tables and scales. [src/pv_optimizer.py L137–152](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L137-L152) registered the auxiliary parameters and the optimizer's continuous copy separately.

**Comparison.** For a selected code $a_i$ and scale $s_i$ the reconstruction $s_i C_{a_i}$ sends $s_i g_i$ to the selected table row and $\langle C_{a_i},g_i\rangle$ to its scale, with contributions summed across shared parameters. The straight-through copy receives $g_i$ itself. Only the short decode graph is replayed. The model does not process a second fresh minibatch between the P and V operations.

## 6. Determine which continuous point is being projected

**Main body.** [Eq. (5), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=5) starts from a gradient step at the current point. [§3.4, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=7) substitutes an adaptive displacement.

**Release.** [finetune_fsdp.py L736–763](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L736-L763) passes separate settings for the codes, the codebooks and scales, and all remaining parameters. The first group gets learning rate 0.003 and moment coefficients $(0,0.95)$. The latter groups get 0.0003 and $(0.9,0.95)$. The recipe also enables LAMB and explicit debiasing.

[src/configurable_adam.py L124–136](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/configurable_adam.py#L124-L136)

```python
            if group["lamb"]:
                weight_norm = torch.norm(p.data.to(compute_dtype))
                update_norm = torch.norm(update)
                # note: lamb does not count debiasing when computing trust ratio
                if group["clamp_value"] is not None:
                    weight_norm = torch.clamp_max_(weight_norm, group["clamp_value"])
                if weight_norm == 0 or update_norm == 0:
                    trust_ratio = 1
                else:
                    trust_ratio = weight_norm / update_norm
                update_scale *= trust_ratio

            p.data.add_(update, alpha=update_scale)
```

[src/configurable_adam.py L111–122](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/configurable_adam.py#L111-L122) forms the signed learning-rate multiplier and bias correction. [src/pv_optimizer.py L83–110](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L83-L110) enables a separate continuous buffer whenever `delta_decay != 1`. The example uses zero. [src/pv_optimizer.py L141–148](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L141-L148) initializes this parameter from the decoded weight. After the optimizer step the target is chosen here.

[src/pv_optimizer.py L275–278](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L275-L278)

```python
        if self.is_straight_through:
            reference_weights_by_name = self.straight_through_buffer_by_name
        else:
            reference_weights_by_name = self._aggregate_dequantized_weights()
```

**Comparison.** The optimizer's trust multiplier rescales a continuous update by parameter and update norms. A separate discrete trust test acts later on reconstructed weights. With zero decay the target is the entire continuously updated buffer, which may have drifted from the previous lookup over many steps. The selected code is chosen using this target. Reading Algorithm 3’s abbreviated line 13 as a lookup of the isolated update vector would change the reference point.

## 7. Rank groups in the current representation

**Main body.** [Algorithm 2, line 5 and §3.3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=6) choose a subspace of size $\tau$. [§3.4, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=7) switches from gradients to adaptive update norms within each matrix.

**Release.** [src/pv_optimizer.py L284–300](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L284-L300) calls the update without an activation Gram matrix. [src/aq.py L212–225](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L212-L225) defaults `XTX` to `None`. The branch at [src/aq.py L236–257](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L236-L257) therefore chooses the squared weight-distance solver imported at [src/aq.py L12–13](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L12-L13). [src/beam_search_l2.py L97–103](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L97-L103) sums squares across the output and input coordinates of each group.

[src/beam_search_l2.py L108–110](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L108-L110)

```python
        prev_dequantized_weight = _dequantize_weight(prev_codes, codebooks, scales)
        num_codes_to_update = int(math.ceil(max_update_fraction * num_output_groups * num_input_groups))
        difference_with_reference_squared_norms = _groupwise_squared_norms(reference_weight - prev_dequantized_weight)
```

[src/beam_search_l2.py L117–119](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L117-L119)

```python
        else:
            flat_indices_to_update = torch.topk(difference_with_reference_squared_norms.flatten(),
                                                k=num_codes_to_update, largest=True, sorted=True).indices
```

The score is $d_i=\|B_i-\operatorname{decode}(a_i,C_{\rm new},s_{\rm new})\|_2^2$ for buffer $B_i$. Here the indices are still old, but the codebook and scales have already taken their continuous step.

**Comparison.** With $G$ groups the candidate count is $\lceil0.01G\rceil$ per matrix. At 101 groups it is two. This is an upper bound on attempted group assignments and does not require any change of code. A persistent buffer and the freshly updated table can reorder candidates relative to the instantaneous optimizer step. A group that accumulated several small steps can outrank one with a larger current gradient.

**Configuration detail.** [finetune_fsdp.py L191–204](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L191-L204) parses `code_selection_temperature`. The optimizer construction at [finetune_fsdp.py L736–763](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L736-L763) omits it. [src/pv_optimizer.py L72–81](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L72-L81) defaults the constructor to zero and [src/pv_optimizer.py L290–300](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L290-L300) forwards its stored value. The documented zero agrees. Changing that flag alone in this launcher would not select the sampling alternative in [src/beam_search_l2.py L112–119](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L112-L119).

## 8. Resolve the single-book nearest-neighbor path

**Main body.** [§3.2, Eqs. (5)–(6), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=5) replace a constrained loss minimization by a nearest-point problem. The scalar sort-and-search example there does not fix the implementation for vector codes.

**Release.** [src/beam_search_l2.py L68–82](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L68-L82) rearranges the reference to group order and divides by scale before flattening. The score used for choosing groups was in the scaled weight space. The lookup uses the unscaled table coordinates.

[src/beam_search_l2.py L84–90](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L84-L90)

```python
    def _update_flat_codes(_flat_reference, _flat_codes):
        """update _flat_codes [num_groups, num_codebooks] to approximate _flat_reference [num_groups, group_size]"""
        if num_codebooks == 1 and beam_size == 1 and stochastic_rounding_tau == 0 and not force_update:
            # a faster algorithm for a special case of one codebook
            return _greedy_find_best_codes(reference=_flat_reference, codebook=flat_codebooks[0],
                                           chunk_size_values=chunk_size_bytes // _flat_reference[0, 0].nbytes,
                                           code_dtype=prev_codes.dtype)
```

The recipe specifies beam size one. The default stochastic rounding parameter is zero, and the store-true force flag is absent. [src/pv_optimizer.py L72–81](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L72-L81) and [finetune_fsdp.py L191–196](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L191-L196) establish these conditions. That selects the following chunked computation.

[src/beam_search_l2.py L266–273](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L266-L273)

```python
    chunk_size = chunk_size_values // len(codebook)
    codebook_norms_sq = codebook.square().sum(dim=-1)
    new_codes = torch.empty((len(reference),), dtype=code_dtype, device=reference.device)
    for chunk_start in range(0, len(reference), chunk_size):
        new_codes[chunk_start: chunk_start + chunk_size] = torch.addmm(
            codebook_norms_sq[None], reference[chunk_start: chunk_start + chunk_size], codebook_t, alpha=-2
        ).argmin(-1)
    return new_codes.unsqueeze(-1)
```

**Comparison.** Each candidate row $c$ receives $\|c\|^2-2r^\top c$ for the normalized reference $r$. The omitted $\|r\|^2$ is constant across candidates. The helper named beam search thus performs an exhaustive nearest-entry comparison for this single table, without visiting a sequence of partial additive codes. [src/beam_search_l2.py L121–127](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L121-L127) puts only the proposed groups back into a copy of the previous indices. A group can select its original index.

## 9. Apply the discrete trust threshold after decoding

**Main body.** [Algorithm 2, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=6) bounds the selected subspace. A cap on group count alone leaves the total decoded displacement uncontrolled. The released example adds a second selection.

**Release.** [src/beam_search_l2.py L129–136](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L129-L136) decodes the proposed assignment, sums squared changes within each group, gathers the result in the previous priority order, takes a cumulative sum and then its square root.

[src/beam_search_l2.py L139–146](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/beam_search_l2.py#L139-L146)

```python
        num_codes_selected = 1 + torch.searchsorted(
            flat_ordered_cumulative_norms, trust_ratio * prev_dequantized_weight.norm(), side='left'
        )
        truncated_flat_indices_to_update = flat_indices_to_update[:num_codes_selected]  # sorted most to least important
        flat_new_codes = flat_prev_codes.index_put(  # <-- note: this is an out-of-place operation
            (truncated_flat_indices_to_update[:, None], torch.arange(num_codebooks, device=codebooks.device)[None, :]),
            flat_new_codes[truncated_flat_indices_to_update]
        )
```

**Comparison.** For old decoded weight $U$ the threshold is $0.01\|U\|_F$. The left insertion position is the first cumulative norm at least as large as the threshold. Adding one includes that group. If the very first jump exceeds the threshold, the slice still admits it. If no cumulative norm reaches the threshold, ordinary slicing stops at the list end. A reported trust ratio therefore describes a prefix rule with a possible overshoot. It is not a hard constraint on the final norm. The [independent calculation](checks.py) separates the count limit, crossing group and number of actual changes.

## 10. Write the integer state and refresh the student

**Main body.** [Algorithm 3 line 13, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=6) changes the discrete assignments. [§3.4, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=7) allows a straight-through variant.

**Release.** [src/aq.py L248–257](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L248-L257) writes the chosen indices. [src/aq.py L117–139](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L117-L139) expands sub-32-bit codes to int32 for indexing and copies new values into the underlying storage on write. [src/pv_optimizer.py L290–308](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L290-L308) keeps a separate copy for comparison and exposes a possible interpolation.

[src/pv_optimizer.py L301–305](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L301-L305)

```python
                    if self.delta_decay != 0 and self.is_straight_through:
                        self.straight_through_buffer_by_name[name][...] = (
                                self.delta_decay * quantized_weight() + (1 - self.delta_decay) * reference_weight
                        )
                        # if not is_straight_throuh, param will be properly updated in _update_dequantized_weights
```

[src/pv_optimizer.py L332–362](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L332-L362) overwrites the student from the freshly decoded representation. The single-owner branch writes directly. With sharding the owner splits the dense result by rank and sends the pieces to the matching buffers.

**Comparison.** The command's zero decay skips the interpolation, so the continuous reference survives intact even if the discrete lookup stays put. The **next forward pass** nevertheless uses the decoded student, with changed continuous values and the accepted indices. [src/pv_optimizer.py L307–318](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L307-L318) distinguishes a fraction of changed groups from a count of individual subcodes. In this one-book case the two units coincide.

## 11. Identify the checkpoint that can be converted

**Main body.** [§3.4, p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=7) motivates distributed optimization. The file layout and conversion procedure are release details.

**Release.** [finetune_fsdp.py L824–844](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L824-L844) distinguishes the validation-selected model from periodic training snapshots. [finetune_fsdp.py L595–606](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L595-L606) stores metadata and rank-specific state for resumption. [src/pv_optimizer.py L379–398](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/pv_optimizer.py#L379-L398) places the continuous buffers and the quantized-weight states inside that optimizer state. The model-saving routine has a different directory and file structure.

[finetune_fsdp.py L614–622](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L614-L622)

```python
    output_path = os.path.join(args.save, "best_model")
    os.makedirs(output_path, exist_ok=True)
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    local_quantized_weight_names = set()
    for name, quantized_weight in optimizer.iterate_local_quantized_weights():
        torch.save(quantized_weight, os.path.join(output_path, f"{name}.pth"))
        local_quantized_weight_names.add(name)
```

[finetune_fsdp.py L624–645](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/finetune_fsdp.py#L624-L645) gathers names, removes the dense copies from a full state dictionary and retains the remaining parameters on rank zero. [convert_legacy_model_format.py L68–80](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/convert_legacy_model_format.py#L68-L80) loads the resulting `non_quantized_state_dict.pth`. [convert_legacy_model_format.py L83–98](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/convert_legacy_model_format.py#L83-L98) looks for a separate weight file for each bias-free linear and installs a quantized module for each match.

**Comparison.** The FSDP loader needs the contents of the `best_model` directory if this save path was taken. The conversion excerpt at [README.md L207–220](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L207-L220) uses `$ORIG_MODEL_PATH` and `$MODEL_PATH`. In the earlier example [README.md L178–186](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L178-L186), `MODEL_PATH` denotes the base model. A periodic optimizer snapshot alone lacks the expected files. Even correcting both paths leaves a separate branch condition.

**Conversion as printed.** [convert_legacy_model_format.py L104–115](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/convert_legacy_model_format.py#L104-L115) requires both model arguments. [convert_legacy_model_format.py L142–146](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/convert_legacy_model_format.py#L142-L146) makes `--monkeypatch_old_pickle` opt-in. The training command includes it, but the separate conversion command omits it.

[convert_legacy_model_format.py L166–179](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/convert_legacy_model_format.py#L166-L179)

```python
    if not args.monkeypatch_old_pickle:
        quantized_model = get_model(
            args.base_model, args.quantized_model, dtype=args.load_dtype, trust_remote_code=args.trust_remote_code,
            attn_implementation=args.attn_implementation
        )
    elif args.p_finetuned_state_dict:
        quantized_model = load_quantized_model_with_old_pickle(
            args.base_model, args.quantized_model, dtype=args.load_dtype, trust_remote_code=args.trust_remote_code,
            attn_implementation=args.attn_implementation
        )
    elif args.pv_fsdp_dir:
        quantized_model = load_quantized_model_from_fdsp_checkpoint(
            args.base_model, args.pv_fsdp_dir, dtype=args.load_dtype, trust_remote_code=args.trust_remote_code,
        )
```

Consequently the printed converter enters the **first** branch. [src/modelutils.py L61–75](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/modelutils.py#L61-L75) requests locally available base weights and passes the truthy `./doesnt_matter` placeholder on to [src/modelutils.py L240–253](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/modelutils.py#L240-L253), which expects numbered layer files in that directory. It never reaches the FSDP helper. At this revision the intended path requires the conversion process itself to select `--monkeypatch_old_pickle`, to supply `--pv_fsdp_dir` pointing to the saved `best_model` directory and to omit the alternative P-only state. [convert_legacy_model_format.py L158–164](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/convert_legacy_model_format.py#L158-L164) enforces the exclusive choice. The syntactically required `--quantized_model` argument is unused on that branch.

## 12. Follow the exported state through a projection

**Conditional conversion.** Once the FSDP branch above is selected, [convert_legacy_model_format.py L176–200](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/convert_legacy_model_format.py#L176-L200) unwraps the integer storage, optionally casts indices to the requested int32 type and calls the ordinary quantized-model saver. [src/modelutils.py L257–274](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/modelutils.py#L257-L274) writes numbered decoder layers and a separate remainder. [src/modelutils.py L240–254](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/modelutils.py#L240-L254) reloads the layers and restores that remainder. The reference projection reads the current representation at use time.

[src/aq.py L17–33](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L17-L33)

```python
class QuantizedLinear(nn.Module):
    def __init__(self, quantized_weight: QuantizedWeight, bias: Optional[nn.Parameter]):
        super().__init__()
        self.out_features, self.in_features = quantized_weight.out_features, quantized_weight.in_features
        self.quantized_weight = quantized_weight
        self.bias = bias
        self.use_checkpoint = False

    def _forward(self, input: torch.Tensor):
        return F.linear(input, self.quantized_weight(), self.bias)

    def forward(self, input: torch.Tensor):
        if getattr(self, "use_checkpoint", False) and torch.is_grad_enabled():
            return checkpoint(
                self._forward, input, use_reentrant=False, preserve_rng_state=False, determinism_check="none"
            )
        return self._forward(input)
```

**Comparison.** [src/aq.py L199–209](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/src/aq.py#L199-L209) reconstructs the weight from indices, tables and scales. This forward expression explicitly supplies a decoded matrix to a linear operation. The optional inference-library export at [README.md L222–222](https://github.com/Vahe1994/AQLM/blob/a35bcf137cd8654953709fa756d53416ed7dc81e/README.md#L222-L222) would be a separate conversion. The existence of the tuning checkpoint establishes neither a fused integer kernel nor its memory footprint.

**Verification boundary.** This reading covers the PV-Tuning branch and the single-book recipe. The proof for exact minimization and the smoothness argument for the ideal linearized update do not certify each adaptive, minibatch, buffer-based iteration. Preprocessing, FSDP communication, historical checkpoints, reload compatibility and model quality were not exercised. No downloaded model code was run.
