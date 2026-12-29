# 160 · Junk DNA Hypothesis: Pruning Small Pre-Trained Weights Irreversibly and Monotonically Impairs “Difficult” Downstream Tasks in LLMs

[ICML 2024 manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yin24b/yin24b.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yin24b/yin24b.pdf) · [VITA-Group/Junk_DNA_Hypothesis at `849d842ca4f711ace6e60bfacbec88ade157e165`](https://github.com/VITA-Group/Junk_DNA_Hypothesis/tree/849d842ca4f711ace6e60bfacbec88ade157e165)

The paper asks whether removing a small pretrained value has a different effect from keeping it fixed during adaptation. Those interventions can use the same magnitude ranking. They differ in what occupies excluded coordinates at the first forward pass, after each optimizer update and in the saved model. The inspectable release here concerns the GLUE transfer experiment. The Vicuna quantization study has a separate evidence boundary.

## 1. Locate the comparison and resolve the launcher

**Main body.** [§3.1.1, p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yin24b/yin24b.pdf#page=3) describes varying the amount of target-domain training data and comparing dense transfer with a fixed sparse mask. [§5, p. 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yin24b/yin24b.pdf#page=7) extends this design to two more cases, restoring small pretrained values after an update or allowing initially pruned weights to grow back. The example targets RoBERTa-Large and QNLI, with seeds 41, 42 and 43, sparsities 0.1 through 0.9 and the full training split ([README.md L44–64](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/README.md#L44-L64)).

[README.md L65–78](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/README.md#L65-L78)

```bash
      python Glue_prune_oneshot.py \
        --method Glue_noembed_freeze_weights \
        --validation_split_percentage $validation_split_percentage \
        --sparse_method \
        --noembed \
        --sparsity $sparsity \
        --model_name_or_path roberta-large \
        --task_name $TASK_NAME \
        --max_length 512 \
        --per_device_train_batch_size 16 \
        --learning_rate 2e-5 \
        --num_train_epochs 3 \
        --seed $seed \
        --output_dir ./roberta/Glue_noembed_freeze_weights/$TASK_NAME/$sparsity/$validation_split_percentage/$seed/
```

Several details prevent the example from identifying a runnable experiment as printed. The illustrated directory is `GLUE_tasks`, while the tracked file is under `True_GEM` ([README.md L54–59](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/README.md#L54-L59), [True_GEM/Glue_prune_oneshot.py L59–80](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L59-L80)). The task choices include lowercase `qnli` and use an ordinary string conversion. Uppercase `QNLI` fails that choice check. The example also passes `--sparse_method`. The sparse options register `--sparse_init` and `--sparse_mode` but no such flag before the parser consumes the arguments ([True_GEM/Glue_prune_oneshot.py L196–235](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L196-L235), [True_GEM/Glue_prune_oneshot.py L247–289](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L247-L289)).

[True_GEM/Glue_prune_oneshot.py L201–207](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L201-L207)

```python
    parser.add_argument(
        "--freeze_weights", action="store_true", help="noembed"
    )

    parser.add_argument(
        "--freeze_weights_frompretrain", action="store_true", help="noembed"
    )
```

These switches decide whether excluded values are reset. The string `Glue_noembed_freeze_weights` passed as `--method` is just a label used in the metric's experiment ID ([True_GEM/Glue_prune_oneshot.py L270–275](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L270-L275), [True_GEM/Glue_prune_oneshot.py L631–631](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L631-L631)). Neither freezing flag is present in the example. To isolate the intended operations, the following trace uses the tracked GLUE driver with the lowercase task, an explicit mask initialization and the appropriate flag for each comparison. This is conditional source analysis.

## 2. Establish which samples and parameters enter the intervention

**Paper.** The data-adequacy setting describes random sampling of training fractions. The driver first loads the GLUE task, then replaces the training split.

[True_GEM/Glue_prune_oneshot.py L378–384](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L378-L384)

```python
        validation_split_percentage=args.validation_split_percentage

        print ("validation_split_percentage",validation_split_percentage)
        raw_datasets["train"] = load_dataset(
            "glue", 
            args.task_name,
            split=f"train[:{validation_split_percentage}%]")
```

Despite the option name, this is a prefix of the training data. The normal validation split remains available. The later loader shuffles examples within the selected training data ([True_GEM/Glue_prune_oneshot.py L550–570](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L550-L570)). For a prefix below 100%, changing the shuffle order alone cannot move an excluded example into that prefix. The README loop only specifies 100%.

After constructing the sequence classifier and tokenizer ([True_GEM/Glue_prune_oneshot.py L425–438](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L425-L438)), the driver places the model on CUDA and makes a masking object.

[True_GEM/Glue_prune_oneshot.py L455–462](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L455-L462)

```python
    device= torch.device("cuda")
    modules=[model.cuda()]
    decay = CosineDecay(0.5, 100000)
    mask = Masking(device,None, prune_rate_decay=decay,
                    sparsity=args.sparsity, args=args)
    mask.add_module(modules)
    mask.init(model=modules, train_loader=None, device=device, mode=mask.sparse_init,
                density=( 1-args.sparsity))
```

[True_GEM/sparse/sparse_core.py L94–104](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L94-L104)

```python
    def add_module(self, modules):
        self.modules = modules
        for module in self.modules:
            for name, tensor in module.named_parameters():
                if len(tensor.size()) == 2 or len(tensor.size()) == 4:
                    self.names.append(name)
                    self.masks[name] = torch.ones_like(tensor, dtype=torch.float32, requires_grad=False).to(self.device)

        if self.noembed:
            print('Removing embeddings layers')
            self.remove_weight_partial_name('embed')
```

Eligible parameters have rank two or four. The example excludes names containing `embed`, and the helper also removes matches for `bias` and `norm` ([True_GEM/sparse/sparse_core.py L108–111](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L108-L111), [True_GEM/sparse/sparse_core.py L135–153](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L135-L153)). The rule is based on parameter shape and substrings. A task-specific classification matrix can be included alongside pretrained backbone matrices. The requested density applies to the mask population. It need not equal the fraction of nonzeros across all model parameters.

## 3. Distinguish unstructured density from N:M

**Main body.** [§2, p. 3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yin24b/yin24b.pdf#page=3) defines an unstructured mask at individual weights and N:M by the number **retained** in each consecutive group of $M$.

**Global magnitude.** The released option is spelled `sparse_unstuctured`. The implementation pools magnitudes from all eligible tensors before finding a threshold ([True_GEM/sparse/sparse_core.py L214–224](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L214-L224)).

[True_GEM/sparse/sparse_core.py L225–233](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L225-L233)

```python
            num_params_to_keep = int(len(all_scores) * density)

            threshold, _ = torch.topk(all_scores, num_params_to_keep, sorted=True)
            acceptable_score = threshold[-1]

            for module in self.modules:
                for name, weight in module.named_parameters():
                    if name not in self.masks: continue
                    self.masks[name] = ((torch.abs(weight)) > acceptable_score).float().data.to(device)
```

For $P$ eligible positions and requested sparsity $s$, the code takes $k=\lfloor P(1-s)\rfloor$ and compares with the smallest magnitude in the selected top $k$. A strict greater-than test removes the boundary itself. With magnitudes $(1,2,3,4)$ at 50% sparsity the cutoff is 3 and only 4 survives. With $(1,3,3,4)$ and $k=3$, both threes are excluded. A zero-sized top set would also leave no last threshold entry. The separate `dense` branch initializes all ones ([True_GEM/sparse/sparse_core.py L206–212](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L206-L212)), avoiding the loss of a boundary element even at nominally full density.

**Structured magnitude.** The parser defaults to `sparse_nm`. Its integer ratio option has no supplied default and the example omits it ([True_GEM/Glue_prune_oneshot.py L215–228](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L215-L228)). The masking constructor copies this mode from the parser ([True_GEM/sparse/sparse_core.py L51–57](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L51-L57)).

[True_GEM/sparse/sparse_core.py L240–241](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L240-L241)

```python
            prune_n=int (self.args.nm_ratio // 10 % 10 )
            prune_m=int (self.args.nm_ratio % 10)
```

[True_GEM/sparse/sparse_core.py L249–255](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L249-L255)

```python
                    W_metric = torch.abs(weight)
                    W_mask = (torch.zeros_like(W_metric)==1)
                    for ii in range(W_metric.shape[1]):
                        if ii % prune_m == 0:
                            tmp = W_metric[:,ii:(ii+prune_m)].float()
                            W_mask.scatter_(1,ii+torch.topk(tmp, prune_n,dim=1, largest=False)[1], True)
                    self.masks[name][W_mask] = 0
```

The first digit gives the number **removed**. In each matrix row the smallest entries within a contiguous group become zeros. For example, `28` removes two and retains six of every eight, which is a 6:8 pattern in the paper's convention. The distinction disappears at 4:8. A tail shorter than the number requested for removal cannot satisfy `topk`. The global density supplied by the driver does not set this branch's ratio. Leaving the ratio unset would lead to arithmetic on `None`. Supplying one fixed ratio while sweeping only `sparsity` would leave this local rule unchanged.

## 4. Map the four treatments to the actual parameter values

Let $M$ be the Boolean keep mask, $W_0$ the initial parameter and $V$ a candidate value immediately after an AdamW step. The mask object receives no optimizer at construction, and the driver later builds a separate AdamW optimizer ([True_GEM/Glue_prune_oneshot.py L573–586](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L573-L586)). The transfer rules operate by assigning parameter data.

[True_GEM/Glue_prune_oneshot.py L466–471](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L466-L471)

```python
    if args.freeze_weights_frompretrain:
        mask.hard_copy_module()
        mask.apply_freeze_mask()
        
    else:
        mask.apply_mask()
```

[True_GEM/sparse/sparse_core.py L570–573](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L570-L573)

```python
    def hard_copy_module(self):
        ## make hard copy of module
        
        self.copy_module = copy.deepcopy(self.modules[0].state_dict())
```

[True_GEM/sparse/sparse_core.py L591–598](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L591-L598)

```python
                        tensor.data = tensor.data*self.masks[name] + self.copy_module[name].data*(1-self.masks[name])
                        # if 'momentum_buffer' in self.optimizer.state[tensor]:
                        #     self.optimizer.state[tensor]['momentum_buffer'] = self.optimizer.state[tensor]['momentum_buffer']*self.masks[name]
                    else:
                        tensor.data = tensor.data*self.masks[name].half()
                        if name in self.name_to_32bit:
                            tensor2 = self.name_to_32bit[name]
                            tensor2.data = tensor2.data*self.masks[name]
```

The helper's `fp16` argument defaults to false and the driver leaves it there ([True_GEM/sparse/sparse_core.py L44–46](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L44-L46), [True_GEM/sparse/sparse_core.py L85–88](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L85-L88)). On this path the saved parameters are copied before the first restore. The complementary part of the mask supplies their original values. The ordinary mask operation simply multiplies by the keep mask ([True_GEM/sparse/sparse_core.py L547–566](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/sparse/sparse_core.py#L547-L566)).

| Treatment from §5 | Initialization and switches | First forward pass | After a normal update with mask handling |
|---|---|---|---|
| Dense transfer | `dense`, neither flag | $W_0$ | $V$ |
| Dense with freezing | Magnitude mask, `--freeze_weights_frompretrain` | $W_0$ | $M\odot V+(1-M)\odot W_0$ |
| Sparse transfer | Magnitude mask, `--freeze_weights` | $M\odot W_0$ | $M\odot V$ |
| Sparse to dense | Magnitude mask, neither flag | $M\odot W_0$ | $V$ |

The half branch in the last excerpt multiplies by a mask without adding back the pretrained complement. The distinction matters if that constructor setting is changed. The two switches are independent, so enabling both would first restore excluded entries and then zero them on a normal iteration. Neither operation here resets Adam's moments. Masking after an update also differs from preventing the gradient computation.

## 5. Trace the last update into evaluation and storage

[True_GEM/Glue_prune_oneshot.py L694–701](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L694-L701)

```python
            loss = loss / args.gradient_accumulation_steps
            accelerator.backward(loss)
            if step % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress_bar.update(1)
                completed_steps += 1
```

The optimizer and scheduler step under the driver's accumulation condition. Step-based checkpointing, when enabled, precedes the mask handling ([True_GEM/Glue_prune_oneshot.py L709–714](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L709-L714)). Then the driver tests for termination.

[True_GEM/Glue_prune_oneshot.py L716–725](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L716-L725)

```python
            if completed_steps >= args.max_train_steps:
                break

            if args.freeze_weights_frompretrain:
                mask.apply_freeze_mask()
            if args.freeze_weights:       
                mask.apply_mask()
        model.eval()
        samples_seen = 0
        for step, batch in enumerate(eval_dataloader):
```

When the last optimizer step reaches `max_train_steps`, the break bypasses **both** assignments. Evaluation can therefore see the unconstrained last update. For example, suppose a coordinate is excluded, its initial value is 0.04 and the last optimizer update changes the current value by 0.01. With ordinary post-step projection the sparse and frozen cases would finish at 0 and 0.04. Skipping the projection can leave 0.01 and 0.05 respectively. Whether a real excluded parameter moves depends on its actual update.

[True_GEM/Glue_prune_oneshot.py L780–788](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L780-L788)

```python
    if args.output_dir is not None:
        accelerator.wait_for_everyone()
        if args.seed == 41:
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                args.output_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save
            )
        if accelerator.is_main_process:
            tokenizer.save_pretrained(args.output_dir)
```

The final pretrained-model writer is conditional on seed 41. The tokenizer writer is outside that seed condition. The existence of an output directory or tokenizer alone does not demonstrate a matching model checkpoint for all three seeds. The final writer receives the current model, with no mask reapplication shown between the last evaluation and this save ([True_GEM/Glue_prune_oneshot.py L756–787](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/True_GEM/Glue_prune_oneshot.py#L756-L787)). A mask-count diagnostic alone cannot certify that the stored parameters obey it.

## 6. Keep the quantization experiment separate

[§4, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yin24b/yin24b.pdf#page=6) specifies GPTQ on all linear layers for the comparison with magnitude pruning. The repository inventory at the linked revision contains the GLUE driver, an XNLI driver, two sparse helpers and supporting documentation and figures. The remaining task examples in the README contain release placeholders ([README.md L93–115](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/README.md#L93-L115), [README.md L123–169](https://github.com/VITA-Group/Junk_DNA_Hypothesis/blob/849d842ca4f711ace6e60bfacbec88ade157e165/README.md#L123-L169)). The inspected Python files do not include a GPTQ entry point. The calibration examples, bit settings, grouped grid, compensation order and saved representation of the paper's Vicuna comparison remain unverified here. None can be inferred from the GLUE mask initializer.
