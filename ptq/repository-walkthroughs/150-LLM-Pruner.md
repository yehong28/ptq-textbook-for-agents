# LLM-Pruner | Remove coupled channels and recover the smaller model with LoRA

**Xinyin Ma, Gongfan Fang and Xinchao Wang.** *LLM-Pruner: On the Structural Pruning of Large Language Models*, NeurIPS 2023. [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf)

[§3, p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=3) orders the work into discovery, importance estimation and recovery. The unit of removal is a set of channels that must disappear together for the computation to remain well formed. The parameter savings come from **smaller dense matrices**. Quantization is a separate comparison in [Appendix §C.1, p. 16](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=16).

**Execution path.** [horseee/LLM-Pruner at `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`](https://github.com/horseee/LLM-Pruner/tree/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2) is checked out at `ptq/codebases/git-clones/horseee/LLM-Pruner/HEAD`. The [complete LLaMA script](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/scripts/llama_prune.sh#L1-L15) runs the Hugging Face pruning driver, then a separate recovery program. Its first command makes two important choices explicit.

[scripts/llama_prune.sh, L5–L5](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/scripts/llama_prune.sh#L5-L5) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```bash
CUDA_VISIBLE_DEVICES=0 python hf_prune.py --pruning_ratio 0.25 --device cpu  --eval_device cuda --block_wise --block_mlp_layer_start 4 --block_mlp_layer_end 30 --block_attention_layer_start 4 --block_attention_layer_end 30 --save_ckpt_log_name $prune_ckpt_path --pruner_type taylor --test_after_train --taylor param_first --save_model
```

[The shorter README command](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/README.md#L121-L130) omits `--save_model`, which guards the checkpoint needed by recovery. [The README's description](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/README.md#L134-L136) calls `param_mix` the Taylor default. [The parser](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L296-L309) and the script choose **`param_first`**, local ranking, one step, summed group scores and ten examples. The reconstruction below therefore follows first-order block pruning. The driver [loads the repository's own LLaMA class](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L13-L20), [sets the seed and keeps the pruning pass on the requested device](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L23-L46).

## 1. Choose roots and discover which dimensions must move together

**Main body.** [§3.1, Eqs. (1)–(2), p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=3) defines directional dependencies when a neuron has a single input or output neighbor. Repeatedly triggering those dependencies gives the groups in [Figure 2, p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=4). The example targets the internal MLP and attention groups, types A and B.

[hf_prune.py, L104–L112](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L104-L112) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
            "consecutive_groups": {
                layer.self_attn.q_proj: layer.self_attn.head_dim for layer in model.model.layers
            },
            "customized_pruners": {
                LlamaRMSNorm: llama_pruner.hf_rmsnorm_pruner,
            },
            "root_module_types": None, 
            "root_instances": [model.model.layers[i].self_attn.q_proj for i in range(args.block_attention_layer_start, args.block_attention_layer_end)] +
                              [model.model.layers[i].mlp.gate_proj for i in range(args.block_mlp_layer_start, args.block_mlp_layer_end)]
```

Ranges use zero-based indices 4 through 29, corresponding to decoder layers 5 through 30. That selection agrees with the 20% parameter target in [Appendix §B.1, p. 15](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=15). Query and gate are **triggers**. Restricting roots to those two module kinds does not confine deletion to their parameters.

* [The MLP](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/models/hf_llama/modeling_llama.py#L149-L158) multiplies activated gate outputs by the up projection elementwise. Removing one intermediate coordinate requires matching gate and up rows and one input column of down.
* [The attention projections](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/models/hf_llama/modeling_llama.py#L177-L199) reshape their outputs into heads of a fixed width. [Q and K interact head by head](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/models/hf_llama/modeling_llama.py#L211-L220). [V is mixed and projected back](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/models/hf_llama/modeling_llama.py#L233-L245). The corresponding removal covers an entire head in Q, K and V and the matching input columns of the output projection.

[The driver marks parameters differentiable](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L73-L89) and creates **two fixed eight-token sequences** for discovery. [MetaPruner](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L73-L87) uses these as trace inputs. [The graph builder](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L374-L386) first [records the gradient functions of recognized modules and traverses the model outputs](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L643-L696). It pairs input removals with upstream output removals and output removals with downstream input removals.

[LLMPruner/torch_pruning/dependency.py, L628–L634](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L628-L634) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
            for out_node in node.outputs:
                trigger = self.get_pruner_of_module(node.module).prune_out_channels
                handler = self.get_pruner_of_module(out_node.module).prune_in_channels
                dep = Dependency(
                    trigger=trigger, handler=handler, source=node, target=out_node
                )
                node.dependencies.append(dep)
```

[The reverse direction](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L620-L626) matters when two producers must change together. [Eligible roots](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L499-L539) start with all output indices for scoring. [The traversal](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L453-L469) keeps a stack of pending operations.

[LLMPruner/torch_pruning/dependency.py, L470–L478](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L470-L478) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
                for new_dep in node.dependencies:
                    if new_dep.is_triggered_by(fn):
                        new_indices = idxs
                        for mapping in new_dep.index_mapping:
                            if mapping is not None:
                                new_indices = mapping(new_indices)

                        if len(new_indices) == 0:
                            continue
```

[Visited operations are checked and duplicate requests merged](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L480-L497). This implements propagation through registered channel handlers and index mappings on a traced computation. The code relies on the selected roots, head grouping and module rules in addition to graph connectivity. [Channel mode](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L167-L189) uses different root types and [updates the hidden size](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L214-L220). The separate layer option truncates the decoder stack.

## 2. Measure next-token gradients and reduce them to a group score

**Main body.** [§3.2, Eq. (3), p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=4) approximates the loss change when a vector is set to zero. Since the samples need not come from pretraining, the linear term can matter. [Eqs. (4)–(5), p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=5) work per scalar and give a diagonal Fisher approximation for the quadratic term.

[hf_prune.py, L127–L130](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L127-L130) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
            if pruner_type in ['taylor']:
                example_prompts = get_examples('bookcorpus', tokenizer, args.num_examples, seq_len = 64).to(args.device)
                logger.log("Start Backwarding in iterative steps = {}...".format(i))
                if args.taylor in ['param_mix', 'param_second']:
```

[The sampler](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/datasets/example_samples.py#L25-L46) picks distinct sufficiently long BookCorpus training records and a random contiguous span from each. The active call requests **64 tokens**, although the helper defaults to 128 and [§4.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=6) describes ten 128-token samples for both discovery and gradients. The driver's [`max_seq_len` option](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L281-L283) does not override the explicit span or replace the fixed discovery prompts.

[hf_prune.py, L146–L150](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L146-L150) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
                loss = model(example_prompts, labels=example_prompts).loss
                logger.log("Loss = {}".format(loss))
                loss.backward()

            pruner.step()
```

[The causal language-model loss](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/models/hf_llama/modeling_llama.py#L704-L715) shifts labels one position and applies cross-entropy. The active branch takes one batch gradient. [The alternative per-example loop](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L130-L144) runs only for `param_second` and `param_mix`. It accumulates **mean** squared per-example gradients, clearing ordinary gradients between samples. Eq. (5) displays a sum, so the factor of ten matters when a quadratic term competes with the linear one.

[LLMPruner/pruner/hf_llama_pruner.py, L266–L271](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/pruner/hf_llama_pruner.py#L266-L271) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
                salience = layer.weight * layer.weight.grad

                if self.taylor in ['param_second']:
                    salience = layer.weight * layer.weight.acc_grad * layer.weight
                elif self.taylor in ['param_mix']: 
                    salience = salience - 0.5 * layer.weight * layer.weight.acc_grad * layer.weight
```

For an ordinary linear weight `w`, with batch gradient `g` and mean squared per-example gradient `F`, the active score starts with `w g`. The mixed option computes `w g − 0.5 w² F`. The second-only option uses `w² F`. These describe the linear handlers on this path.

[LLMPruner/pruner/hf_llama_pruner.py, L274–L278](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/pruner/hf_llama_pruner.py#L274-L278) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
            if prune_fn in [tp.prune_linear_out_channels, hf_linear_pruner.prune_out_channels]:
                if self.taylor == 'vectorize':
                    local_norm = salience.sum(1).abs()
                elif 'param' in self.taylor:
                    local_norm = salience.abs().sum(1)
```

[The input-channel branch](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/pruner/hf_llama_pruner.py#L284-L292) reduces down columns and selects the mapped indices. Vector scoring takes an absolute value **after** summing the signed products, so positive and negative terms can cancel. Element scoring sums the magnitudes. [The alignment code](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/pruner/hf_llama_pruner.py#L329-L344) combines repeated compatible shapes, then [reduces across coupled members](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/pruner/hf_llama_pruner.py#L221-L238). The script uses the paper's sum. The reducer also exposes product and maximum. Its positional `first` and `second` options do not establish the paper's general last-executed rule.


## 3. Select whole heads and MLP coordinates, then cut the matrices

**Main body.** [§3.2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=5) removes the lowest scoring groups, and [§4.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=6) distinguishes the approximate fraction of parameters removed from the fraction of groups. [The dispatch](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L174-L187) runs the local generator by default. [The global alternative](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L291-L320) pools scores and applies a common threshold.

[LLMPruner/torch_pruning/pruner/algorithms/metapruner.py, L247–L252](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L247-L252) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
                current_channels = self.DG.get_out_channels(module)
                target_sparsity = self.get_target_sparsity(module)
                n_pruned = current_channels - int(
                    self.layer_init_out_ch[module] *
                    (1 - target_sparsity)
                )
```

The number of channels to cut is the difference between current width and the integer retained fraction of the original width. [The group-size lookup](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L225-L245) finds the head dimension through the registered query projection.

[LLMPruner/torch_pruning/pruner/algorithms/metapruner.py, L263–L266](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L263-L266) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
                if consecutive_groups > 1:
                    imp = imp.view(-1, consecutive_groups).sum(1)

                imp_argsort = torch.argsort(imp)
```

[LLMPruner/torch_pruning/pruner/algorithms/metapruner.py, L273–L280](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L273-L280) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
                elif consecutive_groups > 1:
                    pruning_groups = imp_argsort[:(n_pruned//consecutive_groups)]
                    group_size = consecutive_groups
                    pruning_idxs = torch.cat(
                        [torch.tensor([j+group_size*i for j in range(group_size)])
                        for i in pruning_groups], 0)
                else:
                    pruning_idxs = imp_argsort[:n_pruned]
```

A 32-head layer of width 4,096 loses eight complete heads at 25%. An MLP of width 11,008 loses 2,752 intermediate coordinates. The latter agrees with the worked example in [Appendix §B.1, p. 15](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=15). Full-width external residual connections, embeddings and excluded layers explain why this is only approximately a 20% model reduction.

[The chosen indices trigger a fresh group traversal](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/algorithms/metapruner.py#L281-L284). [A validity check](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L403-L423) rejects a deletion that would empty an input or output dimension. [The group then invokes each handler](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/dependency.py#L158-L187). [The output handler](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/function.py#L146-L153) selects surviving rows and corresponding biases. Its input counterpart does the following.

[LLMPruner/torch_pruning/pruner/function.py, L155–L161](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/torch_pruning/pruner/function.py#L155-L161) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
    def prune_in_channels(self, layer: nn.Module, idxs: Sequence[int]) -> nn.Module:
        keep_idxs = list(set(range(layer.in_features)) - set(idxs))
        keep_idxs.sort()
        layer.in_features = layer.in_features-len(idxs)
        layer.weight = torch.nn.Parameter(
            layer.weight.data[:, keep_idxs])
        return layer
```

[The driver recounts parameters and recomputes each head count](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L150-L163) from the remaining Q width divided by the original head width. This agrees with the [dynamic flattening before output projection](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/models/hf_llama/modeling_llama.py#L242-L245). [The logged percentage](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L219-L225) is the ratio **retained**, so the percentage removed is its complement.

[hf_prune.py, L230–L235](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L230-L235) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
    if args.save_model:
        model.half()
        torch.save({
            'model': model, 
            'tokenizer': tokenizer,
        }, logger.best_checkpoint_path)
```

[The logger](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/utils/logger.py#L14-L28) names the file `pytorch_model.bin`. It contains the modified model object and tokenizer. [The release explains](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/README.md#L225-L232) why a uniform pretrained configuration cannot by itself describe these different layer widths. [The optional generation and perplexity code](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/hf_prune.py#L237-L269) measures the pruned model before adapter recovery.

## 4. Train low-rank corrections on the shortened matrices

**Main body.** [§3.3, Eq. (6), p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=5) adds a trainable product of two thin matrices to each fixed linear operator. [§4.1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=6) uses cleaned Alpaca for two epochs.

[scripts/llama_prune.sh, L9–L9](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/scripts/llama_prune.sh#L9-L9) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```bash
CUDA_VISIBLE_DEVICES=0 python post_training.py --prune_model prune_log/$prune_ckpt_path/pytorch_model.bin --data_path yahma/alpaca-cleaned --output_dir tune_log/$tune_ckpt_path --wandb_project llama_tune --lora_r 8 --num_epochs 2 --learning_rate 1e-4 --batch_size 64
```

[The recovery driver](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py#L33-L51) reads the saved structure, uses half precision on CUDA and computes gradient accumulation from the batch size. [The inherited defaults](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py#L231-L248) give a microbatch of four, hence 16 accumulation steps on one device, a 256-token cutoff and 2,000 held-out examples. [The train/validation split](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py#L136-L149) uses seed 42. [Prompt construction](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py#L53-L106) combines instruction, optional input and answer, assigns token labels and by default masks the user portion with `-100`. The loss therefore trains the response.

[The adapter setup](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py#L123-L133) calls a function named `prepare_model_for_int8_training`. [Its body](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/peft/utils/other.py#L48-L89) freezes parameters, conditionally handles an already 8-bit model and wraps the output head. No step here converts the saved model into an INT8 representation.

[LLMPruner/peft/tuners/lora.py, L409–L414](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/peft/tuners/lora.py#L409-L414) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
            self.lora_A.update(nn.ModuleDict({adapter_name: nn.Linear(self.in_features, r, bias=False)}))
            self.lora_B.update(nn.ModuleDict({adapter_name: nn.Linear(r, self.out_features, bias=False)}))
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
        self.to(self.weight.device)
```

All seven projection suffixes are targeted, including projections outside the pruned range. [Initialization](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/peft/tuners/lora.py#L416-L420) sets the second factor to zero and [the trainability rule](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/peft/tuners/lora.py#L362-L367) freezes ordinary parameters. The script uses rank 8 with default alpha 16 and dropout 0.05. Thus the adapter multiplier is two.

[LLMPruner/peft/tuners/lora.py, L497–L502](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/peft/tuners/lora.py#L497-L502) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
            result += (
                self.lora_B[self.active_adapter](
                    self.lora_A[self.active_adapter](self.lora_dropout[self.active_adapter](x))
                )
                * self.scaling[self.active_adapter]
            )
```

[Training](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py#L174-L203) uses AdamW, 100 warmup steps and FP16. The recipe's learning rate of 0.0001, batch size 64 and rank agree with [Appendix §B.2, p. 16](https://proceedings.neurips.cc/paper_files/paper/2023/file/44956951349095f74492a5471128a7e0-Paper-Conference.pdf#page=16). [The final save](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/post_training.py#L205-L216) passes through [the adapter state extractor](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/peft/peft_model.py#L110-L125).

## 5. Reload the pruned model and its adapter

[generate.py, L32–L39](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/generate.py#L32-L39) · commit `128a07d977f9b205d60ab14cfbc6a78f8a8e39d2`

```python
    elif args.model_type == 'tune_prune_LLM':
        pruned_dict = torch.load(args.ckpt, map_location='cpu')
        tokenizer, model = pruned_dict['tokenizer'], pruned_dict['model']
        model = PeftModel.from_pretrained(
            model,
            args.lora_ckpt,
            torch_dtype=torch.float16,
        )
```

[The generator also supports the pruned model alone](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/generate.py#L28-L31). For the recovered path it puts the combined model into [evaluation mode and runs autoregressive generation](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/generate.py#L44-L79). Eq. (6) permits folding the product into the base matrix, and [a merge operation exists](https://github.com/horseee/LLM-Pruner/blob/128a07d977f9b205d60ab14cfbc6a78f8a8e39d2/LLMPruner/peft/tuners/lora.py#L452-L466). The example's two-file loading path keeps the structural checkpoint and recovery weights separate. A reader needs both artifacts to recover that path. This static trace does not establish that any particular parameter count, latency or accuracy was reproduced.
