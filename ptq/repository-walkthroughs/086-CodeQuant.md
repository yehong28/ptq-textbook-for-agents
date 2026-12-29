# CodeQuant | Rotate the shared activation space and learn expert codebooks

**Xiangyang Yin, Xingyu Liu, Tianhua Xia, Bo Bao, Vithursan Thangarasa, Valavan Manohararajah, Eric Sather and Sai Qian Zhang.** *CodeQuant: Unified Clustering and Quantization for Enhanced Outlier Smoothing in Low-Precision Mixture-of-Experts*, ICLR 2026. [Paper](https://openreview.net/pdf?id=ATpchFiBQi) · [Local manuscript text](https://openreview.net/pdf?id=ATpchFiBQi)

[§3, pp. 3–4](https://openreview.net/pdf?id=ATpchFiBQi#page=3) separates activation smoothing from weight reconstruction. First a shared orthogonal change of basis makes activations easier to quantize. An optional permutation redistributes difficult weight columns across groups. Finally, each group gets its own scalar codebook. The mixture-of-experts (MoE) objective measures the combined expert output and the router distribution, since even small errors in a gate can change which experts execute.

**Execution path.** [The README](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/README.md#L36-L56) in [SAI-Lab-NYU/CodeQuant at `c149bc94997faa383bdada43fca6a620c2b12a42`](https://github.com/SAI-Lab-NYU/CodeQuant/tree/c149bc94997faa383bdada43fca6a620c2b12a42) orders the rotation, clustering and evaluation scripts. The walkthrough follows [`qwen3.yaml`](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/configs/qwen3.yaml#L1-L18) for Qwen3-30B-A3B. The local checkout is `ptq/codebases/git-clones/SAI-Lab-NYU/CodeQuant/c149bc94997faa383bdada43fca6a620c2b12a42`.

[configs/qwen3.yaml, L14–L22](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/configs/qwen3.yaml#L14-L22) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```yaml
common_setting:
  weight_group_size: -1
  input_group_size: -1
  cluster_num: 16
  activation_quantization_bit: 4

cluster:
  permutation: False
  max_sample: 512
```

[§4.1, p. 8](https://openreview.net/pdf?id=ATpchFiBQi#page=8) defines A4W4 here as four-bit linear activation quantization and 16 possible weight centroids. [Grouping](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/tensor_utils.py#L7-L27) interprets $-1$ as the entire row. This example has one codebook per output row and one activation range per token. It leaves permutation off, as the paper specifies for embedding-wise experiments.

## 1. Prepare the model and optimize a shared rotation

**Main body.** [§3.1, Eqs. (1)–(3), p. 4](https://openreview.net/pdf?id=ATpchFiBQi#page=4) uses the same rotation $R$ for all experts and the router. Orthogonality permits cancellation in the original linear maps. The learned objective is the distortion of $XR$ after activation quantization.

**Released code.** [The first script](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/rotation_fine_tune_script.py#L150-L177) reads the YAML relative to the script directory, seeds the random generators with 42 and [loads the eager-attention model](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/model_utils.py#L33-L64). Before fitting $R$, [scale fusion](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L387-L407) absorbs RMSNorm gains into the columns of [Q, K, V, router, gate and up projections](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L423-L456) and [the language-model head](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L506-L511). The gains become ones while normalization remains active.

[utils/rotation_utils.py, L19–L25](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L19-L25) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
    elif mode == "online":
        assert dim is not None, "dim must be specified"

        R1 = nn.utils.parametrizations.orthogonal(nn.Linear(dim, dim, bias=False, dtype=torch.float32),
                                                  orthogonal_map="cayley")

        return R1.to(device)
```

[Adam](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L58-L61) optimizes the original parameter beneath PyTorch's Cayley parametrization. [The hook registration](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/rotation_fine_tune_script.py#L75-L90) selects the outputs of input and post-attention layer norms across layers. [Detached activations](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/rotation_fine_tune_script.py#L32-L39) isolate these losses from the preceding model computation.

[script/rotation_fine_tune_script.py, L41–L43](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/rotation_fine_tune_script.py#L41-L43) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
            rot_output = rmsnorm_output.float() @ R.weight.to(rmsnorm_output.device)
            quant_rot_output = activation_quantizer((rot_output, ), group_size, activation_quantization_bit)
            loss_dict[module_name] = F.mse_loss(rot_output, quant_rot_output)
```

[The activation quantizer](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/quantization_utils.py#L55-L64) flattens leading dimensions into token rows and uses [masked row extrema](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/quantization_utils.py#L34-L39).

[utils/quantization_utils.py, L41–L45](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/quantization_utils.py#L41-L45) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
        scale = (max_val - min_val) / (2**quantization_bit - 1)
        scale.clamp_(min=1e-5)

        q = torch.round((tensor - min_val) / scale).clamp(0, 2**quantization_bit - 1)
        quant_tensor = q * scale + min_val
```

**Comparison.** This is a per-token asymmetric grid with a step floor and a floating reconstruction. The hooks observe the model and add loss terms. They do not replace the activations used by later layers during rotation fitting. [The training loop](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/rotation_fine_tune_script.py#L135-L148) sums the hook MSEs, backpropagates once and takes one shared rotation step.

## 2. Distinguish examples, updates and the saved rotation

**Main body.** [§4, p. 7](https://openreview.net/pdf?id=ATpchFiBQi#page=7) reports 1,024 WikiText-2 samples and 128 updates for rotation, followed by 512 samples and 64 updates for centroid refinement.

**Released code.** [The dataset](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/dataset_utils.py#L5-L20) takes the first requested training rows before shuffling. [The Qwen branch](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/rotation_fine_tune_script.py#L93-L115) wraps each text as a user turn with a generation prompt, disables thinking and applies padding and truncation.

[configs/qwen3.yaml, L28–L33](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/configs/qwen3.yaml#L28-L33) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```yaml
rotation:
  max_sample: 512
  batch_size: 16
  max_length: 256
  epochs: 4
  fine_tune_lr: 0.0001
```

With the requested 512 rows available, $4\times512/16=128$ rotation steps reuse 512 examples. [The clustering settings](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/configs/qwen3.yaml#L20-L26) yield $4\times512/32=64$ updates. Both stages cap length at 256 and use a learning rate of $10^{-4}$. The release matches the update counts while using half the stated rotation sample count.

[The rotation checkpoint](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/rotation_fine_tune_script.py#L199-L209) stores the parametrized state and hidden dimension. [Stage two](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L395-L428) reloads the base model, folds its gains again, [restores the module](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L11-L18) and copies its effective matrix to the participating GPUs.

[utils/rotation_utils.py, L154–L159](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L154-L159) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
    if model_type == "qwen":
        mlp_inputs = []
        for expert in layer.mlp.experts:
            mlp_inputs.append(expert.up_proj)
            mlp_inputs.append(expert.gate_proj)
        mlp_inputs.append(layer.mlp.gate)
```

[Right multiplication](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L186-L195) changes these PyTorch weights to $WR$ in output-by-input layout, just as for [Q, K and V](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L128-L138). A row input $xR$ then gives $xR(WR)^\top=xW^\top$. The [attention output](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L100-L111) and [expert down projections](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L219-L234) instead receive $R^\top W$ so their outputs stay in the rotated residual basis.

**Comparison.** [The embedding and head](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L253-L279) close the change of basis. [The fusion loop](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L355-L383) also has a second rotation branch, but the caller supplies `None`. Eq. (1) applies before any clustering or rounding changes the model.


## 3. Place optional outlier grouping before the first codebook

**Main body.** [§3.3, Figure 3, p. 6](https://openreview.net/pdf?id=ATpchFiBQi#page=6) combines high-variation and low-variation subgroups to spread a fixed centroid budget more evenly. Matching permutations on the two sides of a hidden coordinate preserve the unclustered function.

**Released code.** [The conditional call](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L435-L436) follows fusion and precedes clustering. In the optional grouped path, [the helper](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/permutation_utils.py#L95-L117) sorts by descending absolute column sum and splits into subgroups. Its order matches the column means in [Appendix A.2.1, Algorithm 1, p. 16](https://openreview.net/pdf?id=ATpchFiBQi#page=16) because all columns have equal length.

[utils/permutation_utils.py, L120–L127](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/permutation_utils.py#L120-L127) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
    group_stddevs = []
    for i in range(num_groups):
        stds = torch.std(groups[i], dim=1)  # (out_dim,)
        avg_std = stds.mean().item()
        group_stddevs.append((i, avg_std))

    # 4. Reorder groups using high-low pairing
    group_stddevs.sort(key=lambda x: x[1], reverse=True)  # sort by stddev, descending
```

[The selection loop](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/permutation_utils.py#L131-L162) takes the highest remaining score, adds low-scoring unused subgroups, then appends any leftover columns. [Attention](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/permutation_utils.py#L55-L77) derives the permutation from the first output chunk for each shared KV head, uses it on every repeated chunk and reorders the corresponding value rows.

**Comparison and limit.** The Qwen helper [calls attention with default sizes](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/permutation_utils.py#L238-L251). The inner [default subgroup width](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/permutation_utils.py#L79-L98) is 256, with an assertion on the input width. [The expert branch](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/permutation_utils.py#L254-L268) refers to `block_sparse_moe` and `w1/w2/w3`, while [the Qwen rotation path](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/rotation_utils.py#L152-L166) uses `mlp.experts` and named projections. The supplied run bypasses these compatibility issues. Enabling the flag alone does not establish a working grouped Qwen run.

## 4. Initialize row codebooks and collect two passes per batch

**Main body.** [§3.2, Eqs. (4)–(5), p. 5](https://openreview.net/pdf?id=ATpchFiBQi#page=5) represent each reconstructed scalar by one centroid index. The output target uses original weights and original inputs, while the candidate receives upstream clustering errors.

**Released code.** [The replacement list](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L101-L110) includes Q, K, V, the router gate and expert gate and up projections. [Conversion](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L171-L214) retains the original dense weights for the reference pass. Output and down projections are outside this replacement list. [The initial fit](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/cluster_utils.py#L27-L76) uses [seeded k-means++](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/cluster_utils.py#L79-L103) followed by nearest-centroid assignment and masked means, for at most 300 iterations or until the largest centroid change is below $10^{-6}$.

[cluster/ClusterLinear.py, L84–L88](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L84-L88) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
        cluster_weight = degroup(cluster_weight, self.group_size, self.weight.shape).detach()
        self.cluster_weight = nn.Parameter(cluster_weight, requires_grad=True)
        self.centroids = nn.Parameter(centroids.to(self.weight.device))
        self.assignments = assignments.detach().to(torch.uint8).to('cpu')
        self.centroids_optimizer = torch.optim.SGD([self.centroids], lr=self.lr)
```

[The initial codebooks are saved](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L293-L314) before [wrapping MoE modules](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L69-L92). [Only centroids and reconstructed weights](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L223-L228) retain gradients. [The clustering loader](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L319-L342) uses the same chat formatting as rotation calibration.

[script/cluster_fine_tune_script.py, L362–L370](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L362-L370) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
            set_calibration_mode(replaced_linear, wrapped_moes, True)  # calibration mode = True
            with torch.no_grad():
                _ = model(**inputs)

            set_calibration_mode(replaced_linear, wrapped_moes, False)  # calibration mode = False
            _ = model(**inputs)

            for lin in replaced_linear.values():
                lin.fine_tune_centroids()
```

**Comparison.** The first forward uses original rotated weights. The second uses the clustered model from the input onward, so a later projection really sees the accumulated error of earlier clustering. The stage-two forwards use [ordinary dense linear calls](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L103-L118). The activation quantization hooks used for evaluation are absent here.

## 5. Fit attention outputs separately and the routed mixture jointly

**Main body.** [Eq. (6), p. 5](https://openreview.net/pdf?id=ATpchFiBQi#page=5) gives attention projections their own reconstruction terms. The expert objective includes the combined output and a routing KL penalty, with $\lambda=1$ in [§4, p. 7](https://openreview.net/pdf?id=ATpchFiBQi#page=7).

**Released code.** The [attention branch](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L103-L116) caches reference outputs on CPU. During the second pass it differentiates the local MSE with detached input and returns a detached output.

[cluster/ClusterLinear.py, L121–L130](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L121-L130) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
    def _loss(self, input_arg):
        input_arg = input_arg.detach()
        calibrate_output = self.calibration_output.to(self.weight.device)
        outputs = F.linear(input_arg, self.cluster_weight, self.bias)
        loss = F.mse_loss(outputs, calibrate_output).to(input_arg.dtype)

        if self.cluster_weight.grad is not None:
            self.cluster_weight.grad.zero_()

        loss.backward()
```

Expert projections keep their gradient graph through the mixture. [The MoE wrapper](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterMoE.py#L33-L42) captures the reference hidden output and router logits, then computes a joint objective on the second pass.

[cluster/ClusterMoE.py, L49–L55](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterMoE.py#L49-L55) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
        loss_hidden = F.mse_loss(hidden, calibrate_output_hidden)
        loss_router = F.kl_div(F.log_softmax(router, dim=-1),
                               F.log_softmax(calibrate_output_router, dim=-1),
                               reduction='batchmean',
                               log_target=True)

        loss = loss_hidden + loss_router
```

[One backward call](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterMoE.py#L57-L65) supplies the gradients for the reconstructed weights inside that mixture.

**Comparison.** The implicit KL coefficient is one. With `log_target=True`, the reference distribution is the target, so the direction is $D_{\rm KL}(\Pi_{\rm reference}\|\Pi_{\rm clustered})$. Eq. (6) prints the clustered argument first. The implementation uses hidden-state mean squared error and a batch-mean KL, so their relative scale also depends on the reductions.

## 6. Convert weight gradients into centroid steps and reassign indices

**Main body.** [§3.2, Eqs. (7)–(9), p. 5](https://openreview.net/pdf?id=ATpchFiBQi#page=5) alternate continuous centroid updates and discrete reassignment. The proposed assignment compares $D_{1,j}C_{i,k}$ with $D_{2,j}W^R_{ij}$, using a candidate-input second moment and a cross-moment between candidate and original inputs.

**Released code.** [Gradient aggregation](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L137-L160) buckets every valid reconstructed-weight gradient by group and current index and counts members. Empty counts are clamped to one.

[cluster/ClusterLinear.py, L162–L171](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L162-L171) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
        avg_gradients = gradients_sum / cluster_count

        self.centroids_optimizer.zero_grad()
        grad = avg_gradients.to(self.centroids.dtype).to(self.centroids.device)
        if self.centroids.grad is None:
            self.centroids.grad = grad.clone()
        else:
            self.centroids.grad.add_(grad)

        self.centroids_optimizer.step()
```

Thus an SGD step uses the **mean** gradient within each centroid's membership. Direct differentiation of Eq. (4) through a shared scalar would sum the gradients, producing larger steps for more frequent codes. [The update skips modules with no gradient](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L175-L182) and takes its reassignment inputs from the second pass.

[cluster/ClusterLinear.py, L183–L190](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L183-L190) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
        inputs = self.cached_input.to(self.weight.device)
        updated_quantized_weight, centroids, assignments = kmeans_recluster(org_group_weight=group_weight,
                                                                            centroids=self.centroids,
                                                                            weight_group_size=self.group_size,
                                                                            mask=mask,
                                                                            inputs=inputs,
                                                                            target_inputs=inputs,
                                                                            org_weight_shape=self.weight.shape)
```

[The scoring routine](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/cluster_utils.py#L119-L130) computes the two diagonal statistics, clamping the first at $10^{-6}$.

[utils/cluster_utils.py, L132–L135](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/cluster_utils.py#L132-L135) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
    Bw = (org_group_weight * B_diag).unsqueeze(-1)
    Ac = (A_diag.unsqueeze(-1) * centroids.unsqueeze(1))
    score = (Bw - Ac).pow(2).masked_fill(~mask.unsqueeze(-1), float('inf'))
    assignments = torch.argmin(score, dim=2).to(torch.long)
```

**Comparison.** The caller passes the same cached tensor twice. For any channel whose second moment $d$ clears the floor, $D_1=D_2=d$, hence the score reduces to $d^2(W^R_{ij}-C_{i,k})^2$. The minimizing index is ordinary nearest-centroid assignment in exact arithmetic. The claimed cross-input correction disappears on those channels even though the preceding centroid gradient used a genuine two-pass target. [The gather](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/cluster_utils.py#L137-L142) and [weight copy](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/cluster/ClusterLinear.py#L191-L193) install the new assignment for the next batch.


## 7. Identify what the evaluator actually executes

**Main body.** [§3.4, pp. 6–7 and Figure 4](https://openreview.net/pdf?id=ATpchFiBQi#page=7) describe a simulated GPU lookup table with 16 centroids by 16 activation codes, stored in shared memory. [§4, p. 8](https://openreview.net/pdf?id=ATpchFiBQi#page=8) also discusses a separate CPU benchmark.

**Released code.** [Export](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L240-L247) and [final saving](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L455-L477) write three dictionaries containing reconstructed dense weights, centroids and assignments. [Evaluation](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/evaluation_script.py#L53-L87) repeats the normalization and rotation work, then loads only the first dictionary.

[script/evaluation_script.py, L98–L101](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/evaluation_script.py#L98-L101) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
    cluster_save_path = config["path"]["cluster_data_path"]
    cluster_ckpt = os.path.join(cluster_save_path, f"{model_type}_clustering_weight_dict_{postfix}.pt")
    cluster_weight_dict = torch.load(cluster_ckpt, weights_only=False)
    replace_model_weight(model, cluster_weight_dict)
```

[Replacement](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/model_utils.py#L68-L75) copies those tensors into ordinary modules. [The weight bit option](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/evaluation_script.py#L43-L50) is logged. [The evaluation call](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/evaluation_script.py#L104-L111) passes the activation bit count, and [the Qwen pattern](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/evaluation_utils.py#L93-L100) targets the same projection families as clustering.

[utils/evaluation_utils.py, L102–L108](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/evaluation_utils.py#L102-L108) · commit `c149bc94997faa383bdada43fca6a620c2b12a42`

```python
        for name, module in model.named_modules():
            if regex.search(name):
                hook = int_activation_quantization_pre_hook(module_name=name,
                                                        quantization_bit=quantization_bit,
                                                        input_group_size=input_group_size,
                                                        output_dict=None)
                module.register_forward_pre_hook(hook)
```

[The pre-hook](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/quantization_utils.py#L15-L24) substitutes min–max quantized and reconstructed inputs. [The evaluator](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/utils/evaluation_utils.py#L24-L76) computes next-token perplexity in 2,048-token windows and invokes the task harness.

**Comparison.** This path tests the numerical effect of codebook weights and rounded activations. The assignment tensors are stored as bytes and the evaluator operates on expanded weights. The paper's lookup-table hardware design and latency claims cannot be inferred from these forward passes. For mixed group settings, [the save names](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/cluster_fine_tune_script.py#L448-L457) and [the load name](https://github.com/SAI-Lab-NYU/CodeQuant/blob/c149bc94997faa383bdada43fca6a620c2b12a42/script/evaluation_script.py#L91-L100) both use the activation-based `postfix` despite computing a separate `cluster_postfix`. Runs differing only in weight grouping can therefore reuse the same artifact name.

**Scope.** This static walkthrough follows the supplied embedding-wise Qwen configuration and inspects the optional grouping branch separately. No model or dataset was loaded, no GPU simulator was run and no accuracy or timing results were reproduced.
