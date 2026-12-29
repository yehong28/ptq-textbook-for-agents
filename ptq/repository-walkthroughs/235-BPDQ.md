# 235 · BPDQ: Bit-Plane Decomposition Quantization on a Variable Grid for Large Language Models

[ICML 2026 manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bt/chen26bt.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bt/chen26bt.pdf) · [KingdalfGoodman/BPDQ at `0e1c940ad9cbcfebd70b331cd84745faba522184`](https://github.com/KingdalfGoodman/BPDQ/tree/0e1c940ad9cbcfebd70b331cd84745faba522184)

## What the bit count controls

[Section 3, Eq. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bt/chen26bt.pdf#page=3) represents each weight in one output row and column group as an offset plus a weighted sum of binary digits. For two planes the possible values are $c_0$, $c_0+c_1$, $c_0+c_2$ and $c_0+c_1+c_2$. An ordinary uniform code ties the two increments in a two-to-one ratio. BPDQ learns them separately. For example, increments one and four give gaps of one, three and one after sorting. The four levels still satisfy a shared-sum constraint. They are not four independently fitted centroids.

The repository distributes the relevant backend as a patch for GPTQModel v5.7.0 ([README.md L49–64](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/README.md#L49-L64)). The line numbers below refer to that patch, with leading plus signs retained. The workflow at [README.md L68–81](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/README.md#L68-L81) needs local model and calibration paths. Applying the patch to the upstream dependency and executing the kernels remain unverified.

[config.yaml L18–24](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/config.yaml#L18-L24)

```yaml
sweep:
  bpdq:
    w_bits: [8]
    msbits: [4, 3, 2]
    group_sizes: [128]
    n_iters: [10]
    alpha: [1.0e-4]      # ⚠️ 1.0e-4, NOT 1e-4
```

The selected Qwen3-0.6B configuration uses asymmetric initialization and requests bfloat16 ([config.yaml L14–16](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/config.yaml#L14-L16), [config.yaml L42–46](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/config.yaml#L42-L46)). The C4 loader takes the first 1,024 text entries from the named local training shard. It does not sample random windows here.

[bpdq_work_flow_git.py L168–171](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq_work_flow_git.py#L168-L171)

```python
def build_calibration_dataset() -> List[str]:
    local_c4_file = "YOUR_PATH/model/datasets/c4_local/en.noblocklist/c4-train.00001-of-01024.json.gz"
    ds = load_dataset("json", data_files={"train": local_c4_file}, split="train").select(range(1024))
    return ds["text"]
```

The driver constructs a separate run for each plane count. The initial grid is eight bits wide even for the two-plane model.

[bpdq_work_flow_git.py L418–432](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq_work_flow_git.py#L418-L432)

```python
                                    bpdq_cfg = BPDQConfig(
                                        msbits=msbit,
                                        n_iters=n_iters,
                                        alpha=alpha
                                    )
                                    quant_cfg = QuantizeConfig(
                                        bits=w_bits,
                                        group_size=group_size,
                                        sym=args.sym,
                                        quant_method=METHOD.BPDQ, 
                                        format=FORMAT.BPDQ,       
                                        bpdq=bpdq_cfg,            
                                        desc_act=False,
                                        act_group_aware=True,
                                        offload_to_disk=False,  
```

The launcher forwards that configuration to the model loader, calls quantization with batch size one and saves the result ([bpdq_work_flow_git.py L181–201](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq_work_flow_git.py#L181-L201), [bpdq_work_flow_git.py L435–438](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq_work_flow_git.py#L435-L438)). The processor patch selects the BPDQ implementation by method ([bpdq.patch L7–17](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L7-L17)). The requested group-aware order and ten refinements agree with [§4.1, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bt/chen26bt.pdf#page=5). The sweep fixes 128 columns per group even though the paper also considers 64 for the lower widths.

## Choose an order and a target for one group

The quantization routine requires groups that divide the input dimension. It defaults to processing blocks of 128 columns, enlarging them if needed ([bpdq.patch L3073–3085](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3073-L3085)). This distinction matters when following an error beyond its current group.

[bpdq.patch L3104–3113](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3104-L3113)

```diff
+        if self.qcfg.act_group_aware:
+            diag_h = torch.diag(self.H)
+            local_perms, local_values = compute_local_perms(diag_h, group_size, return_values=True)
+            global_perm = compute_global_perm(diag_h, group_size, precomputed_values=local_values)
+            del local_values
+            final_perm = compose_final_perm(local_perms, global_perm, group_size)
+            W = W[:, final_perm]
+            self.H = self.H[final_perm][:, final_perm]
+
+        Hinv, damp = self.hessian_inverse(self.H)
```

The diagonal supplies a local order for each group and a separate order of groups. The same permutation is applied to weight columns and both axes of the calibration matrix. The call to the inherited Hessian helper then supplies the object used as the triangular propagation factor. The patch establishes how that result is consumed. The complete upstream accumulation and inversion implementation is outside this comparison.

The current block starts as a clone of the working matrix, with separate arrays for the reconstructed values and propagation errors ([bpdq.patch L3130–3140](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3130-L3140)). For the next group the routine fits the initialization quantizer to this working block.

[bpdq.patch L3145–3150](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3145-L3150)

```diff
+                self.quantizer.find_params(W1_acc[:, g0:g1], weight=True)
+                curr_scale = self.quantizer.scale.to(dtype_acc)
+                curr_zero  = self.quantizer.zero.to(dtype_acc)
+
+                W_target = W1_acc[:, g0:g1].contiguous().clone()        # Current target Weights
+                W_process = W1_acc[:, g0:count].contiguous().clone()    # W_process = Quantized Weights + Error propagation
```

The target is frozen *at group entry*. It can already contain corrections from earlier groups. Calling it the original weight in the context of the local refit means the pre-iteration target for this group, which need not equal the original checkpoint slice. The second clone extends through the rest of the current processing block.

## Initialize the planes and fit coefficients

[Section 3.2, Eqs. 5–6, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bt/chen26bt.pdf#page=4) retains the high planes of an integer approximation. The helper enumerates bits from the least significant upward ([bpdq.patch L2851–2854](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2851-L2854)), so selecting a suffix implements this ordering.

[bpdq.patch L2936–2942](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2936-L2942)

```diff
+        q = torch.clamp(torch.round(W_target / scales) + zeros, 0, 2**bplane_bits - 1)
+        # all_planes: [BITS, B, group_size]
+        all_planes = self.bit_plane_decomposition(q, bplane_bits) 
+        start_bit_index = bplane_bits - msb_num
+
+        c_store_iter = self.solve_C(W_target, all_planes[start_bit_index:], U_loc, 
+                                    num_plane=msb_num, alpha=alpha, dtype_store=dtype_store, dtype_acc=dtype_acc)
```

For example, integer 173 has binary representation `10101101`. Retaining the last two entries in the low-to-high stack gives digits zero and one for positions six and seven. Their influence after initialization comes from refitted coefficients. It is unnecessary to retain a multiplier of 64 or 128.

For each output row, arrange the $k$ binary columns and a final all-ones column into $A$ of shape $g\times(k+1)$ ([bpdq.patch L2856–2865](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2856-L2865)). The last coefficient is the group offset. If $U_g$ is the local upper triangular factor, the implementation first forms $\widetilde A=U_g^{-\top}A$ and $\widetilde y=U_g^{-\top}y$ using triangular solves.

[bpdq.patch L2871–2878](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2871-L2878)

```diff
+        X_rhs = X_batched.permute(1, 0, 2).reshape(group_size, B * n_features).contiguous()  # [G, B*n]
+        Xp_flat = torch.linalg.solve_triangular(U.transpose(0, 1), X_rhs, upper=False)       # solve(U^T, ·)
+        Xp = Xp_flat.reshape(group_size, B, n_features).permute(1, 0, 2).contiguous()        # [B,G,n]
+
+        # Pre-whiten Y (Target Weights)
+        Y_rhs = W_target.to(dtype_acc).transpose(0, 1).contiguous()                          # [G,B]
+        Yp_T = torch.linalg.solve_triangular(U.transpose(0, 1), Y_rhs, upper=False)          # [G,B]
+        Yp = Yp_T.transpose(0, 1).contiguous()   
```

[bpdq.patch L2880–2883](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2880-L2883)

```diff
+        XT = Xp.transpose(1, 2)     
+        XTX = XT @ Xp 
+        A = XTX + I * float(alpha)    
+        rhs = XT @ Yp.unsqueeze(-1)
```

This is the column-oriented equivalent of weighting a row residual on the right by $U_g^{-1}$. The ridge term of $10^{-4}$ applies to the constant feature as well as each plane, consistent with the damping qualification following Eq. 6. Failed rows from the batched solve fall back to least squares on the regularized normal equations. Nonfinite coefficients trigger an exception ([bpdq.patch L2885–2899](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2885-L2899)).

## Alternate hard assignments and a new grid

The patch builds all binary vectors by Cartesian product and caches them ([bpdq.patch L3047–3055](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3047-L3055)). With two, three or four planes there are four, eight or sixteen candidate reconstructions per output row. All rows share the binary patterns, while their fitted coefficients can differ.

[bpdq.patch L2950–2957](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2950-L2957)

```diff
+        for it in range(n_iters):
+            # restore W_processing to same start
+            W_processing = base_processing.clone()
+
+            # 1) build v_cands (float) from c
+            C_coeffs = c_store_iter[:, :-1, 0].to(dtype_acc).contiguous()                   # [rows, k]
+            C_bias   = c_store_iter[:,  -1, 0].to(dtype_acc).contiguous()                   # [rows]
+            v_cands  = C_coeffs.matmul(candidate_vectors_float.t()) + C_bias.unsqueeze(1)   # [rows, ncand]
```

The restored working snapshot prevents the same propagation errors from accumulating across iterations. What carries forward is the refitted grid. For each column the routine compares the *currently compensated* weight with every candidate.

[bpdq.patch L2965–2975](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2965-L2975)

```diff
+            for t in range(G):
+                y_col = W_processing[:, t]                                  # [rows]
+
+                diff = y_col.unsqueeze(1) - v_cands                         # [rows, ncand]
+                best_idx = diff.pow(2).argmin(dim=1)                        # [rows]
+
+                best_b = candidate_vectors[best_idx]                        # [rows, k]
+                B_final[:, :, t] = best_b.transpose(0, 1).contiguous()
+
+                q_col = v_cands.gather(1, best_idx.view(-1, 1)).squeeze(1)  # [rows]
+                Q_old[:, t] = q_col
```

This realizes [Eqs. 7–8, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bt/chen26bt.pdf#page=4). The same diagonal divides every candidate error in a given column, so it cannot change the nearest candidate there. It does affect the signed error passed to the remaining columns.

[bpdq.patch L2977–2982](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2977-L2982)

```diff
+                err = (y_col - q_col) / d_loc[t]                            # Eq. (3)
+                E_old[:, t] = err
+
+                # propagate to tail: W_processing[:, t:] -= err * U_rows[t, t:]
+                U_seg = U_rows[t, t:tail_len].to(dtype_acc)                 # [tail_len - t]
+                W_processing[:, t:tail_len] = W_processing[:, t:tail_len] - err.unsqueeze(1) * U_seg.unsqueeze(0)
```

The update includes the current coordinate. Multiplication by its own diagonal removes the residual there. A later column in the same group sees the accumulated effect of earlier choices. After completing the group, the solver fits coefficients again against the stored target using the newly selected bits and reconstructs a new group matrix ([bpdq.patch L2987–2994](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2987-L2994)).

## Why propagation must be corrected after refitting

[Equation 9, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bt/chen26bt.pdf#page=5) addresses an inconsistency. The column loop distributed error for $Q_{\rm old}$. The model will actually use $Q_{\rm new}$. In the same local coordinates, the missing correction satisfies $\Delta E\,U_g=Q_{\rm old}-Q_{\rm new}$.

[bpdq.patch L2996–3004](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2996-L3004)

```diff
+            # delta-correction: ΔS U_loc = Q_old - Q_new
+            D = (Q_old - Q_new)                                       # [rows, G]
+
+            # Eq. (9) delta_E*U_{loc}=W_{old}-W_{new}
+            delta_E_T = torch.linalg.solve_triangular(U_loc.transpose(0, 1).to(dtype_acc), D.transpose(0, 1).contiguous(),upper=False,)
+            delta_E = delta_E_T.transpose(0, 1).contiguous()          # [rows, G]
+
+            # update E_group and tail to match new Q
+            E_new = E_old + delta_E                                   # Delta Correction
```

For a scalar diagonal two, target 1.4 and initial reconstruction 1.0, the old error coordinate is 0.2. If the refit raises the reconstruction to 1.2, the correction is −0.1. The sum is 0.1, exactly the coordinate obtained from the final residual. Reversing the subtraction would give 0.3. This also changes any downstream column with nonzero coupling.

The implementation overwrites the local group and adjusts remaining columns in the processing block only when such columns exist ([bpdq.patch L3006–3011](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3006-L3011)). With both group and default processing block equal to 128, that local tail is empty. The important route in this configuration is the outer update.

[bpdq.patch L3015–3019](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3015-L3019)

```diff
+            score = E_new.pow(2).sum()  # score by ||S_g||^2
+
+            if (results is None) or (score < results_score):  # solve_C → B-step → refit → delta
+                results_score = score
+                results = dict(W_processing=W_processing, Q_store=Q_new.to(dtype_store), E_group=E_new, B_final=B_final.clone(), c_store=c_store.clone())
```

The scalar score sums squared corrected errors across all rows and columns in the group. One iteration wins for the whole group. The strict comparison preserves the earlier winner on a tie. The next iteration uses the latest coefficients even if they did not win ([bpdq.patch L3022–3025](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3022-L3025)). The caller retains the winner's corrected error and bits ([bpdq.patch L3165–3170](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3165-L3170)).

[bpdq.patch L3191–3194](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3191-L3194)

```diff
+            # Global Propagation
+            # corr_out = bpdq_results["E_group"].matmul(Hinv[i1 + count - group_size : i2, i2:].to(dtype_acc))
+            corr_out = Err1.matmul(Hinv[i1:i2, i2:].to(dtype_acc))
+            W[:, i2:] = (W[:, i2:].to(dtype_acc) - corr_out).to(W.dtype) 
```

This is where the corrected group error reaches every later processing block. The local triangular solve and the global product serve distinct purposes.

## What is packed and what is multiplied

The caller undoes each local permutation before packing the binary digits at [bpdq.patch L3172–3185](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3172-L3185). The packer groups 32 columns into one int32 per plane and output row.

[bpdq.patch L3064–3069](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3064-L3069)

```diff
+        B_int = B_batch.to(torch.int32).contiguous()                # .round().clamp(0, 1) maybe redundancy
+        B_reshaped = B_int.reshape(Bits, M, GroupSize // 32, 32)
+        B_permuted = B_reshaped.permute(2, 0, 1, 3)                 # [Bits, M, G_blocks, 32] -> [G_blocks, Bits, M, 32]
+        shifts = torch.arange(32, device=B_batch.device, dtype=torch.int32).view(1, 1, 1, 32)
+        packed_int32 = (B_permuted << shifts).sum(dim=-1, dtype=torch.int32)
+        return packed_int32.contiguous()
```

The global group order is then reversed for both coefficient and bit arrays. The decoded matrix receives its inverse column permutation separately ([bpdq.patch L3202–3216](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3202-L3216)). The routine returns that matrix together with a payload containing `c` and `B` ([bpdq.patch L3226–3236](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3226-L3236)). Although the local score uses FP32 coefficients ([bpdq.patch L3122–3126](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3122-L3126)), the concatenated coefficients are cast to the module weight dtype at [bpdq.patch L3214–3216](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L3214-L3216). The selection loop therefore does not check the extra rounding introduced by narrowing those coefficients for storage.

For two planes, 128 columns and 16-bit coefficients, the payload per row-group is 256 bits of planes plus 48 bits for two increments and one offset. That is 2.375 bits per weight before metadata. The module registers the two buffers and preserves any separate linear bias ([bpdq.patch L2615–2623](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2615-L2623)). During inference it separates the last coefficient from the plane multipliers ([bpdq.patch L2683–2694](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2683-L2694)).

The LUT-GEMM branch is guarded by a literal false at [bpdq.patch L2698–2699](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2698-L2699). The live packed branch launches the Triton kernel with the selected group size and plane count ([bpdq.patch L2721–2746](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2721-L2746)). It shifts each 32-bit word, masks individual digits and forms the weighted sum in a tile ([bpdq.patch L2514–2532](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2514-L2532)).

[bpdq.patch L2534–2540](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2534-L2540)

```diff
+            w += bias_val[None, :]         # [32, BLOCK_N] fp32
+
+            accumulator = tl.dot(
+                x_chunk,                   # [BLOCK_M, 32]  bf16
+                w.to(OUTPUT_DTYPE),        # [32, BLOCK_N]  bf16
+                acc=accumulator,           # [BLOCK_M, BLOCK_N] fp32，
+            )
```

The group offset contributes to every reconstructed weight before the dot product. The optional linear bias is added to the output afterward ([bpdq.patch L2542–2548](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2542-L2548)). The Python reference reconstructs weights through a different path ([bpdq.patch L2651–2665](https://github.com/KingdalfGoodman/BPDQ/blob/0e1c940ad9cbcfebd70b331cd84745faba522184/bpdq.patch#L2651-L2665)). The packed branch establishes a concrete inference consumer for the saved planes, including the precision conversion immediately before multiplication.
