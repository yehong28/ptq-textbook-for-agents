# LRQK + KVQuant | Which approximation selects tokens and which changes their values?

**Tenghui Li et al.** *Efficient Low Rank Attention for Long-Context Inference in Large Language Models*, NeurIPS 2025. [Conference manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=1) · [Local PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf) · [Pinned source tree](https://github.com/tenghuilee/LRQK/tree/caf16293db2e4423a84ab2e895bacf64479f1eb7). The local checkout is `ptq/codebases/git-clones/tenghuilee/LRQK/caf16293db2e4423a84ab2e895bacf64479f1eb7`.

LRQK fits a small representation of each key so a new query can rank a long history cheaply. A selected row still supplies a key and value at the full head dimension. KVQuant changes the numbers in those rows before LRQK ever sees them. The main body develops the selector. The combined experiment appears in [Appendix B.5, p. 23](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=23). Neither the rank nor the bit width specifies how many bytes the combined release actually stores.

## Two ways into the combined model

The README distinguishes the current attention implementation from the Transformers 4.47 path and describes the compiled extension in [README.md, L9–L11](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/README.md#L9-L11) and [README.md, L29–L42](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/README.md#L29-L42). For the Qwen2.5-7B-Instruct configuration, the three quantities in the appendix correspond to the proxy dimension, the number of selected historical rows and the number of protected recent rows.

[eval_configs_lrqk/rebattle_eval_seq_ruler_kvquant.py, L97–L104](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/eval_configs_lrqk/rebattle_eval_seq_ruler_kvquant.py#L97-L104)

```python
        lrqk_rank = 32,
        lrqk_num_active_tokens = 2048,
        lrqk_lite_tokens = 64,
        lrqk_max_iter = 2,
        lrqk_tol = 1e-2,
        kvquant_config=dict(
            quantizer_path="./kvquant.pickle/quantizers_Qwen2.5-7B-Instruct.pickle",
        ),
```

The chat wrapper fills in the model name and chooses the ordinary indices factory by default ([lrqk/wrap/chat_lrqk.py, L36–L67](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk/wrap/chat_lrqk.py#L36-L67)). It constructs a model with KVQuant projections, passes that instance into the LRQK model patch ([lrqk/wrap/chat_lrqk.py, L80–L96](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk/wrap/chat_lrqk.py#L80-L96)), then passes a fresh per-generation cache to generation ([lrqk/wrap/chat_lrqk.py, L139–L151](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk/wrap/chat_lrqk.py#L139-L151)). The attention patch binds the replacement forward methods to the existing model ([lrqk_attention.py, L2483–L2487](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L2483-L2487), [lrqk_attention.py, L2516–L2538](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L2516-L2538)). This order lets both modifications affect the same keys.

The standalone demonstration supplies a separate prompt file and quantizer path, with prompt truncation in [demo_kvquant.py, L12–L27](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/demo_kvquant.py#L12-L27) and [demo_kvquant.py, L41–L51](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/demo_kvquant.py#L41-L51). Its numerical and residency settings differ.

[demo_kvquant.py, L93–L99](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/demo_kvquant.py#L93-L99)

```python
            r=32,
            num_active_tokens=2048,
            lite_tokens=64,
            max_iter=(10, 10),
            tol=(1e-8, 1e-8),
            lwattn_factory=lrqk.LightAttentionIndicesOffloadPrefill,
        ),
```

The demo allows ten iterations in each phase and a tighter tolerance. Its prefill factory also moves state to the host and restores it for decoding ([lrqk_attention.py, L1643–L1653](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1643-L1653), [lrqk_attention.py, L1669–L1681](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1669-L1681)). The two-iteration configuration above does not select this extra offload. A comparison that fixes only the rank and token counts leaves both differences uncontrolled.

## What reaches the cache

The KVQuant configuration defaults to four-bit nonuniform quantization, 16 calibration samples, 2,048 positions and WikiText-2. It assigns keys to per-channel quantizers and values to per-token quantizers, enables sparse outlier handling with threshold 0.99 and leaves the Fisher path unset ([kvquant_lib/__init__.py, L37–L61](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L37-L61), [kvquant_lib/__init__.py, L69–L96](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L69-L96), [kvquant_lib/__init__.py, L109–L128](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L109-L128), [kvquant_lib/__init__.py, L149–L151](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L149-L151)). When the named file is missing, the loader runs calibration before trying to read the saved quantizers ([kvquant_lib/__init__.py, L473–L480](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L473-L480)). Calibration loads a half-precision model and a sampled corpus, then passes the configured options to the layer quantizers ([kvquant_lib/__init__.py, L228–L245](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L228-L245), [kvquant_lib/__init__.py, L446–L466](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L446-L466), [kvquant_lib/__init__.py, L410–L431](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L410-L431)). The codebook fit uses normalized samples and a cluster count determined by bit width ([kvquant_lib/kvquant/simquant_module_quantizer.py, L498–L528](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/kvquant/simquant_module_quantizer.py#L498-L528)).

The split by projection name matters at generation time. The key installation in [kvquant_lib/__init__.py, L491–L517](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L491-L517) uses static ranges. The second installation switches to dynamic ranges for values.

[kvquant_lib/__init__.py, L521–L529](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/__init__.py#L521-L529)

```python
        make_quant_sim(
            model,
            pertokenquant,
            self.config.abits,
            perchannel=False,
            include_sparse=self.config.include_sparse,
            sparsity_threshold=self.config.sparsity_threshold,
            dynamicquantization=True,
            nuq=self.config.nuq,
```

The simulated linear layer computes the projection and identifies outliers before calling nonuniform reconstruction ([kvquant_lib/kvquant/simquant_module_quantizer.py, L698–L736](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/kvquant/simquant_module_quantizer.py#L698-L736), [kvquant_lib/kvquant/simquant_module_quantizer.py, L752–L767](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/kvquant/simquant_module_quantizer.py#L752-L767)). For dynamic ranges, outlier positions temporarily receive the median while the code finds extrema ([kvquant_lib/kvquant/simquant_module_quantizer.py, L302–L315](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/kvquant/simquant_module_quantizer.py#L302-L315)). It centers and scales the remaining values before looking up the nearest codebook entries.

[kvquant_lib/kvquant/simquant_module_quantizer.py, L332–L337](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/kvquant/simquant_module_quantizer.py#L332-L337)

```python
    inp_scaled = inp / rangeval

    # round to nearest LUT entry
    lut_cuda = torch.tensor(lut[0]).to(inp_scaled.device)
    Q = round_to_nearest_pole_sim(inp_scaled.flatten(), lut_cuda)
    qinp_out = Q.reshape(inp.shape).float().to(inp_scaled.device)
```

After multiplying by the half-range, the routine restores the saved outliers, adds the midpoint and replaces nonfinite values with zero ([kvquant_lib/kvquant/simquant_module_quantizer.py, L345–L361](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/kvquant/simquant_module_quantizer.py#L345-L361)). The projection returns a dense tensor.

[kvquant_lib/kvquant/simquant_module_quantizer.py, L787–L790](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/kvquant_lib/kvquant/simquant_module_quantizer.py#L787-L790)

```python
        y = y.reshape(out_shape)

        y = y.half()
        return y
```

The patched forward projects Q, K and V, rotates Q and K, then invokes the cache ([lrqk_attention.py, L2210–L2228](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L2210-L2228)).

[lrqk_attention.py, L2232–L2234](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L2232-L2234)

```python
        key_states, value_states = past_key_values.update(
            query_states, key_states, value_states, self.layer_idx,
            attention_mask=attention_mask)
```

Thus the quantizer sees pre-rotation keys, while the selector fits rotated, already reconstructed keys. Quantization of K can change both the selected indices and attention within them. Quantization of V changes the contents read from those indices. The shown path simulates low-bit values. It does not pass packed four-bit indices into the cache.

## Prefill builds a ranking model

[§3.1, Eq. 1 and §3.2, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=4) distinguish the rank bound on QKᵀ from the tendency to attend to recent positions. [§4.1 and §4.2, Eq. 2, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=5) turn those observations into two cache regions and a joint fit. For one head with L positions and width d, the L × r factors A_Q and A_K should reproduce QKᵀ through A_Q A_Kᵀ. Two r × d matrices B_Q and B_K also reconstruct Q and K individually. Those reconstruction terms let later tokens enter the same coordinate system.

Initially the cache returns the full prompt for attention. A prompt below the active-token count goes into a temporary buffer until enough rows have accumulated ([lrqk_attention.py, L1946–L1982](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1946-L1982), [lrqk_attention.py, L1983–L2010](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1983-L2010)). For a long prompt, prefill repeats grouped keys across query heads, allocates GPU working tensors in the query dtype and fits the factors ([lrqk_attention.py, L1415–L1444](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1415-L1444)). Each query head can therefore select its own rows even when several share a key head. The default initialization draws Gaussian factors ([lrqk_attention.py, L146–L153](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L146-L153), [lrqk_attention.py, L1786–L1832](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1786-L1832)). The unit-weight solver casts to float32 internally and casts the results back ([lrqk_attention.py, L773–L801](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L773-L801)).

[Equations 3–6 and Algorithm 1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=6) reduce the fit to alternating least squares. The reconstruction maps use two rank-sized Gram matrices.

[lrqk_attention.py, L364–L371](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L364-L371)

```python
        AQTAQ = torch.matmul(A_Q.transpose(-1, -2), A_Q)
        AKTAK = torch.matmul(A_K.transpose(-1, -2), A_K)

        # (bsz, num_heads, r, hidden_size)
        B_Q = torch.linalg.solve_ex(
            AQTAQ, torch.matmul(A_Q.transpose(-1, -2), Q))[0]
        B_K = torch.linalg.solve_ex(
            AKTAK, torch.matmul(A_K.transpose(-1, -2), K))[0]
```

The order within one iteration differs from the printed algorithm. The code updates A_Q first, using the old A_K. The product KᵀA_K has shape d × r, so the query update avoids building the L × L target.

[lrqk_attention.py, L374–L382](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L374-L382)

```python
        BQBQT = torch.matmul(B_Q, B_Q.transpose(-1, -2))
        RHS_Q = torch.matmul(K.transpose(-1, -2), A_K) + B_Q.transpose(-1, -2)
        new_A_Q = torch.matmul(
            Q,
            torch.linalg.solve_ex(
                AKTAK + BQBQT,
                RHS_Q,
                left=False,
            )[0],
```

The key update immediately uses the new query factor.

[lrqk_attention.py, L386–L389](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L386-L389)

```python
        AQTAQ = torch.matmul(new_A_Q.transpose(-1, -2), new_A_Q)
        BKBKT = torch.matmul(B_K, B_K.transpose(-1, -2))
        RHS_K = torch.matmul(Q.transpose(-1, -2), new_A_Q) + B_K.transpose(-1, -2)
        new_A_K = torch.matmul(
```

Algorithm 1 gives the key update first. With a small iteration limit these orderings can end at different factors. The implementation tests the larger of the two mean squared factor changes against the tolerance and solves for both B matrices once more after exiting ([lrqk_attention.py, L399–L424](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L399-L424)). The solves take the first return value of `solve_ex` without checking its status here.

For a prompt longer than the GPU capacity, the host receives the full projected K and V, while the last query factor scores the historical prefix.

[lrqk_attention.py, L1470–L1475](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1470-L1475)

```python
            self.KVcpu.append(key_states, value_states)

            hit_indices = self.compute_hit_indices(
                query_states=A_Q[:, :, -1:, :],
                key_states=A_K[:, :, 0:seq_len - self.num_lite_tokens, :],
            )
```

The cache gathers the chosen rows and places the unconditionally retained suffix beside them ([lrqk_attention.py, L1478–L1505](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1478-L1505)). The host store concatenates K and V along their feature dimension ([lrqk_attention.py, L1089–L1095](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1089-L1095), [lrqk_attention.py, L960–L964](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L960-L964)). At rank 32, a position still consumes 32 proxy coordinates per query head in addition to the host copy. The GPU working set holds 2,048 selected rows plus 64 recent rows per query head. A sequence that still fits takes the simpler branch at [lrqk_attention.py, L1445–L1467](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1445-L1467).

## One new token changes the basis and the working set

[§4.3, Eqs. 7–9, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=7) fit new coordinates q̂ and k̂ using individual reconstruction, the current pair’s dot product and agreement with scores on a small resident set. The implementation inserts the incoming K and V into a circular recent region first, flushing one complete turn to the host ([lrqk_attention.py, L1186–L1197](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1186-L1197), [lrqk_attention.py, L1520–L1527](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1520-L1527)). For a full working set the solver receives the selected plus recent coordinates and the resident full-width keys.

[lrqk_attention.py, L1549–L1555](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1549-L1555)

```python
            B_Q, B_K, hat_q_t, hat_k_t = cast_lrqk_decode(
                B_Q=self.B_Q,
                A_K=self._get_A_K_hitted_with_lite(),
                B_K=self.B_K,
                K__=self.Kgpu,
                q=query_states,
                k=rep_key_states,
```

There is a subtle ordering consequence. The helper reads the updated recent indices from the backing allocation ([lrqk_attention.py, L1157–L1172](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1157-L1172), [lrqk_attention.py, L953–L957](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L953-L957)). The new k̂ is appended only after the solve ([lrqk_attention.py, L1560–L1561](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1560-L1561), [lrqk_attention.py, L1231–L1234](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1231-L1234)). With spare zero-initialized capacity ([lrqk_attention.py, L879–L890](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L879-L890), [lrqk_attention.py, L909–L918](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L909-L918)), the new key therefore has a zero coordinate row in this resident term. The current pair still contributes separately through qkᵀ.

The unit-weight branch first solves a key reconstruction problem and forms the resident cross-products ([lrqk_attention.py, L819–L840](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L819-L840), [lrqk_attention.py, L556–L570](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L556-L570)). Each query solve adds the current key’s outer product to the Gram matrix.

[lrqk_attention.py, L575–L580](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L575-L580)

```python
        hat_ktTkt = torch.matmul(hat_k_t.transpose(-1, -2), hat_k_t)
        hat_q_t = torch.linalg.solve_ex(
            BQBQT_AKTAK + hat_ktTkt,
            qtBQT_qtKTAK + torch.matmul(qtktT, hat_k_t),
            left=False,
        )[0]  # type: torch.Tensor
```

It then solves for the next k̂ and checks the mean squared change in k̂ alone ([lrqk_attention.py, L594–L610](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L594-L610)). [Equations 10–12, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=7) update the two reconstruction maps by one gradient step each. The implementation uses the squared gradient norm divided by the squared norm after multiplication by the new coordinate, with a denominator guard of 10⁻⁶ ([lrqk_attention.py, L613–L629](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L613-L629), [lrqk_attention.py, L652–L666](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L652-L666)). Old key coordinates stay fixed.

[Algorithm 2, p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/36db9d16a9f80ede9e69d5d174cfd6ea-Paper-Conference.pdf#page=8) retrieves historical rows by the new proxy scores. The code uses a prefix length derived from the next circular slot.

[lrqk_attention.py, L1563–L1570](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1563-L1570)

```python
        hit_indices = self.compute_hit_indices(
            query_states=hat_q_t,
            key_states=self.A_K.narrow(
                self.dim,
                0,
                self.lite_indices[self.lite_len] - 1,
            )
        )
```

For a long prompt of length L and 64 recent rows, the first decode overwrites slot zero and advances the pointer to slot one, whose index is L − 63. The prefix length becomes L − 64. The just-displaced position L − 64 is still outside the candidate interval on this step. The score routine takes top-k and orders the resulting indices ([lrqk_attention.py, L1250–L1274](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1250-L1274)).

Retaining a hit in its current slot saves a host transfer. Finding the misses has its own cost.

[lrqk_attention.py, L1306–L1311](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1306-L1311)

```python
        now_expanded = now_indices.view(bsz, num_heads, -1, 1)
        new_expanded = new_indices.view(bsz, num_heads, 1, -1)
        match_indices = (now_expanded == new_expanded)  # (N, M)

        now_in_new = ~match_indices.any(dim=3)  # (N, M)
        new_in_now = ~match_indices.any(dim=2)  # (N, M)
```

Broadcasting compares every old index with every new index, or 4,194,304 Boolean entries per head at k = 2,048. The code fills only vacated slots with new IDs, reshapes the mask by KV head and group, and requests the corresponding host rows ([lrqk_attention.py, L1313–L1316](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1313-L1316), [lrqk_attention.py, L1572–L1589](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1572-L1589)). The CPU helper counts masked rows and allocates a compact result ([cpp_kernel/take_along_dim_grouped.cpp, L40–L67](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/cpp_kernel/take_along_dim_grouped.cpp#L40-L67), [cpp_kernel/take_along_dim_grouped.cpp, L79–L103](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/cpp_kernel/take_along_dim_grouped.cpp#L79-L103)). The device then separates the two halves.

[lrqk_attention.py, L1604–L1609](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L1604-L1609)

```python
        if out.numel() > 0:
            _out_k = out.narrow(1, 0, hidden_size)
            _out_v = out.narrow(1, hidden_size, hidden_size)

            dstK[dst_mask] = _out_k
            dstV[dst_mask] = _out_v
```

Finally, the patched attention transposes the returned full-width rows and calls the causal attention kernel before the output projection ([lrqk_attention.py, L2269–L2284](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L2269-L2284), [lrqk_attention.py, L2299–L2306](https://github.com/tenghuilee/LRQK/blob/caf16293db2e4423a84ab2e895bacf64479f1eb7/lrqk_attention.py#L2299-L2306)). The proxy score has finished its job by this point. Attention normalizes over the retained rows using their reconstructed keys and reads their reconstructed values. The source establishes the selection and simulation order. It leaves packed-cache storage, actual transfers and numerical agreement with the appendix run unverified.
