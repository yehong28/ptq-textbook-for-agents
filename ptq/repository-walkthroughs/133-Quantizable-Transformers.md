# Quantizable Transformers | How can an attention head make a small update?

**Yelysei Bondarenko, Markus Nagel and Tijmen Blankevoort.** *Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing*, NeurIPS 2023. [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf) · [Pinned source](https://github.com/qualcomm-ai-research/outlier-free-transformers/tree/1e59744972da808a90d9996027bfc274689594b8)

The authors give BERT two ways to suppress an update. One zeros individual attention probabilities before the value product. The other scales a whole head's result for a particular token. The distinction persists through checkpoint loading and post-training quantization. The first requires rebuilding the right function. The second also requires recovering a learned network.

**Source boundary.** The checkout is `ptq/codebases/git-clones/Qualcomm-AI-research/outlier-free-transformers/HEAD` at commit `1e59744972da808a90d9996027bfc274689594b8`. The trace follows the two BERT-base pretraining scripts and the masked language model validator linked at [README.md, L95–L113](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/README.md#L95-L113). It compares them with the BERT rows of Tables 1 and 2 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=7), [p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=9)).

## 1. Put the change inside pretraining

**Main body.** Section 3 and Figures 2–4 ([p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=4), [p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=5)) motivate a hypothesis. A head that wants a small update can concentrate attention on a token whose value is small. Driving ordinary softmax toward that allocation can reward extreme scores. Equations (4) and (5) provide alternatives. Neither requires identifying a special token during inference.

The two scripts specify the BERT-base-uncased configuration and tokenizer, seed 1000, sequence length 128, masking probability 0.15, batch size 256, 10,000 warmup steps and one million optimization steps ([scripts/bert_base_clipped_softmax.sh, L2–L27](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/scripts/bert_base_clipped_softmax.sh#L2-L27), [scripts/bert_base_gated_attention.sh, L2–L27](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/scripts/bert_base_gated_attention.sh#L2-L27)). These agree with the BERT setup in Section 5 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=6)) and Appendix C.1 ([p. 20](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=20), [p. 21](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=21)). Each script writes to `output`, so the two checkpoints need distinct destinations when retained together.

[run_mlm.py, L166–L178](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L166-L178) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
    else:
        logger.info("Training new model from scratch")
        model = AutoModelForMaskedLM.from_config(config)

    # >> replace Self-attention module with ours
    # NOTE: currently assumes BERT
    for layer_idx in range(len(model.bert.encoder.layer)):
        old_self = model.bert.encoder.layer[layer_idx].attention.self
        new_self = BertSelfAttentionWithExtras(
            config,
            softmax_fn=SOFTMAX_MAPPING[args.attn_softmax],
            alpha=args.alpha,
            max_seq_length=args.max_seq_length,
```

The configuration comes from [run_mlm.py, L109–L124](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L109-L124). Neither script passes a pretrained model path. All encoder layers receive newly built self-attention modules. The optional copy from an existing module is conditional on such a path ([run_mlm.py, L179–L191](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L179-L191)).

The code concatenates the tokenized BookCorpus and English Wiki40B training sets, shuffles the examples and applies dynamic masking in the collator ([run_mlm.py, L261–L268](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L261-L268), [run_mlm.py, L370–L404](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L370-L404)). AdamW receives the model parameters, including any newly registered gate networks. The loss is the masked language model loss, with backward, gradient clipping and a learning-rate schedule ([run_mlm.py, L406–L435](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L406-L435), [run_mlm.py, L536–L566](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L536-L566)). The model and tokenizer are saved at [run_mlm.py, L710–L721](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/run_mlm.py#L710-L721). Quantization enters in the separate validator.

## 2. Resolve the clipping threshold

**Main body.** In Section 4.1, Eqs. (3)–(4) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=5)), the authors stretch each probability by the interval width `ζ − γ`, add `γ` and clamp to [0, 1]. The implementation calls the upper endpoint `eta`.

[scripts/bert_base_clipped_softmax.sh, L28–L29](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/scripts/bert_base_clipped_softmax.sh#L28-L29) · commit `1e59744972da808a90d9996027bfc274689594b8`

```bash
--attn_softmax "clipped(-.025:1)" \
--output_dir output
```

[transformers_language/models/softmax.py, L40–L42](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/softmax.py#L40-L42) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
    "clipped(-.02:1)": partial(clipped_softmax, gamma=-0.02, eta=1.0),
    "clipped(-.025:1)": partial(clipped_softmax, gamma=-0.025, eta=1.0),
    "clipped(-.03:1)": partial(clipped_softmax, gamma=-0.03, eta=1.0),
```

[transformers_language/models/softmax.py, L8–L11](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/softmax.py#L8-L11) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
def clipped_softmax(data, dim=1, eta=1.1, gamma=-0.1, **kw):
    sm_out = torch.nn.functional.softmax(data, dim=dim, **kw)
    stretched_out = sm_out * (eta - gamma) + gamma
    return torch.clip(stretched_out, 0, 1)
```

The selected pair gives `clip(1.025p − 0.025, 0, 1)`. A probability at or below 1/41 becomes zero. A uniform row over 128 keys therefore vanishes in its entirety. The forward path scales scores, adds the mask, calls this function, applies dropout and multiplies by values ([transformers_language/models/bert_attention.py, L265–L292](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/bert_attention.py#L265-L292)). No division by the new row sum follows clipping. An all-zero head output can still be followed by an output-projection bias and the residual branch.

Table 1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=7)) highlights `γ = −0.03`. The script chooses the adjacent `−0.025` entry in the mapping. For length 128 that corresponds to `α = 3.2` under Section 5.2's `γ = −α/T` convention ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=8)). The explicit `--alpha` option, when supplied, takes precedence and uses the configured maximum sequence length ([transformers_language/models/bert_attention.py, L83–L94](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/bert_attention.py#L83-L94)). A fixed mapping entry keeps its threshold even when input length changes.

## 3. Resolve the per-token gate

**Main body.** Section 4.2, Eqs. (5)–(7) and Figure 5 ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=6)) assign each head its own predictor and share it over positions. The lightweight parameter estimate there assumes a linear projection. The released BERT script chooses a different member of the family.

[scripts/bert_base_gated_attention.sh, L28–L30](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/scripts/bert_base_gated_attention.sh#L28-L30) · commit `1e59744972da808a90d9996027bfc274689594b8`

```bash
--attn_gate_type conditional_per_token \
--attn_gate_mlp \
--output_dir output
```

[transformers_language/models/bert_attention.py, L131–L141](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/bert_attention.py#L131-L141) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
            else:  # separate predictors for each head
                module_list = []
                for _ in range(self.num_attention_heads):
                    if self.attn_gate_mlp:
                        fc = nn.Sequential(
                            nn.Linear(
                                self.attention_head_size, self.attention_head_size // 4, bias=True
                            ),
                            nn.ReLU(),
                            nn.Linear(self.attention_head_size // 4, 1, bias=True),
                        )
```

For a 64-feature head, the MLP has 64 input features, 16 hidden units and one output. Including biases gives `64×16 + 16 + 16 + 1 = 1,057` parameters per head, compared with 65 for the linear predictor. The bias initialization experiment in Section 5.3 ([p. 8](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=8)) concerns the linear branch. Although the parser defaults to `attn_gate_init=0.5` ([transformers_language/args.py, L351–L361](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/args.py#L351-L361)), the explicit logit-bias initialization occurs only under the single-linear-layer branch ([transformers_language/models/bert_attention.py, L142–L162](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/bert_attention.py#L142-L162)).

The gate reads slices of the original hidden states, independent of the value projection ([transformers_language/models/bert_attention.py, L301–L314](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/bert_attention.py#L301-L314)). The per-token variant skips the pooling branch below.

[transformers_language/models/bert_attention.py, L316–L327](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/bert_attention.py#L316-L327) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
                alpha = []
                for head_idx in range(self.num_attention_heads):
                    x_head = x[:, head_idx, ...]  # (B, T, d_head)
                    fc_head = self.alpha[head_idx]
                    alpha_head = fc_head(x_head)  # (B, T, 1)
                    if self.attn_gate_type == AttentionGateType.conditional_per_head:
                        alpha_head = self.pooling_fn(alpha_head)  # (B, 1, 1)
                    alpha.append(alpha_head)
                alpha = torch.stack(alpha, dim=1)  # (B, H, *, 1)
                gate = self.gate_fn(alpha)

            context_layer *= gate * self.gate_scaling_factor
```

Sigmoid yields one scalar for every batch, head and token. The scalar broadcasts over that head's value features after the attention product. The scaling factor is one for scratch training ([transformers_language/models/bert_attention.py, L108–L117](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/bert_attention.py#L108-L117)). The module still computes the query-key and probability-value products. Suppressing an update does not by itself save either matrix multiplication.

## 4. Rebuild the trained function on reload

The README asks for the pretraining attention arguments to be repeated ([README.md, L111–L113](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/README.md#L111-L113)). The generic floating and quantized examples supply only a checkpoint placeholder and evaluation settings ([README.md, L118–L129](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/README.md#L118-L129), [README.md, L145–L158](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/README.md#L145-L158)). Omitting the architecture arguments selects vanilla softmax and no gate ([transformers_language/args.py, L331–L350](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/args.py#L331-L350)).

The validator loads the ordinary BERT checkpoint, replaces the intermediate activation with a GELU module, rebuilds the attention variant and copies matching self-attention tensors ([validate_mlm.py, L148–L183](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L148-L183)). A clipped model needs the same clipping settings. A gated model has extra parameters outside the stock attention layout.

[validate_mlm.py, L186–L192](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L186-L192) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
    if args.attn_gate_type != "none":
        state_dict = torch.load(str(Path(args.model_name_or_path) / "pytorch_model.bin"))
        new_state_dict = {}
        for name, val in state_dict.items():
            if "alpha" in name:
                new_state_dict[name] = val
        model.load_state_dict(new_state_dict, strict=False)
```

Here `alpha` names the learned gate modules. This second load expects a local `pytorch_model.bin` and a compatible gate architecture. A directory containing only safetensors cannot satisfy that explicit file read. Non-strict loading also makes missing or unexpected keys worth checking independently.

## 5. Locate the calibration data

**Main body.** Section 5 and footnote 8 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=7)) describe static affine W8A8 with different random training subsets for repeated PTQ. Appendix C.4 ([p. 21](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=21)) gives 16 batches and running min/max with momentum 0.9. The README requests 16 batches and seed 2000 ([README.md, L145–L154](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/README.md#L145-L154)). The BERT validator's actual data source is especially consequential.

[validate_mlm.py, L381–L391](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L381-L391) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm_probability=args.mlm_probability
    )

    # DataLoaders creation:
    eval_dataloader = DataLoader(
        eval_dataset,
        collate_fn=data_collator,
        batch_size=args.per_device_eval_batch_size,
        num_workers=args.preprocessing_num_workers,
    )
```

The dataset assignment selects `tokenized_datasets["validation"]` ([validate_mlm.py, L361–L371](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L361-L371)). The uncached BookCorpus plus Wiki40B branch assigns English Wiki40B validation to that key ([validate_mlm.py, L261–L283](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L261-L283)). The alternative is a pre-tokenized validation cache ([validate_mlm.py, L211–L231](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L211-L231)).

[validate_mlm.py, L460–L470](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L460-L470) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
        logger.info("** Estimate quantization ranges on training data **")
        pass_data_for_range_estimation(
            loader=eval_dataloader,
            model=model,
            act_quant=click_config.quant.act_quant,
            max_num_batches=click_config.act_quant.num_batches,
        )
        model.fix_ranges()
        model.set_quant_state(
            weight_quant=click_config.quant.weight_quant, act_quant=click_config.quant.act_quant
        )
```

Despite the log message, the function receives the evaluation loader. It runs the model in evaluation mode without gradients and breaks after the specified batch limit ([transformers_language/utils.py, L46–L67](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/utils.py#L46-L67)). With one process, full batches of 32 and enough examples, this uses the first 512 validation sequences. The loader specifies no shuffle. The later evaluation iterates that loader from the start ([validate_mlm.py, L482–L490](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L482-L490)). The collator can draw fresh masks, so the underlying text overlaps even when masked inputs differ. This path does not demonstrate calibration on a disjoint training sample.

[quantization/range_estimators.py, L96–L107](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/quantization/range_estimators.py#L96-L107) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
        else:
            x_min = torch.min(x).detach()
            x_max = torch.max(x).detach()

        if self.current_xmin is None:
            self.current_xmin = x_min
            self.current_xmax = x_max
        else:
            self.current_xmin = (1 - self.momentum) * x_min + self.momentum * self.current_xmin
            self.current_xmax = (1 - self.momentum) * x_max + self.momentum * self.current_xmax

        return self.current_xmin, self.current_xmax
```

The running estimator uses momentum 0.9 ([quantization/range_estimators.py, L78–L84](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/quantization/range_estimators.py#L78-L84)). If called once per batch, the first batch still contributes `0.9^15 ≈ 20.6%` of each final endpoint. Fixing the range switches the manager out of estimation before evaluation ([quantization/quantization_manager.py, L73–L79](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/quantization/quantization_manager.py#L73-L79), [quantization/quantization_manager.py, L95–L106](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/quantization/quantization_manager.py#L95-L106)).

## 6. Audit the W8A8 boundary

The script uses the parser's eight-bit defaults, min/max weights and running activation ranges ([transformers_language/args.py, L375–L387](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/args.py#L375-L387), [validate_mlm.py, L400–L426](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L400-L426)). The quantization configuration selects tensor-wide symmetric weights and asymmetric activations ([transformers_language/quant_configs.py, L19–L34](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/quant_configs.py#L19-L34), [transformers_language/utils.py, L30–L43](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/utils.py#L30-L43)). The quantizer rounds and clamps codes, then returns reconstructed floating values ([quantization/quantizers/uniform_quantizers.py, L115–L118](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/quantization/quantizers/uniform_quantizers.py#L115-L118), [quantization/quantizers/uniform_quantizers.py, L142–L149](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/quantization/quantizers/uniform_quantizers.py#L142-L149)). This measures numerical effects with simulated quantization.

The validator constructs `QuantizedBertForMaskedLM` ([validate_mlm.py, L448–L454](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L448-L454)). Its encoder dispatches the modified self-attention to a dedicated class ([transformers_language/models/quantized_bert.py, L707–L716](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L707-L716), [transformers_language/models/quantized_bert.py, L634–L647](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L634-L647)). That class wraps query, key and value and keeps the selected softmax function ([transformers_language/models/quantized_bert.py, L238–L249](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L238-L249)).

[transformers_language/models/quantized_bert.py, L362–L375](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L362-L375) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_scores = self.attn_scores_act_quantizer(attention_scores)

        if attention_mask is not None:
            # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
            attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        # MN: uses our own SM function as specified in the config
        attention_probs = self.softmax_fn(attention_scores, dim=-1)

        # YB: for logging softmax output
        attention_probs = self.attn_probs_act_quantizer(attention_probs)
```

Scaling precedes score quantization. Adding the attention mask afterward keeps its large negative entries out of the score range. The clipped or ordinary probabilities encounter another grid before dropout and the value product ([transformers_language/models/quantized_bert.py, L379–L388](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L379-L388)). There are two material exceptions to a literal reading of the paper's all-but-final-linear description.

[transformers_language/models/quantized_bert.py, L258–L260](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L258-L260) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
        self.alpha = org_model.alpha  # do not quantize for now
        self.gate_fn = org_model.gate_fn
        self.pooling_fn = org_model.pooling_fn
```

The gate predictor retains its original parameters. Its multiplier acts on the value product before the heads are merged and the context is quantized ([transformers_language/models/quantized_bert.py, L397–L435](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L397-L435)). The two residual branches quantize the sums before LayerNorm ([transformers_language/models/quantized_bert.py, L566–L572](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L566-L572), [transformers_language/models/quantized_bert.py, L601–L607](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L601-L607)).

[transformers_language/models/quantized_bert.py, L862–L866](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L862-L866) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
        self.config = org_model.config

        self.bert = QuantizedBertModel(org_model=org_model.bert, **quant_params)
        # self.cls = QuantizedBertOnlyMLMHead(org_model.cls, **quant_params)
        self.cls = org_model.cls
```

The entire masked language modeling head is retained. The classes that could convert its transform and decoder ([transformers_language/models/quantized_bert.py, L821–L850](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L821-L850)) are bypassed. Prediction uses that original head and the loss ignores labels of `−100` ([transformers_language/models/quantized_bert.py, L908–L916](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/models/quantized_bert.py#L908-L916)).

## 7. Identify which outliers the validator measures

Section 5 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=7)) describes the activation statistics in terms of attention-layer outputs. Figure 4 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=5)) also identifies the preceding feed-forward branch as a source of outliers. The validator enables hooks ([validate_mlm.py, L61–L77](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L61-L77), [validate_mlm.py, L473–L479](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L473-L479)) and selects these tensors.

[validate_mlm.py, L493–L501](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L493-L501) · commit `1e59744972da808a90d9996027bfc274689594b8`

```python
        if EXTRA_METRICS:
            for j in range(num_layers):
                for name in (
                    f"bert.encoder.layer.{j}.output.dense",  # FFN output
                    f"bert.encoder.layer.{j}.output.LayerNorm",  # LN(FFN output + input)
                ):
                    x_inp, x_out = act_dict[name]

                    x = x_out
```

The names refer to the encoder layer's feed-forward output and its following LayerNorm. The validator flattens each example, averages its infinity norm by module, and separately measures the LayerNorm input. Kurtosis uses the two outputs for batch indices 0 through 256 inclusive ([validate_mlm.py, L504–L528](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L504-L528), [transformers_language/utils.py, L10–L16](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/transformers_language/utils.py#L10-L16)). The reported norm maxima compare per-module means within each category. Kurtosis averages over recorded names ([validate_mlm.py, L541–L557](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L541-L557)). These statistics cannot be read as direct measurements of the attention probability matrix.

Perplexity is the exponential of the mean gathered loss, written with the summary statistics to `all_results.json` ([validate_mlm.py, L488–L490](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L488-L490), [validate_mlm.py, L530–L539](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L530-L539), [validate_mlm.py, L565–L568](https://github.com/qualcomm-ai-research/outlier-free-transformers/blob/1e59744972da808a90d9996027bfc274689594b8/validate_mlm.py#L565-L568)). The README's two individual invocations do not perform the two training seeds, three PTQ repetitions and range selection described on [p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/edbcb7583fd8921dad78adecfe06a99b-Paper-Conference.pdf#page=7).

**Verification limits.** This static comparison covers BERT-base pretraining and masked language model validation. No downloaded code, checkpoints or benchmarks were run. The measured values in Tables 1 and 2, the provenance of the reported calibration samples, and the OPT and ViT experiments remain unverified.
