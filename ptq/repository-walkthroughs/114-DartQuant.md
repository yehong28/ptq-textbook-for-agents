# DartQuant | Which tokens train each rotation?

**Yuantian Shao, Yuanteng Chen, Peisong Wang, Jianlin Yu, Jing Lin, Yiwu Yao, Zhihui Wei and Jian Cheng.** *DartQuant: Efficient Rotational Distribution Calibration for LLM Quantization*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf) · [Archived text](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf) · [Pinned source](https://github.com/CAS-CLab/DartQuant/tree/afe54583f23162b7d231ca576642f25afb45968f)

DartQuant separates learning a rotation from reconstructing quantized weights. A single pass through the decoder records inputs to selected linears. Two small training programs then reuse those tensors without running the decoder. A fresh model receives the learned rotations and undergoes GPTQ. The distinction matters because each stage uses a different selection of calibration data.

**Source boundary.** The checkout is `ptq/codebases/git-clones/CAS-CLab/DartQuant/afe54583f23162b7d231ca576642f25afb45968f` at commit `afe54583f23162b7d231ca576642f25afb45968f`. This trace follows the CUDA calibration examples for Llama 2 7B, then instantiates the parameterized test script with four-bit weights, activations, keys and values. The NPU tree is a separate implementation ([README.md, L25–L33](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/README.md#L25-L33)).

## 1. Capture inputs after folding normalization

**Main body.** Figure 4 ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=5)) and Algorithm 1, lines 3–4 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=7)) separate activation collection from token sampling. Section 5 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=7)) specifies 128 sequences of 2,048 WikiText-2 tokens for learning rotations and for GPTQ. The collection example uses those dimensions ([calibrater/README.md, L18–L22](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/README.md#L18-L22)).

[calibrater/get_train_data.py, L283–L295](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/get_train_data.py#L283-L295) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
    args = parse_args()
    transformers.set_seed(args.seed)
    model = model_utils.get_model(args.model, args.hf_token)

    rotation_utils.fuse_layer_norms(model)
    dataloader = data_utils.get_loaders(
        args.calib_dataset,
        nsamples=args.nsamples,
        seed=args.seed,
        model=args.model,
        seqlen=args.seqlen,
        eval_mode=False
    )
```

The loader samples contiguous windows from the tokenized training split with a seeded random start ([fake_quant/data_utils.py, L17–L29](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/data_utils.py#L17-L29)). Before collecting anything, the code centers each embedding row, folds RMSNorm gains into the query, key, value, up, gate and output-head weights, and installs a normalization module without a learned gain ([fake_quant/rotation_utils.py, L49–L89](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L49-L89), [fake_quant/model_utils.py, L175–L188](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/model_utils.py#L175-L188)). Thus the recorded inputs already reflect preprocessing. Subtracting an embedding row's mean is an additional change to the residual stream. Ordinary RMS normalization does not subtract that mean.

The collector disables the cache, intercepts the first block's inputs and replays each block on the stored sequences ([calibrater/get_train_data.py, L46–L96](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/get_train_data.py#L46-L96), [calibrater/get_train_data.py, L122–L171](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/get_train_data.py#L122-L171)). Input hooks collect query, up and attention-output projection inputs. The down projection has a registered hook too, but the active collection branches omit it.

[calibrater/get_train_data.py, L174–L182](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/get_train_data.py#L174-L182) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
        del q_proj_inp['idx'], up_proj_inp['idx']
        for k, v in q_proj_inp.items():
            torch.save(q_proj_inp[k], os.path.join(
                save_path['r1'], f'sample_{k}_layer_{idx}_self_attn_q_proj.pt'))
            torch.save(up_proj_inp[k], os.path.join(
                save_path['r1'], f'sample_{k}_layer_{idx}_mlp_up_proj.pt'))

        o_proj_inp = [o_proj_inp[i] for i in range(128)]  # [128, 1, 2048, 4096]
        o_proj_inp = torch.cat(o_proj_inp, dim=0)  # [128, 2048, 4096]
```

Each query or up file represents one sequence at one site in one layer. The output-projection inputs become a single per-layer tensor ([calibrater/get_train_data.py, L186–L187](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/get_train_data.py#L186-L187)). That concatenation explicitly indexes 128 entries. A smaller `--nsamples` leaves the collector looking for missing entries, while a larger value still contributes only the first 128 to this tensor.

## 2. Resolve the sample count actually seen by the shared rotation

**Main body.** The token-sampling line in Algorithm 1 leaves the selection rule open. Two implementation details determine how much of the 128-sequence capture reaches $R_1$.

[calibrater/dataloader.py, L24–L29](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/dataloader.py#L24-L29) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
        file_list = [
            f for f in os.listdir(self.data_dir)
            if f.endswith('.pt') and re.match(r'sample_(\d{1,2})_', f) and 0 <= int(re.match(r'sample_(\d{1,2})_', f).group(1)) <= nsamples - 1
        ]
        file_list.sort()
        return file_list
```

The pattern requires an underscore after one or two digits. It accepts indices 0–99 and excludes 100–127 even though the requested sample count is 128. The remaining filenames are sorted as text. The default subset fraction is 0.1 ([calibrater/r1_base_qr.py, L147–L152](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L147-L152)).

[calibrater/r1_base_qr.py, L80–L90](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L80-L90) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
    num_samples = int(len(dataset) * args.train_subset_size)
    R1.train()
    print("---> start training R1 ")
    for epoch in range(args.ep):
        loss_log = []
        # 创建 RandomSampler，每次从数据集中随机选择一部分样本
        indices = np.random.choice(len(dataset), size=num_samples, replace=False)
        sampler = RandomSampler(indices)
        dataloader = DataLoader(dataset,        # 创建数据加载器
                                sampler=sampler,
                                batch_size=args.bsz,
```

`RandomSampler(indices)` samples positions from zero through `len(indices) - 1`. The loader indexes the original dataset with those positions, and the dataset looks up the corresponding filename directly ([calibrater/dataloader.py, L37–L54](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/dataloader.py#L37-L54)). The actual values drawn by NumPy never determine which files are loaded.

For a clean 32-layer capture this yields $100\times32\times2=6400$ eligible files and 640 positions per epoch. Since each sequence supplies 64 files, the same ten sequence IDs recur every epoch in shuffled file order. Under the given names those IDs are 0 and 10 through 18. At batch size 64 this means ten updates per epoch, each on all token rows in 64 files. The count applies to this example and directory layout.

## 3. Differentiate the Whip loss through QR

**Main body.** Equation (1) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=5)) counts threshold exceedances. Equations (2)–(3) ([p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=5), [p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=6)) motivate redistributing mass away from the center of a Laplace distribution. The actual objective in Eq. (4) ([p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=6)) is $\sum_i\exp(-|x_i|)$. For nonzero coordinates its derivative has magnitude $\exp(-|x_i|)$, so small magnitudes receive the strongest push. Orthogonality keeps total squared norm fixed.

[calibrater/r1_base_qr.py, L38–L41](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L38-L41) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
    def forward(self, x):
        self.rotate, _ = torch.linalg.qr(self.matrix, mode='complete')
        o_x = torch.matmul(x, self.rotate)
        return o_x
```

The learned parameter is the square latent matrix $Z$. Each forward pass extracts its orthogonal factor and right-multiplies token rows by it. The default initialization overrides the constructor's identity with a randomly signed Hadamard matrix ([calibrater/r1_base_qr.py, L32–L36](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L32-L36), [calibrater/r1_base_qr.py, L46–L58](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L46-L58), [fake_quant/rotation_utils.py, L112–L118](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L112-L118), [fake_quant/hadamard_utils.py, L85–L90](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/hadamard_utils.py#L85-L90)).

[calibrater/r1_base_qr.py, L96–L106](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L96-L106) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
        for batch_idx, batch_samples in enumerate(dataloader):
            batch_samples = batch_samples.to(device).float().reshape(-1, args.hidden_size)
            outputs = R1(batch_samples)
            loss = torch.sum(torch.exp((-outputs.abs())),
                             dim=-1, keepdim=True).mean() / args.accumulation_steps
            loss.backward()

            # 如果达到指定的累计步数，更新梯度并清零
            if (batch_idx + 1) % args.accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
```

The loss sums channels, averages token rows and divides by the accumulation count. It uses neither a threshold nor a quantizer in the gradient path. The $R_1$ command specifies ten epochs, batch size 64 and learning rate 0.0015. The parser supplies SGD, momentum 0.9, one accumulation step and no cosine schedule ([calibrater/README.md, L35–L39](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/README.md#L35-L39), [calibrater/r1_base_qr.py, L147–L172](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L147-L172)). Section 5.2 ([p. 9](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=9)) compares objectives and optimizers. This command selects one of those combinations.

## 4. Fit output-projection rotations independently by layer

**Main body.** Section 5.1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=7)) identifies $R_1$ and $R_2$ as learned, foldable rotations. Whereas $R_1$ pools files from many layers, the $R_2$ loop constructs a new learner for each layer's attention output ([calibrater/r2_base_qr.py, L228–L254](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L228-L254)). The dataset takes the requested sequence prefix and permutes both the sample and token axes ([calibrater/dataloader.py, L57–L76](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/dataloader.py#L57-L76)).

[calibrater/r2_base_qr.py, L53–L61](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L53-L61) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
        x = x.reshape(-1, self.head_num, self.head_dim)  # 分头分块
        x = x.transpose(0, 1)
        self.rotate, _ = torch.linalg.qr(self.matrix)
        rotate_exp = self.rotate[:, None, :, :].expand(
            self.kv_head, self.head_num // self.kv_head,
            self.head_dim, self.head_dim)
        rotate_exp = rotate_exp.reshape(self.head_num, self.head_dim,
                                        self.head_dim)
        r_x = torch.matmul(x, rotate_exp)
```

There is one square matrix per KV head. The learner repeats it across the associated query heads when grouped-query attention expands the values. Each layer initializes its heads with copies of the same signed Hadamard, then uses independently trainable parameters ([calibrater/r2_base_qr.py, L42–L48](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L42-L48), [calibrater/r2_base_qr.py, L68–L89](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L68-L89)).

[calibrater/r2_base_qr.py, L120–L130](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L120-L130) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
        for batch_idx, batch_samples in enumerate(dataloader):
            batch_samples = batch_samples.to(device).float()
            outputs = R2(batch_samples)
            loss = torch.sum(torch.exp((-outputs.abs())),
                             dim=-1, keepdim=True).mean() / args.accumulation_steps
            loss.backward()

            # 如果达到指定的累计步数，更新梯度并清零
            if (batch_idx + 1) % args.accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
```

The README overrides batch size to 64 and epochs to ten at a learning rate of 0.001 ([calibrater/README.md, L41–L53](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/README.md#L41-L53)). With 128 sequences and the default two accumulation steps, this yields one optimizer step per epoch. The bare parser defaults to batch size 128 and two accumulation steps ([calibrater/r2_base_qr.py, L176–L188](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L176-L188)). In that case the single batch per epoch never satisfies the update condition because `batch_idx` restarts at zero.

Both trainers return the orthogonal matrix cached during the last forward pass ([calibrater/r1_base_qr.py, L133–L135](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L133-L135), [calibrater/r2_base_qr.py, L150–L154](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L150-L154)). If an update occurs on that batch, its change to $Z$ is absent from the saved rotation. The files contain the shared `R1` and layer-qualified `model.layers.{i}.self_attn.R2` entries respectively ([calibrater/r1_base_qr.py, L219–L224](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r1_base_qr.py#L219-L224), [calibrater/r2_base_qr.py, L254–L260](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/calibrater/r2_base_qr.py#L254-L260)).

## 5. Fold the learned matrices into a fresh model

**Main body.** Section 5.1 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=7), [p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=8)) distinguishes the offline pair from the online Hadamard transforms $R_3$ and $R_4$. The test script accepts the $R_2$ path before the $R_1$ path ([fake_quant/README.md, L42–L46](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/README.md#L42-L46), [fake_quant/Script/dart_gptq_wxaykvz_test.sh, L4–L16](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_test.sh#L4-L16)).

[fake_quant/Script/dart_gptq_wxaykvz_test.sh, L24–L34](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_test.sh#L24-L34) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```bash
    --fuse_norm \
    --use_r1 \
    --r1_path ${R1_PATH} \
    --use_r2 offline \
    --r2_path ${R2_PATH} \
    --use_r3 \
    --use_r4 \
    --w_groupsize 128 \
    --w_clip \
    --a_asym \
    --a_clip_ratio 0.9 \
```

The driver resolves file paths, loads a fresh Llama, repeats the normalization fold and rotates the model before adding activation wrappers ([fake_quant/main_for_test.py, L16–L54](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/main_for_test.py#L16-L54)). With hidden states represented as rows, the residual basis becomes $xQ$. Embedding, head, query, key, value, gate and up weights receive right multiplication by $Q$. Attention-output and down weights receive $Q^\top$ on the left ([fake_quant/rotation_utils.py, L121–L166](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L121-L166), [fake_quant/rotation_utils.py, L175–L197](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L175-L197), [fake_quant/rotation_utils.py, L232–L237](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L232-L237)).

[fake_quant/rotation_utils.py, L333–L340](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L333-L340) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
    for idx, layer in enumerate(tqdm.tqdm(layers, unit="layer", desc="Rotating")):
        rotate_attention_inputs(layers[idx], Q, model_type)
        rotate_attention_output(layers[idx], Q, model_type)
        rotate_mlp_input(layers[idx], Q, model_type, idx, smooth_scale)
        rotate_mlp_output(layers[idx], Q, model_type, args.use_r4, idx, smooth_scale)
        if args.use_r2 != 'none':
            rotate_ov_proj(layers[idx], model_type, head_dim, kv_head, idx, args.use_r2,
                           args.rotate_mode, args.r2_path, smooth_scale)
```

For $R_2$ the code fetches each layer's learned matrix and calls the same helper with opposite output flags ([fake_quant/rotation_utils.py, L255–L267](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L255-L267)). On the value side it right-multiplies transposed head blocks. On the output side it expands the rotation over query heads and right-multiplies the corresponding input columns ([fake_quant/rotation_utils.py, L283–L307](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L283-L307)). With unrounded tensors the intervening attention sum commutes with the shared head rotation, and the two factors cancel at the output projection.

## 6. Recollect GPTQ statistics in the transformed basis

**Main body.** Section 5 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=7)) specifies GPTQ reconstruction. The driver loads another set of calibration windows from the training split, using the default WikiText-2, 128 samples and the model's 2,048-token length ([fake_quant/main_for_test.py, L81–L93](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/main_for_test.py#L81-L93), [fake_quant/args_config_gen.py, L59–L79](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/args_config_gen.py#L59-L79), [fake_quant/model_utils.py, L42–L51](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/model_utils.py#L42-L51)). It collects fresh projection inputs after the weight folds and the online down-input transform have been installed. Activation and KV rounding are configured later.

[fake_quant/gptq_utils.py, L194–L199](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L194-L199) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
    sequential = [
        ['self_attn.k_proj.module', 'self_attn.v_proj.module', 'self_attn.q_proj.module'],
        ['self_attn.o_proj.module'],
        ['mlp.up_proj.module', 'mlp.gate_proj.module'],
        ['mlp.down_proj.module']
    ]
```

Each group receives a separate block replay and hooks on the underlying linears. Consequently the attention-output statistics already reflect reconstructed QKV weights, and the down-input statistics reflect reconstructed gate and up weights ([fake_quant/gptq_utils.py, L202–L241](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L202-L241)). The completed block runs once more before passing activations to its successor ([fake_quant/gptq_utils.py, L245–L255](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L245-L255)).

[fake_quant/gptq_utils.py, L74–L80](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L74-L80) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H
```

The Gram accumulator counts sequences and flattens their tokens ([fake_quant/gptq_utils.py, L25–L38](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L25-L38)). The script sets damping to 0.1 of the mean diagonal, ten times the parser default, and turns off weight fine-tuning ([fake_quant/Script/dart_gptq_wxaykvz_test.sh, L39–L46](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_test.sh#L39-L46)). Symmetric weight grids are fitted per output row every 128 columns. The clipping search tries 80 shrink factors and minimizes a sum of absolute errors raised to 2.4 ([fake_quant/gptq_utils.py, L92–L106](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L92-L106), [fake_quant/quant_utils.py, L304–L323](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L304-L323), [fake_quant/quant_utils.py, L341–L374](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L341-L374)).

[fake_quant/gptq_utils.py, L106–L117](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L106-L117) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
```

The inverse factor distributes each scaled error inside the current block and accumulates a matrix update for later columns. The decoded weights replace the parameter in its original dtype ([fake_quant/gptq_utils.py, L119–L125](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/gptq_utils.py#L119-L125)). These are ordinary floating-point linears carrying simulated four-bit weights.

## 7. Place rounding relative to each online transform

**Main body.** Section 5 ([p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/d40d7cbe7210f8a13ea0149eeae9c6de-Paper-Conference.pdf#page=7)) describes per-token asymmetric activations. In the script most linear inputs use one grid per full token with extrema multiplied by 0.9. The attention-output input instead uses one 128-feature grid per head for Llama 2 7B. The language-model head stays at 16-bit input precision ([fake_quant/main_for_test.py, L129–L168](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/main_for_test.py#L129-L168), [fake_quant/args_config_gen.py, L46–L56](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/args_config_gen.py#L46-L56)). The full-token branch includes zero in its extrema. The grouped branch takes group extrema directly ([fake_quant/quant_utils.py, L155–L174](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L155-L174), [fake_quant/quant_utils.py, L186–L212](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L186-L212)).

[fake_quant/rotation_utils.py, L381–L387](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L381-L387) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype
        if self.use_r3:
            q = hadamard_transform(q.float(), scale=1 / math.sqrt(q.shape[-1])).to(dtype)
            k = hadamard_transform(k.float(), scale=1 / math.sqrt(k.shape[-1])).to(dtype)
        (bsz, num_heads, seq_len, head_dim) = k.shape
```

The post-RoPE wrapper is installed through the low-bit key branch ([fake_quant/main_for_test.py, L170–L187](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/main_for_test.py#L170-L187)). Query and key receive the same normalized Hadamard, preserving the unrounded dot product. Only the key is then rounded by this wrapper, one head at a time ([fake_quant/rotation_utils.py, L389–L400](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L389-L400)). The value projection's **output** quantizer handles values separately. Both KV grids use group size 128 and default clipping ratio one ([fake_quant/Script/dart_gptq_wxaykvz_test.sh, L35–L43](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_test.sh#L35-L43), [fake_quant/args_config_gen.py, L98–L113](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/args_config_gen.py#L98-L113)).

[fake_quant/quant_utils.py, L255–L260](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L255-L260) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
        if self.online_full_had:

            if self.fp32_had:  # Full Hadamard in FP32
                x = hadamard_utils.matmul_hadU_cuda(x.float(), self.had_K, self.K).to(x_dtype)
            else:  # Full Hadamard in FP16
                x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)
```

The down projection already received its matching offline Hadamard on the weight input axis ([fake_quant/rotation_utils.py, L192–L194](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/rotation_utils.py#L192-L194)). Its wrapper transforms the gated activation first, applies input quantization, calls the linear and checks for any output quantizer ([fake_quant/quant_utils.py, L280–L290](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L280-L290)). Dynamic quantizers calculate the grid and return decoded values in the input dtype ([fake_quant/quant_utils.py, L20–L32](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L20-L32), [fake_quant/quant_utils.py, L109–L133](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/quant_utils.py#L109-L133)).

The test script requests WikiText-2, PTB and C4 perplexity plus nine harness tasks ([fake_quant/Script/dart_gptq_wxaykvz_test.sh, L48–L54](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_test.sh#L48-L54), [fake_quant/main_for_test.py, L194–L231](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/main_for_test.py#L194-L231)). Perplexity uses complete windows, disables cache use, shifts labels by one and excludes NaN window losses from the mean ([fake_quant/eval_utils.py, L176–L218](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/eval_utils.py#L176-L218)). This measures the simulated rounding path without demonstrating packed KV storage.

## 8. Identify what the save and reload scripts preserve

The test script sets an experiment name. The separate save script supplies a model directory placeholder, while the reload script takes a directory as its eighth argument ([fake_quant/Script/dart_gptq_wxaykvz_save.sh, L47–L49](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_save.sh#L47-L49), [fake_quant/Script/dart_gptq_wxaykvz_load.sh, L4–L17](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_load.sh#L4-L17), [fake_quant/Script/dart_gptq_wxaykvz_load.sh, L47–L50](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/Script/dart_gptq_wxaykvz_load.sh#L47-L50)). The driver writes the model state after GPTQ and before configuring the dynamic activation and KV grids ([fake_quant/main_for_test.py, L106–L129](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/main_for_test.py#L106-L129)).

[fake_quant/utils.py, L209–L216](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/utils.py#L209-L216) · commit `afe54583f23162b7d231ca576642f25afb45968f`

```python
    model_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.pth')])

    # 逐个加载分块
    with tqdm(total=len(model_files), desc="Loading Model Parts", unit="part") as pbar:
        for file_name in model_files:
            part = torch.load(os.path.join(folder_path, file_name), map_location='cpu')  # 加载分块

            model.load_state_dict(part, strict=False)  # 更新模型的参数（实时赋值）
```

The writer partitions the model's state dictionary into files by size ([fake_quant/utils.py, L150–L168](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/utils.py#L150-L168), [fake_quant/utils.py, L178–L197](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/utils.py#L178-L197)). Reload reconstructs the wrappers and loads those files in place of GPTQ ([fake_quant/main_for_test.py, L68–L81](https://github.com/CAS-CLab/DartQuant/blob/afe54583f23162b7d231ca576642f25afb45968f/fake_quant/main_for_test.py#L68-L81)). Each partial load permits missing keys. An incomplete directory could therefore leave some parameters at their pre-load values. No packed four-bit linear kernel is selected here.

**Verification limits.** The comparison uses the pinned CUDA source and static calculations of sample counts, update counts and weight shapes. No downloaded code, training, tests, benchmark or model inference was executed.
