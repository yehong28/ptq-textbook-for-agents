# Q8BERT (2019)
quant = [dict(method=m, weight_bits="8", activation_bits="8", format="Int8",
              mixed_precision="Int32 bias, FP32 Softmax, LayerNorm and GELU") for m in ("QAT", "DQ")]
table(3, "Table 1", [dict(method="BERT baseline", format="FP32")] + quant, [
    (dict(model="BERT-Base", benchmark="CoLA", metric="Matthew’s corr."), ["58.48 (1.54)", "58.48 (1.32)", "56.74 (0.61)"]),
    (dict(model="BERT-Base", benchmark="MRPC", metric="F1"), ["90 (0.23)", "89.56 (0.18)", "87.88 (2.03)"]),
    (dict(model="BERT-Large", benchmark="MRPC", metric="F1"), ["90.86 (0.55)", "90.9 (0.29)", "88.18 (2.19)"]),
    (dict(model="BERT-Base", benchmark="QNLI", metric="Accuracy"), ["90.3 (0.44)", "90.62 (0.29)", "89.34 (0.61)"]),
    (dict(model="BERT-Large", benchmark="QNLI", metric="Accuracy"), ["91.66 (0.15)", "91.74 (0.36)", "88.38 (2.22)"]),
    (dict(model="BERT-Base", benchmark="QQP", metric="F1"), ["87.84 (0.19)", "87.96 (0.35)", "84.98 (0.97)"]),
    (dict(model="BERT-Base", benchmark="RTE", metric="Accuracy"), ["69.7 (1.5)", "68.78 (3.52)", "63.32 (4.58)"]),
    (dict(model="BERT-Base", benchmark="SST-2", metric="Accuracy"), ["92.36 (0.59)", "92.24 (0.27)", "91.04 (0.43)"]),
    (dict(model="BERT-Base", benchmark="STS-B", metric="Pearson corr."), ["89.62 (0.31)", "89.04 (0.17)", "87.66 (0.41)"]),
    (dict(model="BERT-Large", benchmark="STS-B", metric="Pearson corr."), ["90.34 (0.21)", "90.12 (0.13)", "83.04 (5.71)"]),
    (dict(model="BERT-Base", benchmark="SQuADv1.1", metric="F1"), ["88.46 (0.15)", "87.74 (0.15)", "80.02 (2.38)"]),
], split="development", direction="higher", protocol="Mean (standard deviation) across five runs")
tasks = [
    dict(model="BERT-Base", benchmark="CoLA"),
    dict(model="BERT-Base", benchmark="MRPC"),
    dict(model="BERT-Large", benchmark="MRPC"),
    dict(model="BERT-Base", benchmark="QNLI"),
    dict(model="BERT-Large", benchmark="QNLI"),
    dict(model="BERT-Base", benchmark="QQP"),
    dict(model="BERT-Base", benchmark="RTE"),
    dict(model="BERT-Base", benchmark="SST-2"),
    dict(model="BERT-Base", benchmark="STS-B"),
    dict(model="BERT-Large", benchmark="STS-B"),
    dict(model="BERT-Base", benchmark="SQuADv1.1"),
]
table(4, "Table 2", tasks, [
    (quant[1], "2.98 2.36 2.95 1.69 3.58 1.85 9.13 1.43 2.19 8.08 9.54"),
    (quant[0], "0.00 0.49 -0.04 -0.35 -0.09 -0.14 1.32 0.13 0.65 0.24 0.81"),
], metric="relative reduction vs baseline", split="development", unit="%", direction="lower")
coverage("Main-body Tables 1–2. Stores the means and standard deviations together. The relative reductions in Table 2 are printed results, including negative reductions. Excludes prose.")
