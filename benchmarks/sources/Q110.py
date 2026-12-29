# BlockDialect: Block-wise Fine-grained Mixed Format Quantization for Energy-Efficient LLM Inference
models = ["LLaMA3-8B","LLaMA2-7B","Mistral-7B"]
metrics = [
    dict(benchmark="WikiText2",metric="perplexity",direction="lower",notes="Chunk size 2048"),
    dict(benchmark="LAMBADA, HellaSwag, BoolQ, PIQA, WinoGrande, ARC-easy, ARC-challenge",
         shots="0",metric="average accuracy",direction="higher",evaluator="lm-eval-harness"),
]
cols = [dict(model=m,**d) for m in models for d in metrics]
bd = "BlockDialect (w/ DialectFP4)"
table(7, "Table 1", cols, [
    (dict(method="FP16",effective_bits="16"),"6.14 74.45 5.47 70.94 5.32 74.92"),
    (dict(method="LLM-FP4",protocol="Linear, A tensor and W channel",effective_bits="4"),"48.71 41.92 15.61 58.15 17.47 58.47"),
    (dict(method="Quarot",protocol="Linear, A token and W channel",weight_bits="4",activation_bits="4",effective_bits="4"),"8.02 66.92 6.04 68.00 5.74 72.49"),
    (dict(method="MXFP4",protocol="Linear",group_size="16",effective_bits="4.31"),"8.20 68.53 7.07 66.86 6.49 70.33"),
    (dict(method="MXFP4",protocol="Linear",group_size="32",effective_bits="4.16"),"8.23 68.31 7.04 65.94 6.42 70.72"),
    (dict(method=bd,protocol="Linear",group_size="32",effective_bits="4.28"),"7.05 72.24 5.84 69.74 5.65 73.46"),
    (dict(method=bd,protocol="Linear",group_size="64",effective_bits="4.14"),"7.30 71.51 5.96 68.95 5.75 72.76"),
    (dict(method="Quarot",protocol="All, A token and W channel, K and V group 128",weight_bits="4",activation_bits="4",kv_bits="4",mixed_precision="FP16 query and attention scores"),"8.17 66.01 6.10 67.50 5.80 71.72"),
    (dict(method="MXFP4",protocol="All",group_size="16",effective_bits="4.31"),"18.84 58.22 11.22 60.77 9.27 66.03"),
    (dict(method="MXFP4",protocol="All",group_size="32",effective_bits="4.16"),"16.69 58.84 11.14 59.76 8.98 66.01"),
    (dict(method=bd,protocol="All",group_size="32",effective_bits="4.28"),"7.87 68.57 6.33 67.68 5.87 72.15"),
    (dict(method=bd,protocol="All",group_size="64",effective_bits="4.14"),"8.55 66.60 6.63 67.15 6.07 70.26"),
])
table(7, "Table 1", metrics, [
    (dict(model=models[0],protocol="Linear, dn 16",effective_bits="W:4.25 A:4.30"),"7.12 72.69"),
    (dict(model=models[1],protocol="Linear, dn 16",effective_bits="W:4.23 A:4.27"),"5.88 69.51"),
    (dict(model=models[2],protocol="Linear, dn 16",effective_bits="W:4.25 A:4.30"),"5.68 73.30"),
    (dict(model=models[0],protocol="All, dn Q K 16",effective_bits="W:4.25 A:4.21"),"7.77 69.00"),
    (dict(model=models[1],protocol="All, dn Q K 16",effective_bits="W:4.23 A:4.21"),"6.35 68.25"),
    (dict(model=models[2],protocol="All, dn Q K 16",effective_bits="W:4.25 A:4.21"),"5.90 71.71"),
], method=bd, group_size="64")
table(8, "Table 2", cols, [
    (dict(method="MSE",protocol="Linear"),"7.01 72.85 5.83 69.66 5.64 73.80"),
    (dict(method="Ours",protocol="Linear"),"7.05 72.24 5.84 69.74 5.65 73.46"),
    (dict(method="MSE",protocol="All"),"7.72 69.19 6.25 68.31 5.85 72.12"),
    (dict(method="Ours",protocol="All"),"7.87 68.57 6.33 67.68 5.87 72.15"),
], group_size="32")
table(8, "Table 3", cols, [
    (dict(protocol="Linear",group_size="16"), "6.82 72.98 5.76 69.91 5.55 73.39"),
    (dict(protocol="Linear",group_size="32"), "7.05 72.24 5.84 69.74 5.65 73.46"),
    (dict(protocol="Linear",group_size="64"), "7.30 71.51 5.96 68.95 5.75 72.76"),
    (dict(protocol="Linear",group_size="64 (dn:16)"), "7.12 72.69 5.88 69.51 5.68 73.30"),
    (dict(protocol="Linear",group_size="64 (o:16)"), "7.24 71.68 5.94 69.60 5.73 72.64"),
    (dict(protocol="Linear",group_size="64 (q,k,v:16)"), "7.19 71.66 5.91 69.28 5.68 73.30"),
    (dict(protocol="All",group_size="16"), "7.32 70.64 6.08 68.66 5.71 72.53"),
    (dict(protocol="All",group_size="32"), "7.87 68.57 6.33 67.68 5.87 72.15"),
    (dict(protocol="All",group_size="64"), "8.55 66.60 6.63 67.15 6.07 70.26"),
    (dict(protocol="All",group_size="64 (dn,Q,K:16)"), "7.77 69.00 6.35 68.25 5.90 71.71"),
], method="BlockDialect")
table(8, "Table 4", cols, [
    (dict(protocol="8 (dist.) dialects"), "8.29 67.96 6.51 66.75 6.01 71.88"),
    (dict(protocol="8 (range) dialects"), "8.20 68.06 6.45 67.51 5.94 71.42"),
    (dict(protocol="16 dialects"), "7.87 68.57 6.33 67.68 5.87 72.15"),
    (dict(protocol="24 dialects"), "8.84 67.57 6.97 67.30 6.05 71.69"),
], method="BlockDialect")
table(9, "Table 5", [dict(metric=part+" "+metric,unit=unit) for part in ["multiplier","accumulator","total"]
        for metric,unit in [("area","µm²"),("power","µW")]], [
    (dict(method="INT4"), "62.51 20.59 138.59 80.16 207.48 104.18"),
    (dict(method="INT5"), "101.88 34.35 171.04 106.80 275.04 142.18"),
    (dict(method="INT8"), "301.91 162.93 244.72 162.79 554.34 331.17"),
    (dict(method="FP4"), "71.55 30.04 171.04 96.92 246.85 129.44"),
    (dict(method="FP6"), "158.54 73.88 223.17 139.80 381.71 213.68"),
    (dict(method="Ours"), "63.31 16.02 184.87 118.91 248.18 134.92"),
    (dict(method="Ours-INT4"), "120.76 41.58 168.11 103.09 299.52 149.22"),
], model="MAC unit", benchmark="Hardware synthesis",hardware="0.5 GHz, 45 nm", direction="lower")
cost = [dict(metric="latency",unit="clock cycles",direction="lower"),dict(metric="power",unit="mW",direction="lower"),dict(metric="area",unit="µm²",direction="lower")]
table(9, "Table 6", cost, [
    (dict(method="Quantization including format selection"),"5 0.7 42833.6"),
    (dict(method="Dequantization"),"1 0.2 6319.8"),
    (dict(method="32 MACs (Ours)"),"1 2.2 41319.6"),
    (dict(method="32 MACs (INT8)"),"1 6.1 85482.0"),
], model="Quantization datapath", benchmark="Hardware synthesis",hardware="100 MHz, 130 nm")
table(9, "Table 7", [dict(metric="synthesis frequency",unit="MHz",direction="higher")]+cost, [
    (dict(method="2-stage"),"100 5 0.7 42833.6"),
    (dict(method="MSE"),"83.3 8 6.9 399409.3"),
], model="Format selection", benchmark="Hardware synthesis")
coverage("All main-body Tables 1–7. Dynamic block exceptions and effective widths retained. Tables 5–7 describe hardware blocks separately from model-level quality. Figures and appendices excluded.")
