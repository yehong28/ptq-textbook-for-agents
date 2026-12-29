# Unit Scaling: Out-of-the-Box Low-Precision Training
table(8,"Table 2",[dict(benchmark="SQuAD",benchmark_version=ver,metric=m) for ver in ["1.1","2.0"] for m in ["EM","F1"]],[
    (dict(model="BERT-Base",method="No Scaling †",format="FP32"),["80.8","88.5","—","—"]),
    (dict(model="BERT-Base",method="Loss Scaling",format="FP16"),["80.55 (±0.16)","88.19 (±0.16)","73.36 (±0.27)","76.47 (±0.23)"]),
    (dict(model="BERT-Base",method="Unit Scaling",format="FP16"),["79.96 (±0.31)","87.86 (±0.44)","72.31 (±0.60)","75.70 (±0.53)"]),
    (dict(model="BERT-Base",method="Unit Scaling",format="FP8"),["80.15 (±0.18)","88.04 (±0.12)","72.28 (±0.02)","75.67 (±0.01)"]),
    (dict(model="BERT-Large",method="No Scaling †",format="FP32"),["84.1","90.9","78.7","81.9"]),
    (dict(model="BERT-Large",method="Loss Scaling",format="FP16"),["84.23 (±0.20)","90.93 (±0.14)","77.52 (±0.63)","80.54 (±0.61)"]),
    (dict(model="BERT-Large",method="Loss Scaling ‡",format="FP8"),["83.40 (±0.23)","90.69 (±0.16)","—","—"]),
    (dict(model="BERT-Large",method="Unit Scaling",format="FP16"),["85.67 (±0.10)","92.14 (±0.08)","79.94 (±0.10)","82.97 (±0.09)"]),
    (dict(model="BERT-Large",method="Unit Scaling",format="FP8"),["85.22 (±0.03)","91.77 (±0.10)","79.29 (±0.31)","82.29 (±0.29)"]),
],direction="higher",notes="Authors average 15 runs with standard deviation across three subgroup means. † Devlin et al. (2019). ‡ Noune et al. (2022), including activation scaling.")
coverage("Table 2. Table 1 describes techniques. Excludes learning curves.")
