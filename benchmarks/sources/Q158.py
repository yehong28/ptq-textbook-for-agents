# TetraJet-v2: Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control
runs = [("70M", "52B"), ("150M", "107B"), ("370M", "212B")]
datasets = [dict(benchmark="OLMo-2-Mix-1124", split="train", protocol="Mean of last 50 steps"), dict(benchmark="C4", split="validation")]
table(6, "Table 1", [dict(model="OLMo2-" + n, training=t + " tokens from scratch", **d) for d in datasets for n, t in runs], [
    (dict(method="BF16", format="BF16"), "35.95 26.38 18.70 45.27 33.49 23.70"),
    (dict(method="QUARTET", format="MXFP4"), "40.77 29.25 20.76 51.23 36.89 26.16"),
    (dict(method="NVIDIA", format="NVFP4"), "40.50 29.18 20.75 50.94 36.73 26.20"),
    (dict(method="TETRAJET-V2-BASE (OURS)", format="NVFP4"), "39.26 28.39 20.23 49.33 35.88 25.50"),
    (dict(method="TETRAJET-V2-FULL (OURS)", format="NVFP4"), "38.08 27.58 19.89 47.75 34.95 25.11"),
], metric="perplexity", direction="lower")
tasks = "ARC-e ARC-c BoolQ CQA Hella. MMLU OBQA PIQA SIQA Wino.".split()
cols = [dict(benchmark=b, metric="acc" if b in ["ARC-e", "BoolQ", "Wino."] else "acc n", direction="higher") for b in tasks]
cols += [dict(benchmark="Downstream tasks", metric="Avg.", direction="higher")]
cols += [dict(benchmark=b, metric="perplexity", split="validation", direction="lower") for b in ("Wikitext-103", "Pile")]
table(7, "Table 2", cols, [
    (dict(method="BF16", format="BF16"), "55.96 28.43 54.49 36.60 43.30 25.85 33.40 68.66 42.78 51.86 44.13 16.86 12.21"),
    (dict(method="Quartet", format="MXFP4"), "53.04 27.43 56.54 34.23 39.89 24.12 32.20 67.25 42.32 50.91 42.79 19.03 13.53"),
    (dict(method="NVIDIA", format="NVFP4"), "52.11 26.76 56.48 34.72 39.81 25.10 31.20 65.99 44.11 51.46 42.77 19.06 13.52"),
    (dict(method="TetraJet-v2-base (ours)", format="NVFP4"), "54.56 27.75 59.32 35.38 40.53 23.75 31.00 67.57 42.89 51.32 43.41 18.52 13.16"),
    (dict(method="TetraJet-v2-full (ours)", format="NVFP4"), "54.74 24.75 59.23 37.18 41.11 26.08 31.60 66.59 43.65 51.06 43.60 18.06 12.81"),
], model="OLMo2-370M", training="212B tokens")
loss = [dict(metric="PPL"), dict(metric="∆PPL")]
ablation = dict(model="OLMo2-370M", benchmark=None, training="52B tokens", direction="lower",
                notes="The decomposition tables do not specify the evaluation dataset.")
table(8, "Table 3", loss, [
    (dict(method="BF16"), "24.06 0"),
    (dict(method="Only fwd.X"), "24.50 +0.44"),
    (dict(method="Only fwd.W"), "24.28 +0.22"),
    (dict(method="Only bwd.dX"), "24.13 +0.07"),
    (dict(method="Only bwd.dW"), "24.05 −0.01"),
    (dict(method="Only bwd.dX+dW"), "24.27 +0.21"),
    (dict(method="Quant All"), "24.89 +0.83"),
], protocol="Quantizer ablation, relative to BF16", **ablation)
table(8, "Table 4", loss, [
    (dict(method="Quant All"), "24.89 0"),
    (dict(method="w/o qkv"), "24.74 −0.15"),
    (dict(method="w/o attn.out"), "24.73 −0.16"),
    (dict(method="w/o mlp.ffn1"), "24.60 −0.29"),
    (dict(method="w/o mlp.ffn2"), "24.54 −0.35"),
    (dict(method="All BF16"), "24.06 −0.83"),
], protocol="Module ablation, relative to Quant All", **ablation)
coverage("Main-body Tables 1–4. Formats refer to training recipes. Uses datasets from §5.1, leaving the decomposition benchmark unspecified. Excludes figures and appendix data.")
