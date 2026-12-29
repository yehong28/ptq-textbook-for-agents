# Layer-wise Quantization for Quantized Optimistic Dual Averaging
timing = dict(model="WGAN", benchmark="WGAN training step", metric="time per optimization step", unit="ms",
              direction="lower", hardware="NVIDIA RTX 3090 per node", notes="§7.1 trains on CIFAR10 and CIFAR100. Timing is not disaggregated by dataset.")
speed = dict(method="QODA5 vs baseline", metric="speedup", direction="higher", unit="×")
table(9, "Table 1", [dict(protocol=n + " Gbps") for n in ("1", "2.5", "5")], [
    (dict(method="Baseline"), "291 265 251"),
    (dict(method="QODA5", format="5-bit communication"), "197 195 195"),
    (speed, "1.47 1.36 1.28"),
], **timing)
table(9, "Table 2", [dict(protocol=n + " GPUs") for n in ("4", "8", "12", "16")], [
    (dict(method="baseline"), "251 303 318 285"),
    (dict(method="QODA5", format="5-bit communication"), "195 165 127 115"),
    (speed, "1.28 1.83 2.50 2.47"),
], **timing)
table(9, "Table 3", [
    dict(metric="perplexity", split="test", direction="lower"),
    dict(metric="compression rate", direction="higher"),
    dict(metric="compression rate ratio", direction="higher", unit="×"),
], [
    (dict(method="baseline"), ["23.20 ±0.20", "1.0", "-"]),
    (dict(method="power SGD / global", protocol="rank 16"), ["23.73 ±0.16", "27.44", "-"]),
    (dict(method="power SGD / layerwise", protocol="rank 16"), ["23.70 ±0.13", "40.38", "1.47"]),
    (dict(method="power SGD / global", protocol="rank 32"), ["23.54 ±0.13", "14.07", "-"]),
    (dict(method="power SGD / layerwise", protocol="rank 32"), ["24.08 ±1.18", "20.90", "1.49"]),
    (dict(method="power SGD / global", protocol="rank 64"), ["23.42 ±0.13", "7.12", "-"]),
    (dict(method="power SGD / layerwise", protocol="rank 64"), ["23.49 ±0.13", "10.84", "1.52"]),
], model="Transformer-XL", benchmark="WikiText-103", hardware="8 NVIDIA GH200 120GB GPUs")
coverage("Main-body Tables 1–3. Communication compression and PowerSGD rank are distinguished from model weight precision. Excludes figures and appendices.")
