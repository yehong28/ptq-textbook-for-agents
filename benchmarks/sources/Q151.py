# Less Precise Can Be More Reliable: A Systematic Evaluation of Quantization’s Impact on VLMs Beyond Accuracy
table(7, "Table 1", [dict(weight_bits=w, activation_bits="8") for w in ("8", "6", "4")], [
    (dict(method="Simple PTQ", metric="∆RSG"), "2.6±0.2 2.8±0.3 12.5±0.6"),
    (dict(method="Simple PTQ", metric="Vuln."), "3.0±0.3 3.2±0.3 10.3±0.4"),
    (dict(method="QAT (Contr.)", metric="∆RSG"), "1.6±0.2 2.1±0.3 9.1±0.5"),
    (dict(method="QAT (Contr.)", metric="Vuln."), "1.9±0.3 2.4±0.3 9.1±0.4"),
    (dict(method="Rot+LSQ", metric="∆RSG"), "−0.1±0.1 0.2±0.1 4.0±0.3"),
    (dict(method="Rot+LSQ", metric="Vuln."), "−0.2±0.1 0.2±0.1 4.4±0.3"),
], benchmark="Counter-Animal", model=None, unit="%", direction="lower", protocol="10 independent runs", notes="Model unspecified in Table 1")
trt = dict(model="CLIP ViT-B/32 (WIT)", benchmark="CIFAR-100", hardware="RTX 4070")
table(9, "Table 2", [
    dict(metric="accuracy", unit="%", direction="higher", shots="0"),
    dict(metric="latency", unit="ms", direction="lower"),
    dict(metric="speedup", unit="×", direction="higher"),
    dict(metric="visual backbone size", unit="MB", direction="lower"),
], [
    (dict(method="FP32 (PyTorch)", format="FP32"), "64.47 120.89 1.00 302.1"),
    (dict(method="TRT FP16", format="FP16"), "64.43±0.05 22.70 5.33 178.7"),
    (dict(method="TRT INT8 (LSQ)", format="INT8"), "66.30±0.39 15.66 7.72 118.4"),
], protocol="10 seeds, batch size 64, precomputed text embeddings", **trt)
table(9, "Table 3", [
    dict(method="TRT FP16", metric="accuracy drop", direction="lower"),
    dict(method="TRT INT8", metric="accuracy drop", direction="lower"),
    dict(method="INT8 vs FP16", metric="added robustness", direction="higher"),
], [
    (dict(protocol="Mild, k=11 σ=2"), "3.92±0.11 1.71±0.36 +2.21±0.33"),
    (dict(protocol="Moderate, k=23 σ=3.8"), "12.28±0.08 7.99±0.41 +4.29±0.36"),
    (dict(protocol="Severe, k=51 σ=8"), "35.64±0.07 30.72±0.64 +4.92±0.60"),
], unit="pp", notes="Gaussian blur on the deployed engines in Table 2, 10 seeds.", **trt)
coverage("Main-body Tables 1–3. Retains uncertainty as printed. Table 1 omits the specific model. Figures and appendices excluded.")
