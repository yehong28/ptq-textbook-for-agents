# ApexQuant: Data-Free Elastic Quantization by Residual Re-Isotropization
models = [dict(model=m) for m in ("TinyLlama-1.1B", "Phi-1.5", "Mistral-7B", "Qwen2.5-7B")]
table(8, "Table 3", models, [
    (dict(method="RTN-absmax", weight_bits="4", effective_bits="4.03"), "4.419 0.130 0.247 0.148"),
    (dict(method="QuaRot-RTN", weight_bits="4", effective_bits="4.03"), "0.116 0.059 0.054 0.072"),
    (dict(method="SINQ", weight_bits="4", effective_bits="≤ 4.53", group_size="64"), "0.035 0.028 0.019 0.039"),
    (dict(method="SINQ", weight_bits="4", effective_bits="≤ 4.09", group_size="512"), "0.069 0.050 0.040 0.096"),
    (dict(method="HQQ", weight_bits="4", effective_bits="4.50", group_size="64"), "0.046 0.033 0.025 0.044"),
    (dict(method="HQQ", weight_bits="4", effective_bits="4.06", group_size="512"), "0.095 0.068 0.050 0.096"),
    (dict(method="RTN-absmax", weight_bits="2", effective_bits="2.03"), "8.056 6.742 8.939 14.532"),
    (dict(method="QuaRot-RTN", weight_bits="2", effective_bits="2.03"), "8.144 2.552 8.543 4.217"),
    (dict(method="SINQ", weight_bits="2", effective_bits="≤ 2.53", group_size="64"), "4.537 1.431 2.107 6.152"),
    (dict(method="SINQ", weight_bits="2", effective_bits="≤ 2.09", group_size="512"), "10.230 4.476 8.887 9.985"),
    (dict(method="HQQ", weight_bits="2", effective_bits="2.50", group_size="64"), "8.115 1.912 6.361 4.091"),
    (dict(method="HQQ", weight_bits="2", effective_bits="2.06", group_size="512"), "8.223 6.731 8.215 12.294"),
    (dict(method="ApexQuant scalar", weight_bits="4", effective_bits="4.03", group_size="512"), "0.074 0.040 0.037 0.049"),
    (dict(method="ApexQuant E8P", weight_bits="4", effective_bits="4.06", group_size="512"), "0.062 0.035 0.030 0.043"),
    (dict(method="ApexQuant trellis", weight_bits="4", effective_bits="4.06", group_size="512"), "0.040 0.022 0.019 0.027"),
    (dict(method="ApexQuant scalar", weight_bits="2", effective_bits="2.03", group_size="512"), "7.188 1.160 4.392 1.334"),
    (dict(method="ApexQuant E8P", weight_bits="2", effective_bits="2.03", group_size="512"), "5.756 0.693 2.836 0.681"),
    (dict(method="ApexQuant trellis", weight_bits="2", effective_bits="2.03", group_size="512"), "3.201 0.447 1.903 0.477"),
], benchmark="WikiText-2 raw", protocol="Sequence length 2048", metric="KL divergence from FP16", unit="nats/token", direction="lower", calibration="Data-free")
table(9, "Table 4", [dict(model=m, benchmark=b, metric=metric, direction=d) for m,b in (("Clay v1.5", "EuroSAT"), ("UNI", "PatchCamelyon")) for metric,d in (("Task metric", "higher"), ("KL divergence from full precision", "lower"))], [
    (dict(method="Full precision"), "96.30 - 87.81 -"),
    (dict(method="ApexQuant", effective_bits="2.06", protocol="P=1"), "96.00 0.224 85.34 0.641"),
    (dict(method="ApexQuant", effective_bits="4.13", protocol="P=2"), "96.15 0.010 86.68 0.033"),
    (dict(method="ApexQuant", effective_bits="6.19", protocol="P=3"), "96.35 0.002 87.56 0.003"),
])
table(9, "Section 5.2", [dict(metric="decode latency", unit="ms"), dict(metric="storage", unit="bits/weight")], [
    (dict(method="ApexQuant fused kernels"), "13.95 6.09"),
    (dict(method="Independent artifacts"), "21.76 10.16"),
], benchmark="Mixed-precision batch", model="Mistral-7B", protocol="32 blocks, configuration (3, 3, 2, 2)", direction="lower")
coverage("Main Tables 3–4 and inline serving comparison in §5.2. SINQ storage bounds retained. Closest-method descriptors, synthetic quantizer errors, other inline comparisons and appendix excluded.")
