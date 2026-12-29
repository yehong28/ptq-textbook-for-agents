# Softmax Bias Correction for Quantized Generative Models
sd = dict(model="Stable Diffusion v1.5", benchmark="Denoising U-Net output", metric="SQNR", unit="dB", direction="higher")
table(2, "Table 1", [dict(activation_bits="8")], [
    (dict(method="Query (Q)"), "32.36"),
    (dict(method="Key (K)"), "29.77"),
    (dict(method="Value (V)"), "26.58"),
    (dict(method="Attention score (softmax input)"), "28.09"),
    (dict(method="Softmax output"), "3.24"),
], calibration="400 input latents sampled uniformly across time steps",
   mixed_precision="One activation at 8 bits, remainder FP32", **sd)
table(3, "Table 2", [dict(activation_bits="8")], [
    (dict(method="None"), "3.17"),
    (dict(method="Per-tensor"), "5.77"),
    (dict(method="Per attention-head"), "6.05"),
    (dict(method="Time-step aware, per-tensor"), "5.93"),
    (dict(method="Time-step aware, per attention-head"), "6.06"),
], mixed_precision="8-bit softmax, remainder FP32", **sd)
opt = dict(model="OPT-125M", benchmark="Wiki-40b", split="validation", benchmark_version="English", metric="CLM perplexity", direction="lower")
table(4, "Table 3", [sd, opt], [
    (dict(method="FP32 baseline", format="FP32"), "- 27.73"),
    (dict(method="FP32-SM8", format="FP32-SM8"), "3.17 34.98"),
    (dict(method="FP32-SM8 + bias correction", format="FP32-SM8"), "6.05 30.19"),
    (dict(method="W8A16 baseline", weight_bits="8", activation_bits="16"), "9.66 27.77"),
    (dict(method="W8A16-SM8", weight_bits="8", activation_bits="16", mixed_precision="Softmax at 8 bits"), "3.05 35.11"),
    (dict(method="W8A16-SM8 + bias correction", weight_bits="8", activation_bits="16", mixed_precision="Softmax at 8 bits"), "5.76 30.24"),
], notes="Bias correction rows use per-attention-head correction.")
coverage("Main-body Tables 1–3. Keeps the two separately printed 8-bit softmax SQNRs (3.24 and 3.17). OPT evaluation split follows §4. Excludes figures.")
