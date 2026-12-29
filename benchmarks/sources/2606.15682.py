# ReQAT
qwen = dict(model="R1-Qwen-14B",benchmark="AIME-120",metric="accuracy",direction="higher")
budget = [dict(training=x+" tokens") for x in ["140M","210M","280M","350M"]]
table(7,"Table 1",[{}],[
    (dict(method="Baseline",format="BF16"), "56.83"),
    (dict(method="Direct PTQ", format="MXFP4 W4A16"), "50.37"),
    (dict(method="Direct PTQ", format="MXFP4 W4A4"), "43.96"),
    (dict(method="Direct PTQ", format="NVFP4 W4A4KV4"), "50.13"),
],**qwen)
table(7,"Table 1",budget,[
    (dict(method="FT",format="BF16"),"63.70 64.17 65.46 64.79"),
    (dict(method="FT + PTQ", format="MXFP4", weight_bits="4",activation_bits="16"), "54.38 57.71 56.87 56.77"),
    (dict(method="QAT", format="MXFP4", weight_bits="4",activation_bits="16"), "59.88 61.35 61.09 62.29"),
    (dict(method="ReQATT", format="MXFP4", weight_bits="4",activation_bits="16"), "61.15 63.65 65.00 67.29"),
    (dict(method="ReQATTQ", format="MXFP4", weight_bits="4",activation_bits="16"), "61.36 65.32 66.04 66.98"),
    (dict(method="ReQATTQS", format="MXFP4", weight_bits="4",activation_bits="16"), "65.00 66.25 67.08 68.02"),
    (dict(method="FT + PTQ", format="MXFP4", weight_bits="4",activation_bits="4"), "45.21 49.17 49.48 48.33"),
    (dict(method="QAT", format="MXFP4", weight_bits="4",activation_bits="4"), "54.59 55.67 54.06 58.03"),
    (dict(method="ReQATT", format="MXFP4", weight_bits="4",activation_bits="4"), "56.15 59.79 59.48 59.69"),
    (dict(method="ReQATTQ", format="MXFP4", weight_bits="4",activation_bits="4"), "59.48 62.60 64.27 64.48"),
    (dict(method="ReQATTQS", format="MXFP4", weight_bits="4",activation_bits="4"), "59.69 62.81 64.48 65.94"),
    (dict(method="FT + PTQ", format="NVFP4", weight_bits="4",activation_bits="4",kv_bits="4"), "55.00 55.83 55.21 55.73"),
    (dict(method="QAT", format="NVFP4", weight_bits="4",activation_bits="4",kv_bits="4"), "57.09 57.60 58.86 58.23"),
    (dict(method="ReQATT", format="NVFP4", weight_bits="4",activation_bits="4",kv_bits="4"), "60.32 60.42 63.13 63.12"),
    (dict(method="ReQATTQ", format="NVFP4", weight_bits="4",activation_bits="4",kv_bits="4"), "59.79 63.44 65.94 65.21"),
    (dict(method="ReQATTQS", format="NVFP4", weight_bits="4",activation_bits="4",kv_bits="4"), "59.79 64.28 64.37 65.63"),
],**qwen)
table(7,"Table 2",[dict(benchmark=x) for x in ["GSM8K","MATH-500","AIME-120"]],[
    (dict(method="Baseline",format="BF16"), "88.49 90.00 36.67"),
    (dict(method="FT",format="BF16"), "91.15 92.18 48.75"),
    (dict(method="Direct PTQ",format="NVFP4",weight_bits="4",activation_bits="4",kv_bits="4"), "86.45 84.62 23.13"),
    (dict(method="FT + PTQ",format="NVFP4",weight_bits="4",activation_bits="4",kv_bits="4"), "88.42 88.53 34.06"),
    (dict(method="ReQATT",format="NVFP4",weight_bits="4",activation_bits="4",kv_bits="4"), "89.38 89.80 38.34"),
    (dict(method="ReQATTQ",format="NVFP4",weight_bits="4",activation_bits="4",kv_bits="4"), "89.86 90.72 40.32"),
    (dict(method="ReQATTQS",format="NVFP4",weight_bits="4",activation_bits="4",kv_bits="4"), "89.85 90.53 41.85"),
],model="R1-Llama-8B",metric="accuracy",direction="higher",protocol="350M-token budget")
table(7,"Table 3",[{}],[
    (dict(method="Baseline",format="BF16"), "56.83"),
    (dict(method="FT",format="BF16"), "65.46"),
    (dict(method="AWQ",format="INT4",weight_bits="4",group_size="128",activation_bits="16"), "53.02"),
    (dict(method="AWQ",format="MXFP4",weight_bits="4",group_size="32",activation_bits="16"), "51.46"),
    (dict(method="FT + AWQ",format="INT4",weight_bits="4",group_size="128",activation_bits="16"), "63.33"),
    (dict(method="FT + AWQ",format="MXFP4",weight_bits="4",group_size="32",activation_bits="16"), "60.11"),
    (dict(method="QAD",format="MXFP4",weight_bits="4",group_size="32",activation_bits="16"), "54.29"),
    (dict(method="QAT",format="MXFP4",weight_bits="4",group_size="32",activation_bits="16"), "62.29"),
    (dict(method="ReQAT",format="MXFP4",weight_bits="4",group_size="32",activation_bits="16"), "68.02"),
    (dict(method="ReQAT",format="NVFP4",weight_bits="4",group_size="16",activation_bits="16"), "68.75"),
    (dict(method="QuaRot",format="INT4",weight_bits="4",group_size="Row",activation_bits="4",kv_bits="4"), "40.42"),
    (dict(method="FlatQuant",format="INT4",weight_bits="4",group_size="Row",activation_bits="4",kv_bits="4"), "49.16"),
    (dict(method="FT + QuaRot",format="INT4",weight_bits="4",group_size="Row",activation_bits="4",kv_bits="4"), "47.92"),
    (dict(method="FT + FlatQuant",format="INT4",weight_bits="4",group_size="Row",activation_bits="4",kv_bits="4"), "56.15"),
    (dict(method="QAT",format="NVFP4",weight_bits="4",group_size="16",activation_bits="4",kv_bits="4"), "58.86"),
    (dict(method="ReQAT",format="NVFP4",weight_bits="4",group_size="16",activation_bits="4",kv_bits="4"), "65.63"),
],**qwen)
table(8,"Table 4",budget,[
    (dict(method="QAT",protocol="Trace aligned –"), "59.88 61.35 61.09 62.29"),
    (dict(method="FT+QAT",protocol="Trace aligned –"), "60.10 59.89 62.19 62.60"),
    (dict(method="FT+QAT",protocol="Trace aligned ✓"), "61.15 63.65 65.00 67.29"),
],format="MXFP4",weight_bits="4",activation_bits="16",**qwen)
table(8,"Table 5",[dict(benchmark="Q-FIT",metric="final loss",direction="lower"), dict(benchmark="AIME-120",metric="accuracy",direction="higher")],[
    (dict(method="ReQATT",protocol="E1M2, pre-RoPE, post-RoPE = – – –"), "0.7666 63.13"),
    (dict(method="ReQATTQ",protocol="E1M2, pre-RoPE, post-RoPE = ✓ ✓ –"), "0.7648 63.44"),
    (dict(method="ReQATTQ",protocol="E1M2, pre-RoPE, post-RoPE = ✓ – ✓"), "0.7634 62.71"),
    (dict(method="ReQATTQ",protocol="E1M2, pre-RoPE, post-RoPE = – ✓ ✓"), "0.7643 62.40"),
    (dict(method="ReQATTQ",protocol="E1M2, pre-RoPE, post-RoPE = ✓ ✓ ✓"), "0.7633 65.94"),
],model="R1-Qwen-14B",weight_bits="4",activation_bits="4",kv_bits="4")
table(9,"Table 6",[dict(split=b,metric=m) for b in ["0–8K","8–16K","16–24K","24–32K"] for m in ["accuracy","samples"]],[
    (dict(method="BF16 Baseline"), "92.1 355 55.1 303 21.9 178 12.9 124"),
    (dict(method="BF16 FT"), "99.4 166 91.5 318 57.4 230 17.5 246"),
    (dict(method="PTQ"), "84.6 363 48.5 297 14.7 204 6.3 96"),
    (dict(method="FT+PTQ"), "98.8 170 80.5 302 42.3 213 12.7 275"),
    (dict(method="QAT"), "100.0 155 88.5 288 50.9 222 14.2 295"),
    (dict(method="ReQAT"), "98.9 159 91.7 333 55.7 219 19.3 249"),
],model="R1-Qwen-14B",benchmark="AIME-120",protocol="Response length, W4A4KV4 panel")
table(9,"Table 7",[dict(protocol="MXFP4 W4A16 panel"),dict(protocol="NVFP4 W4A4KV4 panel")],[
    (dict(method="BF16 Baseline"), "51.68 51.68"),
    (dict(method="BF16 FT"), "53.68 53.68"),
    (dict(method="PTQ"), "48.88 47.99"),
    (dict(method="QAT"), "52.01 50.68"),
    (dict(method="ReQATTQ"), "53.82 53.08"),
    (dict(method="ReQATTQS"), "54.52 53.59"),
],model="R1-Qwen-14B",benchmark="LiveCodeBench",metric="accuracy",direction="higher")
coverage("All seven main tables. Stage labels T, TQ and TQS retained. Omits stars and plotted diagnostics.")
