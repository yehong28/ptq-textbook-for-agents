# Extreme Compression of Large Language Models via Additive Quantization
ppl = dict(metric="perplexity", direction="lower", split="validation")
tasks = ["WinoGrande", "PiQA", "HellaSwag", "ARC-easy", "ARC-challenge"]
acc = dict(metric="accuracy", shots="0", unit="%", direction="higher", evaluator="LM Eval Harness")
cols = [dict(benchmark=b, **ppl) for b in ["WikiText-2", "C4"]]
cols += [dict(benchmark=b, **acc) for b in tasks]
cols += [{**acc, "metric":"average accuracy", "benchmark":", ".join(tasks)}]
# The reported averages count only the quantized weights (p. 7).
table(7, "Table 1", cols, [
    (dict(model="Llama 2-7B", method="Unquantized", effective_bits="16", weight_bits="16"), "5.12 6.63 67.25 78.45 56.69 69.32 40.02 62.35"),
    (dict(model="Llama 2-7B", method="AQLM", effective_bits="2.02", calibration="RedPajama subset, sequence length 4096"), "6.59 8.54 65.67 74.76 49.55 63.68 32.76 57.28"),
    (dict(model="Llama 2-7B", method="QuIP#", effective_bits="2.02", calibration="RedPajama subset, sequence length 4096"), "8.22 11.01 62.43 71.38 42.94 55.56 28.84 52.23"),
    (dict(model="Llama 2-7B", method="AQLM", effective_bits="2.29", calibration="RedPajama subset, sequence length 4096"), "6.29 8.11 65.67 74.92 50.88 66.50 34.90 58.57"),
    (dict(model="Llama 2-13B", method="Unquantized", effective_bits="16", weight_bits="16"), "4.57 6.05 69.61 78.73 59.72 73.27 45.56 65.38"),
    (dict(model="Llama 2-13B", method="AQLM", effective_bits="1.97", calibration="RedPajama subset, sequence length 4096"), "5.60 7.49 68.82 75.90 53.80 69.28 38.82 61.32"),
    (dict(model="Llama 2-13B", method="QuIP", effective_bits="2.00", calibration="RedPajama subset, sequence length 4096"), "13.48 16.16 52.80 62.02 35.80 45.24 23.46 43.86"),
    (dict(model="Llama 2-13B", method="QuIP#", effective_bits="2.01", calibration="RedPajama subset, sequence length 4096"), "6.06 8.07 63.38 74.76 51.58 64.06 33.96 57.55"),
    (dict(model="Llama 2-13B", method="AQLM", effective_bits="2.19", calibration="RedPajama subset, sequence length 4096"), "5.37 7.16 67.64 77.37 55.03 70.29 38.65 61.80"),
    (dict(model="Llama 2-13B", method="AQLM", effective_bits="2.53", calibration="RedPajama subset, sequence length 4096"), "5.13 6.82 69.77 76.99 56.15 70.33 39.16 62.48"),
    (dict(model="Llama 2-13B", method="AQLM", effective_bits="2.76", calibration="RedPajama subset, sequence length 4096"), "4.94 6.54 68.98 77.58 57.71 72.90 43.60 64.15"),
    (dict(model="Llama 2-70B", method="Unquantized", effective_bits="16", weight_bits="16"), "3.12 4.97 76.95 81.07 63.99 77.74 51.11 70.17"),
    (dict(model="Llama 2-70B", method="AQLM", effective_bits="2.07", calibration="RedPajama subset, sequence length 4096"), "3.94 5.72 75.93 80.43 61.79 77.68 47.93 68.75"),
    (dict(model="Llama 2-70B", method="QuIP", effective_bits="2.01", calibration="RedPajama subset, sequence length 4096"), "5.90 8.17 67.48 74.76 50.45 62.16 33.96 57.76"),
    (dict(model="Llama 2-70B", method="QuIP#", effective_bits="2.01", calibration="RedPajama subset, sequence length 4096"), "4.16 6.01 74.11 79.76 60.01 76.85 47.61 67.67"),
])
table(7, "Table 2", cols, [
    (dict(model="Llama 2-7B", method="Unquantized", effective_bits="16", weight_bits="16"), "5.12 6.63 67.25 78.45 56.69 69.32 40.02 62.35"),
    (dict(model="Llama 2-7B", method="AQLM", effective_bits="3.04", calibration="RedPajama subset, sequence length 4096"), "5.46 7.08 66.93 76.88 54.12 68.06 38.40 60.88"),
    (dict(model="Llama 2-7B", method="GPTQ", effective_bits="3.00", calibration="RedPajama subset, sequence length 4096"), "8.06 10.61 59.19 71.49 45.21 58.46 31.06 53.08"),
    (dict(model="Llama 2-7B", method="SpQR", effective_bits="2.98", calibration="RedPajama subset, sequence length 4096"), "6.20 8.20 63.54 74.81 51.85 67.42 37.71 59.07"),
    (dict(model="Llama 2-13B", method="Unquantized", effective_bits="16", weight_bits="16"), "4.57 6.05 69.61 78.73 59.72 73.27 45.56 65.38"),
    (dict(model="Llama 2-13B", method="AQLM", effective_bits="3.03", calibration="RedPajama subset, sequence length 4096"), "4.82 6.37 68.43 77.26 58.30 70.88 42.58 64.49"),
    (dict(model="Llama 2-13B", method="GPTQ", effective_bits="3.00", calibration="RedPajama subset, sequence length 4096"), "5.85 7.86 63.93 76.50 53.47 65.66 38.48 59.61"),
    (dict(model="Llama 2-13B", method="SpQR", effective_bits="2.98", calibration="RedPajama subset, sequence length 4096"), "5.28 7.06 67.48 77.20 56.34 69.78 39.16 61.99"),
    (dict(model="Llama 2-13B", method="QuIP", effective_bits="3.00", calibration="RedPajama subset, sequence length 4096"), "5.12 6.79 69.93 76.88 57.07 70.41 41.47 63.15"),
    (dict(model="Llama 2-70B", method="Unquantized", effective_bits="16", weight_bits="16"), "3.12 4.97 76.95 81.07 63.99 77.74 51.11 70.17"),
    (dict(model="Llama 2-70B", method="AQLM", effective_bits="3.01", calibration="RedPajama subset, sequence length 4096"), "3.36 5.17 77.19 81.28 63.23 77.61 50.00 69.86"),
    (dict(model="Llama 2-70B", method="GPTQ", effective_bits="3.00", calibration="RedPajama subset, sequence length 4096"), "4.40 6.26 71.82 78.40 60.00 72.73 44.11 65.41"),
    (dict(model="Llama 2-70B", method="SpQR", effective_bits="2.98", calibration="RedPajama subset, sequence length 4096"), "3.85 5.63 74.66 80.52 61.95 75.93 48.04 68.22"),
    (dict(model="Llama 2-70B", method="QuIP", effective_bits="3.01", calibration="RedPajama subset, sequence length 4096"), "3.87 5.67 74.59 79.98 60.73 73.19 46.33 66.96"),
])
table(8, "Table 3", cols, [
    (dict(model="Mixtral-8x7B", method="Unquantized", effective_bits="16", weight_bits="16"), "3.46 5.02 75.45 82.37 64.65 83.38 55.80 72.33"),
    (dict(model="Mixtral-8x7B", method="AQLM", effective_bits="1.98", calibration="RedPajama subset, sequence length 4096"), "4.61 5.75 73.64 79.27 57.91 78.96 48.63 67.68"),
    (dict(model="Mixtral-8x7B", method="QuIP#", effective_bits="2.01", calibration="RedPajama subset, sequence length 4096"), "4.75 5.89 71.11 79.05 58.23 77.57 45.73 66.34"),
])
table(9, "Table 4", cols, [
    (dict(model="Llama 2-7B", method="Unquantized", effective_bits="16", weight_bits="16"), "5.12 6.63 67.25 78.45 56.69 69.32 40.02 62.35"),
    (dict(model="Llama 2-7B", method="AQLM⋆", effective_bits="2.02", training="End-to-end fine-tuning"), "6.14 8.09 65.67 76.01 51.83 63.43 34.39 58.27"),
    (dict(model="Llama 2-7B", method="QuIP#⋆", effective_bits="2.02", training="End-to-end fine-tuning"), "6.19 8.16 64.96 75.41 51.91 64.96 35.15 58.48"),
    (dict(model="Llama 2-7B", method="AQLM⋆", effective_bits="2.29", training="End-to-end fine-tuning"), "5.92 7.86 63.77 76.93 52.82 66.16 36.95 59.33"),
    (dict(model="Llama 2-13B", method="Unquantized", effective_bits="16", weight_bits="16"), "4.57 6.05 69.61 78.73 59.72 73.27 45.56 65.38"),
    (dict(model="Llama 2-13B", method="AQLM⋆", effective_bits="1.97", training="End-to-end fine-tuning"), "5.33 7.19 68.67 76.82 56.31 69.99 40.36 62.43"),
    (dict(model="Llama 2-13B", method="QuIP#⋆", effective_bits="2.01", training="End-to-end fine-tuning"), "5.35 7.20 67.64 77.26 56.04 69.02 39.85 61.96"),
    (dict(model="Llama 2-13B", method="AQLM⋆", effective_bits="2.19", training="End-to-end fine-tuning"), "5.22 6.98 68.27 77.53 57.09 69.78 40.70 62.67"),
    (dict(model="Llama 2-70B", method="Unquantized", effective_bits="16", weight_bits="16"), "3.12 4.97 76.95 81.07 63.99 77.74 51.11 70.17"),
    (dict(model="Llama 2-70B", method="AQLM⋆", effective_bits="2.07", training="End-to-end fine-tuning"), "3.83 5.62 74.35 80.90 62.17 74.58 48.98 68.20"),
    (dict(model="Llama 2-70B", method="QuIP#⋆", effective_bits="2.01", training="End-to-end fine-tuning"), "3.91 5.71 74.66 79.54 62.52 77.06 47.61 68.28"),
])

gate = [dict(model="Llama 2-"+s) for s in ["7B", "13B", "70B"]]
gpu = dict(hardware="Nvidia RTX 3090 GPU", protocol="Speedup relative to FP16")
cpu = dict(hardware="Intel i9 CPU, 8 cores", protocol="Speedup relative to FP32")
speed = dict(metric="speedup", direction="higher", unit="×", weight_bits="2")
table(9, "Table 5", gate, [
    (dict(method="Original (float16)", weight_bits="16", hardware=gpu["hardware"], metric="latency", unit="µs", direction="lower"), "129 190 578"),
    (dict(method="AQLM (Table 1)", format="16-bit codebook", **gpu, **speed), "1.31 1.20 1.20"),
    (dict(method="AQLM (2×8-bit)", **gpu, **speed), "1.57 1.82 3.05"),
    (dict(method="Original (float32)", weight_bits="32", hardware=cpu["hardware"], metric="latency", unit="ms", direction="lower"), "1.83 3.12 11.31"),
    (dict(method="AQLM (2×8-bit)", **cpu, **speed), "2.75 3.54 3.69"),
    (dict(method="AQLM (4×8-bit)", **cpu, **speed), "2.55 3.02 4.07"),
    (dict(method="AQLM (8×8-bit)", **cpu, **speed), "2.29 2.68 4.03"),
], benchmark="gate_proj matrix-vector multiplication")
coverage("All main-body Tables 1–5. The dash in the method column denotes the 16-bit unquantized reference. Table 4 stars mark end-to-end fine-tuning. Table 5 reports gate projection timings and speedups. Supplementary tables, prose and figures excluded.")
