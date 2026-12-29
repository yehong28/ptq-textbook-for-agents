# Q207  SINQ: Sinkhorn-Normalized Quantization for Calibration-Free Low-Precision LLM Weights

table(5, "Table 1", [
    {"model":"Qwen3-1.7B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-1.7B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-1.7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-14B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-32B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"Original (BF16)","format":"BF16"}, "3.44 16.67 19.21 29.54 8.64 12.01 65.52 7.60 10.77"),
    ({"weight_bits":"3","method":"RTN†","group_size":"64","calibration":"Calibration-free"}, "1.28 32.43 31.10 9.23 10.50 14.88 17.61 30.78 35.83"),
    ({"weight_bits":"3","method":"Hadamard + RTN†","group_size":"64","calibration":"Calibration-free"}, "1.28 32.40 31.07 9.23 10.60 15.10 17.61 11.26 14.83"),
    ({"weight_bits":"3","method":"HQQ","group_size":"64","calibration":"Calibration-free"}, "1.28 32.10 30.54 9.23 10.73 14.39 17.62 9.09 12.58"),
    ({"weight_bits":"3","method":"SINQ","group_size":"64","calibration":"Calibration-free"}, "1.28 22.39 24.88 9.25 9.33 12.90 17.61 8.79 11.83"),
    ({"weight_bits":"4","method":"RTN†","group_size":"64","calibration":"Calibration-free"}, "1.42 18.74 20.81 10.54 8.95 12.50 20.78 8.92 12.80"),
    ({"weight_bits":"4","method":"Hadamard + RTN†","group_size":"64","calibration":"Calibration-free"}, "1.42 19.10 20.70 10.54 8.85 12.35 20.78 8.28 11.60"),
    ({"weight_bits":"4","method":"HQQ","group_size":"64","calibration":"Calibration-free"}, "1.42 18.96 22.10 10.54 8.78 12.36 20.78 8.62 12.20"),
    ({"weight_bits":"4","method":"SINQ","group_size":"64","calibration":"Calibration-free"}, "1.42 17.14 19.83 10.56 8.76 12.21 20.73 7.74 10.96"),
],
    protocol="Uniform PTQ. Memory includes activations.")

table(7, "Table 2", [
    {"model":"Qwen3-14B","benchmark":"HellaSwag","metric":"Flip rate","unit":"%","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"PIQA","metric":"Flip rate","unit":"%","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"MMLU","metric":"Flip rate","unit":"%","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"Three tasks","metric":"Average flip rate","unit":"%","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"HellaSwag","metric":"Flip rate","unit":"%","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"PIQA","metric":"Flip rate","unit":"%","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"MMLU","metric":"Flip rate","unit":"%","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"Three tasks","metric":"Average flip rate","unit":"%","direction":"lower"},
], [
    ({"weight_bits":"3","method":"RTN†","group_size":"64","calibration":"Calibration-free"}, "8.44 8.60 10.97 9.34 22.84 17.08 10.61 16.84"),
    ({"weight_bits":"3","method":"Hadamard + RTN†","group_size":"64","calibration":"Calibration-free"}, "10.68 10.93 16.21 12.60 19.83 13.17 12.81 15.27"),
    ({"weight_bits":"3","method":"HQQ","group_size":"64","calibration":"Calibration-free"}, "7.99 7.94 14.28 10.07 7.23 9.30 10.98 9.17"),
    ({"weight_bits":"3","method":"SINQ","group_size":"64","calibration":"Calibration-free"}, "5.34 7.02 10.82 7.73 5.54 7.13 10.21 7.63"),
    ({"weight_bits":"4","method":"RTN†","group_size":"64","calibration":"Calibration-free"}, "2.92 4.57 4.89 4.13 4.18 6.31 5.28 5.26"),
    ({"weight_bits":"4","method":"BnB (FP4)","group_size":"64","calibration":"Calibration-free"}, "4.21 5.71 6.72 5.55 12.32 9.14 6.25 9.24"),
    ({"weight_bits":"4","method":"BnB (NF4)","group_size":"64","calibration":"Calibration-free"}, "2.66 3.10 4.70 3.49 3.73 3.48 4.76 3.99"),
    ({"weight_bits":"4","method":"Hadamard + RTN†","group_size":"64","calibration":"Calibration-free"}, "3.63 5.55 4.88 4.69 4.01 6.02 5.32 5.12"),
    ({"weight_bits":"4","method":"HQQ","group_size":"64","calibration":"Calibration-free"}, "2.81 4.35 5.17 4.11 5.83 5.18 4.98 5.33"),
    ({"weight_bits":"4","method":"SINQ","group_size":"64","calibration":"Calibration-free"}, "2.36 3.37 4.65 3.46 2.52 3.59 4.69 3.60"),
    ({"weight_bits":"3","method":"GPTQ","group_size":"64","calibration":"Calibrated"}, "5.18 7.83 11.17 8.06 6.33 8.76 10.25 8.45"),
    ({"weight_bits":"3","method":"Hadamard† + GPTQ","group_size":"64","calibration":"Calibrated"}, "5.14 7.56 11.15 7.95 5.52 8.71 10.08 8.10"),
    ({"weight_bits":"3","method":"A-SINQ","group_size":"64","calibration":"Calibrated"}, "5.13 7.18 10.36 7.56 5.23 7.62 10.15 7.67"),
    ({"weight_bits":"4","method":"GPTQ","group_size":"64","calibration":"Calibrated"}, "2.24 4.13 4.56 3.64 2.78 3.48 4.80 3.69"),
    ({"weight_bits":"4","method":"Hadamard† + GPTQ","group_size":"64","calibration":"Calibrated"}, "2.22 3.54 4.53 3.43 2.70 3.54 4.79 3.68"),
    ({"weight_bits":"4","method":"AWQ","group_size":"64","calibration":"Calibrated"}, "2.23 3.26 4.10 3.20 2.59 4.13 4.44 3.72"),
    ({"weight_bits":"4","method":"A-SINQ","group_size":"64","calibration":"Calibrated"}, "2.20 3.11 4.23 3.18 2.57 3.86 4.38 3.60"),
])

table(7, "Table 3", [
    {"model":"Qwen3-1.7B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-1.7B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-1.7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-14B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-32B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"Original (BF16)","format":"BF16"}, "3.44 16.67 19.21 29.54 8.64 12.01 65.52 7.60 10.77"),
    ({"weight_bits":"4","method":"BnB (FP4)","group_size":"64","calibration":"Calibration-free"}, "1.42 24.05 23.44 10.59 8.88 12.54 20.67 11.93 16.90"),
    ({"weight_bits":"4","method":"BnB (NF4)","group_size":"64","calibration":"Calibration-free"}, "1.42 18.00 20.43 10.59 8.89 12.27 20.67 7.94 11.21"),
    ({"weight_bits":"4","method":"HIGGS (non-uniform)","group_size":"64","calibration":"Calibration-free"}, "1.51 23.98 25.27 10.28 9.13 12.56 19.88 8.02 11.24"),
    ({"weight_bits":"4","method":"SINQ (NF4)","group_size":"64","calibration":"Calibration-free"}, "1.42 16.94 19.83 10.56 8.72 12.13 20.73 7.83 10.97"),
    ({"weight_bits":"4","method":"SINQ (uniform)","group_size":"64","calibration":"Calibration-free"}, "1.42 17.14 19.83 10.56 8.76 12.21 20.73 7.74 10.96"),
])

table(8, "Table 4", [
    {"model":"Qwen3-1.7B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-1.7B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-1.7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-14B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-14B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"Weight-only PTQ","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen3-32B","benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3-32B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"Original (BF16)","format":"BF16"}, "3.44 16.67 19.21 29.54 8.64 12.01 65.52 7.60 10.77"),
    ({"weight_bits":"3","method":"GPTQ","group_size":"64","calibration":"Calibrated"}, "1.26 32.21 31.05 9.28 9.54 13.03 17.70 9.03 12.38"),
    ({"weight_bits":"3","method":"Hadamard† + GPTQ","group_size":"64","calibration":"Calibrated"}, "1.26 24.70 25.37 9.28 9.61 12.92 17.70 8.51 11.63"),
    ({"weight_bits":"3","method":"A-SINQ","group_size":"64","calibration":"Calibrated"}, "1.26 22.30 24.00 8.90 9.31 12.71 16.68 8.45 11.54"),
    ({"weight_bits":"3","method":"SINQ","group_size":"64","calibration":"Calibration-free"}, "1.28 22.39 24.88 9.25 9.33 12.90 17.61 8.79 11.83"),
    ({"weight_bits":"4","method":"GPTQ","group_size":"64","calibration":"Calibrated"}, "1.38 19.70 21.51 10.24 8.81 12.22 19.99 7.80 10.99"),
    ({"weight_bits":"4","method":"Hadamard† + GPTQ","group_size":"64","calibration":"Calibrated"}, "1.38 18.12 20.38 10.24 8.81 12.19 19.99 7.78 10.95"),
    ({"weight_bits":"4","method":"AWQ","group_size":"64","calibration":"Calibrated"}, "1.38 16.90 19.95 10.25 8.78 12.24 20.00 7.79 10.96"),
    ({"weight_bits":"4","method":"A-SINQ","group_size":"64","calibration":"Calibrated"}, "1.38 16.67 19.73 10.21 8.71 12.13 19.83 7.78 10.93"),
    ({"weight_bits":"4","method":"SINQ","group_size":"64","calibration":"Calibration-free"}, "1.42 17.14 19.83 10.58 8.76 12.21 20.73 7.74 10.96"),
])

coverage("Tables 1–4 include memory, perplexity and flip rates. Daggers identify the authors’ implementations. Timing measurements and the appendix remain outside this extraction.")
