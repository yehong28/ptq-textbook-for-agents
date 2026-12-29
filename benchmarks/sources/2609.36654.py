# 2609.36654  Replay the Curvature: Accurate and Scalable NVFP4 Quantization

table(8, "Table 1", [
    {"benchmark":"MMLU-Pro","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"CMath","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"MGSM English","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"GPQA-Diamond","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"Seven tasks","metric":"Question-weighted recovery","direction":"higher","unit":"%"},
], [
    ({"method":"BF16","format":"BF16"}, "76.09 92.19 91.80 44.75 92.00 91.46 55.05 100.00"),
    ({"method":"MR-GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "70.99 89.54 87.89 40.75 88.40 91.46 43.43 93.86"),
    ({"method":"GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "73.12 91.36 92.90 41.75 91.20 85.37 45.96 96.69"),
    ({"method":"ScaleSweep","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "73.60 92.12 91.89 41.75 90.00 93.29 47.98 97.28"),
    ({"method":"Four Over Six+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "73.91 90.67 91.53 40.25 89.20 87.80 52.02 97.32"),
    ({"method":"SmoothQuant+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "74.07 90.22 91.53 43.00 89.20 92.68 52.53 97.60"),
    ({"method":"AWQ+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "74.09 91.13 90.71 41.50 92.80 93.29 53.03 97.69"),
    ({"method":"ARCQuant","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "75.17 89.99 89.80 39.75 90.80 90.24 48.48 98.34"),
    ({"method":"SOAR+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "74.55 92.04 92.81 41.25 89.20 92.68 55.05 98.38"),
    ({"method":"Schur Replay (ours)","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "75.40 93.03 92.17 42.25 92.80 92.68 52.53 99.35"),
],
    model="Qwen3.5-397B-A17B",
    protocol="Greedy single sample, temperature 0, top-p 1, up to 8192 generated tokens.")

table(8, "Table 2", [
    {"benchmark":"MMLU-Pro","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"CMath","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"MGSM English","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"GPQA-Diamond","metric":"Pass@1","unit":"%","direction":"higher"},
    {"benchmark":"Seven tasks","metric":"Question-weighted recovery","direction":"higher","unit":"%"},
], [
    ({"method":"BF16","format":"BF16"}, "55.19 93.25 86.61 31.00 92.00 84.15 37.88 100.00"),
    ({"method":"MR-GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "49.33 89.76 85.70 29.75 91.20 84.76 36.87 91.81"),
    ({"method":"GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "54.37 91.81 85.97 29.25 91.20 84.15 42.42 98.67"),
    ({"method":"AWQ+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "54.24 93.18 86.70 32.00 92.80 81.71 39.90 98.85"),
    ({"method":"ScaleSweep","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "54.53 92.72 86.34 31.50 90.00 84.15 38.38 99.03"),
    ({"method":"Four Over Six+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "54.90 91.51 84.70 29.25 90.00 82.32 44.44 99.14"),
    ({"method":"SmoothQuant+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "54.75 91.89 86.98 30.75 92.40 82.93 37.37 99.26"),
    ({"method":"ARCQuant","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "55.44 93.56 83.70 32.50 93.60 82.32 40.40 100.15"),
    ({"method":"SOAR+GPTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "55.68 92.19 85.79 30.00 91.20 81.71 34.34 100.20"),
    ({"method":"Schur Replay (ours)","format":"NVFP4","weight_bits":"4","activation_bits":"4","calibration":"255 science, commonsense and math documents, seed 42"}, "55.93 93.18 86.16 29.25 92.00 83.54 39.90 100.84"),
],
    model="Llama-3.3-70B-Instruct",
    protocol="Greedy single sample, temperature 0, top-p 1, up to 8192 generated tokens.")

coverage("Tables 1 and 2 include all seven task scores and the question-weighted recovery for BF16 and every W4A4 method. Appendix details and plotted tradeoffs are excluded.")
