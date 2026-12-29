# DIQey66k9W  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Normalized accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Exact match","unit":"%","direction":"higher"},
    {"benchmark":"TruthfulQA-Gen","metric":"ROUGE-L","unit":"%","direction":"higher"},
    {"benchmark":"MBPP","metric":"Pass@1","unit":"%","direction":"higher"},
], [
    ({"model":"LLaMA-MoE-3.5B","method":"FP16","effective_bits":"16","calibration":"–"}, "10.48 72.56 54.20 27.44 4.32 24.96 8.00"),
    ({"model":"LLaMA-MoE-3.5B","method":"GPTQ","effective_bits":"4","calibration":"128×2K"}, "10.69 72.93 53.32 26.71 4.01 25.33 6.80"),
    ({"model":"LLaMA-MoE-3.5B","method":"MxMoE","effective_bits":"4","calibration":"128×4K"}, "11.51 69.26 52.13 25.62 3.18 24.60 5.40"),
    ({"model":"LLaMA-MoE-3.5B","method":"MoEQuant","effective_bits":"4","calibration":"128×512"}, "10.71 71.19 53.36 26.07 3.41 24.84 7.00"),
    ({"model":"LLaMA-MoE-3.5B","method":"MoQE","effective_bits":"4","calibration":"0"}, "10.92 65.81 43.50 24.47 3.71 24.84 5.40"),
    ({"model":"LLaMA-MoE-3.5B","method":"IncMoE","effective_bits":"4","calibration":"0"}, "10.75 71.74 52.62 25.89 4.09 26.19 7.00"),
    ({"model":"Mixtral-8×7B","method":"FP16","effective_bits":"16","calibration":"–"}, "5.34 86.02 84.26 68.40 59.96 43.45 48.40"),
    ({"model":"Mixtral-8×7B","method":"GPTQ","effective_bits":"4","calibration":"128×2K"}, "5.60 85.54 84.11 67.48 55.04 41.00 46.60"),
    ({"model":"Mixtral-8×7B","method":"MxMoE","effective_bits":"4","calibration":"128×4K"}, "5.71 85.56 83.42 67.62 55.48 41.25 45.40"),
    ({"model":"Mixtral-8×7B","method":"MoEQuant","effective_bits":"4","calibration":"128×512"}, "5.79 84.49 83.88 67.51 56.17 41.24 46.60"),
    ({"model":"Mixtral-8×7B","method":"MoQE","effective_bits":"4","calibration":"0"}, "8.26 82.14 80.06 60.32 29.72 28.15 30.20"),
    ({"model":"Mixtral-8×7B","method":"IncMoE","effective_bits":"4","calibration":"0"}, "5.68 85.44 83.85 67.14 56.33 41.49 47.00"),
    ({"model":"Qwen3-30B-A3B","method":"FP16","effective_bits":"16","calibration":"–"}, "11.57 88.53 59.55 77.70 85.82 39.05 71.80"),
    ({"model":"Qwen3-30B-A3B","method":"GPTQ","effective_bits":"4","calibration":"128×2K"}, "11.93 88.38 58.73 76.99 81.65 38.43 68.20"),
    ({"model":"Qwen3-30B-A3B","method":"MxMoE","effective_bits":"4","calibration":"128×4K"}, "11.87 88.50 58.93 77.27 87.49 41.62 69.60"),
    ({"model":"Qwen3-30B-A3B","method":"MoEQuant","effective_bits":"4","calibration":"128×512"}, "11.83 88.38 58.91 76.76 89.31 39.53 69.20"),
    ({"model":"Qwen3-30B-A3B","method":"MoQE","effective_bits":"4","calibration":"0"}, "21.52 87.19 50.16 70.60 84.84 40.64 63.60"),
    ({"model":"Qwen3-30B-A3B","method":"IncMoE","effective_bits":"4","calibration":"0"}, "12.03 88.65 58.97 77.12 87.87 44.92 70.00"),
],
    notes="Bits for IncMoE denote average executed expert-weight precision. Calibration is sequences × tokens per sequence.")

table(8, "Table 2", [
    {"model":"LLaMA-MoE-3.5B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-MoE-3.5B","benchmark":"GSM8K","metric":"Exact match","unit":"%","direction":"higher"},
    {"model":"LLaMA-MoE-3.5B","benchmark":"Six tasks","metric":"Mean score","direction":"higher","unit":"%"},
    {"model":"Mixtral-8×7B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Mixtral-8×7B","benchmark":"GSM8K","metric":"Exact match","unit":"%","direction":"higher"},
    {"model":"Mixtral-8×7B","benchmark":"Six tasks","metric":"Mean score","direction":"higher","unit":"%"},
], [
    ({"method":"FP16","effective_bits":"16"}, "10.48 4.32 31.91 5.34 59.96 65.08"),
    ({"method":"IncMoE, 4 bits","effective_bits":"4"}, "10.75 4.09 31.26 5.68 56.33 63.54"),
    ({"method":"IncMoE, 5 bits","effective_bits":"5"}, "10.64 4.32 31.72 5.49 57.61 64.31"),
    ({"method":"IncMoE, 6 bits","effective_bits":"6"}, "10.56 4.77 32.24 5.36 59.13 65.04"),
],
    notes="Executed precision budget for IncMoE.")

coverage("Tables 1 and 2 include quality across three models and dynamic precision scaling on two. Table 3 does not unambiguously label the tested model. Other analyses are excluded.")
