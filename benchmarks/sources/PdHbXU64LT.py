# PdHbXU64LT  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"model":"Llama-3 8B"},
    {"model":"Qwen3 14B"},
    {"model":"Llama-3 70B"},
], [
    ({"method":"FP"}, "66.19 71.24 72.92"),
],
    benchmark="Ten tasks",
    metric="Average accuracy",
    unit="%",
    direction="higher",
    shots="0",
    protocol="QuaRot rotation")

table(7, "Table 1", [
    {"model":"Llama-3 8B","weight_bits":"4","activation_bits":"16"},
    {"model":"Llama-3 8B","weight_bits":"4","activation_bits":"4"},
    {"model":"Llama-3 8B","weight_bits":"3","activation_bits":"4"},
    {"model":"Llama-3 8B","weight_bits":"2","activation_bits":"4"},
    {"model":"Qwen3 14B","weight_bits":"4","activation_bits":"16"},
    {"model":"Qwen3 14B","weight_bits":"4","activation_bits":"4"},
    {"model":"Llama-3 70B","weight_bits":"4","activation_bits":"4"},
], [
    ({"method":"RTN"}, "61.78 53.33 36.41 30.18 68.03 64.97 32.78"),
    ({"method":"RTN + ReQuant"}, "64.04 61.94 58.26 37.86 70.54 67.61 66.93"),
    ({"method":"AWQ"}, "63.99 53.72 35.53 31.44 69.17 65.35 47.53"),
    ({"method":"AWQ + ReQuant"}, "64.81 59.27 56.25 34.08 70.46 67.64 66.39"),
    ({"method":"GPTQ"}, "65.22 61.29 57.10 35.88 70.52 67.95 58.09"),
    ({"method":"GPTQ + ReQuant"}, "65.55 61.82 58.61 41.00 70.69 68.03 66.07"),
    ({"method":"GPTAQ"}, "65.50 61.97 58.65 40.90 70.49 67.02 66.20"),
    ({"method":"GPTAQ + ReQuant"}, "65.76 62.38 58.71 41.91 70.53 67.53 67.01"),
],
    benchmark="Ten tasks",
    metric="Average accuracy",
    unit="%",
    direction="higher",
    shots="0",
    protocol="QuaRot rotation")

table(9, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Top-20 KL divergence","direction":"lower"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"UltraChat-2k","metric":"Top-20 KL divergence","direction":"lower"},
    {"benchmark":"UltraChat-2k","metric":"Perplexity","direction":"lower"},
    {"benchmark":"NuminaMath","metric":"Top-20 KL divergence","direction":"lower"},
    {"benchmark":"NuminaMath","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Ten tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Quantization","metric":"Time","direction":"lower","unit":"min"},
], [
    ({"method":"FlexRound","model":"Llama-2 7B"}, "0.034 5.65 0.029 3.09 0.041 3.26 60.65 150.67"),
    ({"method":"RTN+QuaRot+ReQuant","model":"Llama-2 7B"}, "0.020 5.59 0.019 3.06 0.021 3.22 60.69 95.72"),
    ({"method":"GPTQ+QuaRot+ReQuant","model":"Llama-2 7B"}, "0.016 5.57 0.016 3.05 0.018 3.20 60.96 70.00"),
    ({"method":"FlexRound","model":"Llama-3 8B"}, "0.075 6.69 0.067 3.73 0.081 2.97 65.08 179.50"),
    ({"method":"FlexRound+QuaRot","model":"Llama-3 8B"}, "0.048 6.47 0.039 3.58 0.044 2.84 65.24 188.50"),
    ({"method":"RTN+QuaRot+ReQuant","model":"Llama-3 8B"}, "0.079 6.71 0.063 3.70 0.068 2.91 64.04 81.80"),
    ({"method":"GPTQ+QuaRot+ReQuant","model":"Llama-3 8B"}, "0.049 6.49 0.036 3.59 0.041 2.84 65.55 94.05"),
],
    weight_bits="4",
    activation_bits="16",
    hardware="RTX PRO 6000",
    notes="ReQuant T = 8 for Llama-2 RTN and 4 otherwise, K = 2. Llama-3 quality entries are reused by the paper.")

table(9, "Table 3", [
    {"benchmark":"WikiText-2","metric":"Top-20 KL divergence","direction":"lower"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"UltraChat-2k","metric":"Top-20 KL divergence","direction":"lower"},
    {"benchmark":"UltraChat-2k","metric":"Perplexity","direction":"lower"},
    {"benchmark":"NuminaMath","metric":"Top-20 KL divergence","direction":"lower"},
    {"benchmark":"NuminaMath","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Ten tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Quantization","metric":"Time","direction":"lower","unit":"min"},
], [
    ({"method":"GPTQ+QuaRot","protocol":"T = 0"}, "0.075 4.53 0.041 3.98 0.043 2.49 75.00 441.09"),
    ({"method":"GPTQ+QuaRot+ReQuant","protocol":"T = 4"}, "0.064 4.53 0.035 4.12 0.040 2.53 75.35 695.28"),
    ({"method":"RTN+QuaRot+ReQuant","protocol":"T = 4"}, "0.083 4.60 0.045 4.13 0.049 2.53 74.95 321.27"),
    ({"method":"RTN+QuaRot+ReQuant","protocol":"T = 8"}, "0.079 4.58 0.044 4.16 0.048 2.52 74.58 624.92"),
],
    model="Qwen3-235B-A22B",
    weight_bits="4",
    hardware="8×H200")

coverage("Tables 1–3 report accuracy, KL, perplexity and timing. The repeated FP references in Table 1 are recorded once per model. Task and corpus appendices are excluded.")
