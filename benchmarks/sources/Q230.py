# Q230  TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization

table(7, "Table 1", [
    {"model":"LLaMA3 3B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA3 3B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA3 8B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3 4B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen3 4B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3 8B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3 14B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen3 14B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen3 32B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen3 32B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
], [
    ({"weight_bits":"16","activation_bits":"16","method":"W16A16"}, "66.2 10.7 73.5 8.6 66.8 13.7 71.6 9.7 74.2 8.6 75.2 7.6"),
    ({"weight_bits":"4","activation_bits":"16","method":"RTN"}, "60.9 18.8 71.2 10.5 63.3 17.6 68.1 12.0 70.3 9.9 68.1 12.7"),
    ({"weight_bits":"4","activation_bits":"16","method":"GPTQ"}, "61.7 15.2 72.4 9.0 64.3 14.5 69.7 10.3 72.7 9.2 73.5 8.3"),
    ({"weight_bits":"4","activation_bits":"16","method":"AWQ"}, "63.1 12.7 72.6 10.3 64.4 16.6 72.3 10.5 69.8 9.6 73.8 8.2"),
    ({"weight_bits":"4","activation_bits":"8","method":"RTN"}, "60.7 29.0 71.0 10.6 58.8 30.6 64.4 12.3 68.3 11.9 67.4 13.6"),
    ({"weight_bits":"4","activation_bits":"8","method":"SmoothQuant"}, "59.8 288.5 60.4 13.3 59.9 22.6 63.8 12.5 68.1 11.8 67.1 13.0"),
    ({"weight_bits":"4","activation_bits":"8","method":"QuaRot"}, "62.3 12.4 70.6 11.0 60.9 16.7 67.1 12.9 70.7 11.4 71.0 11.8"),
    ({"weight_bits":"4","activation_bits":"8","method":"SpinQuant"}, "64.9 11.5 72.0 9.0 65.1 19.8 69.9 12.4 72.5 11.0 73.1 10.9"),
    ({"weight_bits":"4","activation_bits":"8","method":"FlatQuant"}, "66.9 10.7 72.5 9.8 64.4 19.4 69.9 12.0 73.4 10.6 74.4 9.8"),
    ({"weight_bits":"4","activation_bits":"8","method":"TwinQuant"}, "65.4 10.8 72.8 8.9 65.6 18.3 70.8 11.5 73.5 10.5 74.3 9.9"),
    ({"weight_bits":"4","activation_bits":"4","method":"RTN"}, "43.2 741.9 40.4 92.9 41.5 8791 40.1 4392 42.1 18749 45.4 1796"),
    ({"weight_bits":"4","activation_bits":"4","method":"SmoothQuant"}, "44.7 372.3 52.8 19.4 40.1 9910 40.1 3360.1 41.3 21675 44.4 1806"),
    ({"weight_bits":"4","activation_bits":"4","method":"QuaRot"}, "53.4 26.9 67.4 13.1 56.6 21.5 63.4 24.5 67.2 18.2 67.4 15.6"),
    ({"weight_bits":"4","activation_bits":"4","method":"SpinQuant"}, "63.6 11.9 69.4 9.5 64.0 21.7 68.3 14.8 71.2 13.0 72.0 12.1"),
    ({"weight_bits":"4","activation_bits":"4","method":"SVDQuant"}, "64.7 11.7 68.2 12.5 63.9 20.5 68.8 14.9 71.4 12.8 72.2 11.6"),
    ({"weight_bits":"4","activation_bits":"4","method":"FlatQuant"}, "65.5 11.3 70.1 11.0 64.1 20.0 69.3 13.4 73.1 11.4 72.8 11.0"),
    ({"weight_bits":"4","activation_bits":"4","method":"TwinQuant"}, "65.6 11.1 70.9 9.4 65.0 18.6 70.2 13.2 72.8 11.8 73.3 10.4"),
])

coverage("Table 1 covers all four precision panels across six models. Additional comparisons, ablations and appendix results remain outside this extraction.")
