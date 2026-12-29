# 2407.10960  Fast Matrix Multiplications for Lookup Table-Quantized LLMs

table(9, "Table 2", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"LLM Eval","metric":"Reported score","direction":"higher"},
], [
    ({"method":"Unquantized","model":"LLaMA3-8B"}, "6.1 8.9 68.6"),
])

table(9, "Table 2", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower","weight_bits":"4"},
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower","weight_bits":"3"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","weight_bits":"4"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","weight_bits":"3"},
    {"benchmark":"LLM Eval","metric":"Reported score","direction":"higher","weight_bits":"4"},
    {"benchmark":"LLM Eval","metric":"Reported score","direction":"higher","weight_bits":"3"},
], [
    ({"model":"LLaMA3-8B","method":"RTN"}, "6.7 9.7 12.2 16.6 67.8 58.7"),
    ({"model":"LLaMA3-8B","method":"GPTQ"}, "6.5 9.6 9.4 11.7 67.8 60.6"),
    ({"model":"LLaMA3-8B","method":"AWQ"}, "6.6 8.2 9.4 11.5 68.2 64.8"),
    ({"model":"LLaMA3-8B","method":"OmniQuant"}, "6.6 8.4 10.1 13.5 68.3 62.4"),
    ({"model":"LLaMA3-8B","method":"NF"}, "6.6 9.2 9.5 13.0 68.0 62.3"),
    ({"model":"LLaMA3-8B","method":"NF + AWQ"}, "6.5 8.0 9.3 11.5 67.8 65.1"),
    ({"model":"LLaMA3-8B","method":"NF (learned)"}, "6.2 7.5 9.5 11.7 67.9 63.7"),
])

table(9, "Table 2", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"LLM Eval","metric":"Reported score","direction":"higher"},
], [
    ({"method":"Unquantized","model":"LLaMA3-70B"}, "2.9 6.7 75.3"),
])

table(9, "Table 2", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower","weight_bits":"4"},
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower","weight_bits":"3"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","weight_bits":"4"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","weight_bits":"3"},
    {"benchmark":"LLM Eval","metric":"Reported score","direction":"higher","weight_bits":"4"},
    {"benchmark":"LLM Eval","metric":"Reported score","direction":"higher","weight_bits":"3"},
], [
    ({"model":"LLaMA3-70B","method":"RTN"}, "3.6 11.6 7.9 17.1 74.0 65.3"),
    ({"model":"LLaMA3-70B","method":"GPTQ"}, "3.4 5.3 7.0 8.6 74.8 71.3"),
    ({"model":"LLaMA3-70B","method":"AWQ"}, "3.3 4.7 7.0 7.9 74.8 73.7"),
    ({"model":"LLaMA3-70B","method":"OmniQuant"}, "3.3 5.4 7.5 9.3 74.2 70.2"),
    ({"model":"LLaMA3-70B","method":"NF"}, "3.4 8.7 7.6 16.7 74.0 64.3"),
    ({"model":"LLaMA3-70B","method":"NF + AWQ"}, "3.2 4.6 6.9 7.8 75.2 73.8"),
    ({"model":"LLaMA3-70B","method":"NF (learned)"}, "3.1 5.2 7.2 10.1 74.4 66.4"),
])

coverage("Table 2 includes WikiText2, C4 and LLM Eval results for both LLaMA3 sizes. Configuration-specific speed and memory in Table 1 are excluded.")
