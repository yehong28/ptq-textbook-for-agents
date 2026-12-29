# JzG7kSpjJk  Published as a conference paper at ICLR 2024

table(7, "Table 3", [
    {"model":"Vicuna-V1.5-7B","benchmark":"MMLU","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Vicuna-V1.5-7B","benchmark":"CSR","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Vicuna-V1.5-13B","benchmark":"MMLU","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Vicuna-V1.5-13B","benchmark":"CSR","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Vicuna-V1.3-33B","benchmark":"MMLU","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Vicuna-V1.3-33B","benchmark":"CSR","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16","weight_bits":"16"}, "50.27 67.45 56.02 69.81 59.22 71.12"),
    ({"method":"AWQ","weight_bits":"3","group_size":"128"}, "45.79 65.4 53.27 68.06 55.3 69.24"),
    ({"method":"RTN","weight_bits":"3","group_size":"128"}, "45.18 65.61 51.61 67.90 53.39 68.75"),
    ({"method":"RTN-ada","weight_bits":"3","group_size":"128"}, "46.25 66.42 51.8 67.92 55.93 69.42"),
    ({"method":"GPTQ","weight_bits":"3","group_size":"128"}, "47.32 64.88 53.11 67.55 55.68 68.08"),
    ({"method":"GPTQ-ada","weight_bits":"3","group_size":"128"}, "47.45 65.7 53.29 67.72 57.08 69.37"),
])

coverage("Table 3 includes all Vicuna MMLU and CSR averages. The separate LLaMA and sensitivity studies remain outside this extraction.")
