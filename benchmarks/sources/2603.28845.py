# arXiv | 2603.28845

table(
    22, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP","model": "Llama-3-8B"}, "6.14 0.715"),
        ({"model": "Llama-3-8B","method": "Uniform","format": "4b/128","effective_bits": "4.16","group_size": "128"}, "9.53 0.697"),
        ({"model": "Llama-3-8B","method": "Uniform","format": "4b/ch","effective_bits": "4.00"}, "383.26 0.595"),
        ({"model": "Llama-3-8B","method": "Naive","format": "4b/128","effective_bits": "4.16","group_size": "128"}, "10.28 0.691"),
        ({"model": "Llama-3-8B","method": "Naive","format": "4b/ch","effective_bits": "4.00"}, "10.95 0.682"),
        ({"model": "Llama-3-8B","method": "Act.-aware","format": "4b/128","effective_bits": "4.16","group_size": "128"}, "6.85 0.702"),
        ({"model": "Llama-3-8B","method": "Act.-aware","format": "4b/ch","effective_bits": "4.00"}, "7.04 0.701"),
        ({"method": "FP","model": "Qwen3-8B"}, "9.72 0.707"),
        ({"model": "Qwen3-8B","method": "Uniform","format": "4b/128","effective_bits": "4.16","group_size": "128"}, "10.92 0.706"),
        ({"model": "Qwen3-8B","method": "Uniform","format": "4b/ch","effective_bits": "4.00"}, "10.65 0.679"),
        ({"model": "Qwen3-8B","method": "Naive","format": "4b/128","effective_bits": "4.16","group_size": "128"}, "10.95 0.705"),
        ({"model": "Qwen3-8B","method": "Naive","format": "4b/ch","effective_bits": "4.00"}, "11.11 0.702"),
        ({"model": "Qwen3-8B","method": "Act.-aware","format": "4b/128","effective_bits": "4.16","group_size": "128"}, "10.25 0.700"),
        ({"model": "Qwen3-8B","method": "Act.-aware","format": "4b/ch","effective_bits": "4.00"}, "10.56 0.693"),
    ],

)

table(
    23, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP","model": "Llama-3-8B"}, "6.14 0.715"),
        ({"model": "Llama-3-8B","method": "Base","format": "4b/128","weight_bits": "4","group_size": "128"}, "12.66 0.697"),
        ({"model": "Llama-3-8B","method": "Base","format": "4b/ch","weight_bits": "4"}, "665.94 0.533"),
        ({"model": "Llama-3-8B","method": "Base","format": "3b/128","weight_bits": "3","group_size": "128"}, "45.22 0.521"),
        ({"model": "Llama-3-8B","method": "Base","format": "3b/ch","weight_bits": "3"}, "1721.06 0.386"),
        ({"model": "Llama-3-8B","method": "QEP","format": "4b/128","weight_bits": "4","group_size": "128"}, "6.66 0.710"),
        ({"model": "Llama-3-8B","method": "QEP","format": "4b/ch","weight_bits": "4"}, "7.67 0.688"),
        ({"model": "Llama-3-8B","method": "QEP","format": "3b/128","weight_bits": "3","group_size": "128"}, "8.95 0.634"),
        ({"model": "Llama-3-8B","method": "QEP","format": "3b/ch","weight_bits": "3"}, "17.93 0.496"),
        ({"model": "Llama-3-8B","method": "Submodule","format": "4b/128","weight_bits": "4","group_size": "128"}, "6.59 0.709"),
        ({"model": "Llama-3-8B","method": "Submodule","format": "4b/ch","weight_bits": "4"}, "7.33 0.703"),
        ({"model": "Llama-3-8B","method": "Submodule","format": "3b/128","weight_bits": "3","group_size": "128"}, "8.54 0.640"),
        ({"model": "Llama-3-8B","method": "Submodule","format": "3b/ch","weight_bits": "3"}, "22.40 0.482"),
    ],

)

table(
    24, "Table 3",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP","model": "Llama-3-8B"}, "6.14 0.715"),
        ({"model": "Llama-3-8B","method": "GPTQ","format": "4b/128","weight_bits": "4","group_size": "128"}, "12.66 0.697"),
        ({"model": "Llama-3-8B","method": "GPTQ","format": "4b/ch","weight_bits": "4"}, "665.94 0.533"),
        ({"model": "Llama-3-8B","method": "GPTQ","format": "3b/128","weight_bits": "3","group_size": "128"}, "45.22 0.521"),
        ({"model": "Llama-3-8B","method": "GPTQ","format": "3b/ch","weight_bits": "3"}, "1721.06 0.386"),
        ({"model": "Llama-3-8B","method": "JointQ","format": "4b/128","weight_bits": "4","group_size": "128"}, "6.67 0.705"),
        ({"model": "Llama-3-8B","method": "JointQ","format": "4b/ch","weight_bits": "4"}, "8.46 0.676"),
        ({"model": "Llama-3-8B","method": "JointQ","format": "3b/128","weight_bits": "3","group_size": "128"}, "9.26 0.650"),
        ({"model": "Llama-3-8B","method": "JointQ","format": "3b/ch","weight_bits": "3"}, "21.15 0.583"),
        ({"method": "FP","model": "Qwen3-8B"}, "9.72 0.707"),
        ({"model": "Qwen3-8B","method": "GPTQ","format": "4b/128","weight_bits": "4","group_size": "128"}, "10.29 0.697"),
        ({"model": "Qwen3-8B","method": "GPTQ","format": "4b/ch","weight_bits": "4"}, "10.97 0.672"),
        ({"model": "Qwen3-8B","method": "GPTQ","format": "3b/128","weight_bits": "3","group_size": "128"}, "11.71 0.654"),
        ({"model": "Qwen3-8B","method": "GPTQ","format": "3b/ch","weight_bits": "3"}, "20.21 0.496"),
        ({"model": "Qwen3-8B","method": "JointQ","format": "4b/128","weight_bits": "4","group_size": "128"}, "10.29 0.695"),
        ({"model": "Qwen3-8B","method": "JointQ","format": "4b/ch","weight_bits": "4"}, "11.33 0.660"),
        ({"model": "Qwen3-8B","method": "JointQ","format": "3b/128","weight_bits": "3","group_size": "128"}, "12.38 0.668"),
        ({"model": "Qwen3-8B","method": "JointQ","format": "3b/ch","weight_bits": "3"}, "42.10 0.506"),
        ({"method": "FP","model": "Qwen3-14B"}, "8.64 0.739"),
        ({"model": "Qwen3-14B","method": "GPTQ","format": "4b/128","weight_bits": "4","group_size": "128"}, "8.85 0.736"),
        ({"model": "Qwen3-14B","method": "GPTQ","format": "4b/ch","weight_bits": "4"}, "9.15 0.720"),
        ({"model": "Qwen3-14B","method": "GPTQ","format": "3b/128","weight_bits": "3","group_size": "128"}, "10.10 0.698"),
        ({"model": "Qwen3-14B","method": "GPTQ","format": "3b/ch","weight_bits": "3"}, "13.72 0.581"),
        ({"model": "Qwen3-14B","method": "JointQ","format": "4b/128","weight_bits": "4","group_size": "128"}, "8.88 0.739"),
        ({"model": "Qwen3-14B","method": "JointQ","format": "4b/ch","weight_bits": "4"}, "9.96 0.723"),
        ({"model": "Qwen3-14B","method": "JointQ","format": "3b/128","weight_bits": "3","group_size": "128"}, "9.99 0.701"),
        ({"model": "Qwen3-14B","method": "JointQ","format": "3b/ch","weight_bits": "3"}, "23.55 0.651"),
    ],

)

table(
    25, "Table 4",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"model": "Qwen3-0.6B","method": "DBF","effective_bits": "1.00"}, "43.07 0.412"),
        ({"model": "Qwen3-0.6B","method": "MDBF","effective_bits": "1.00"}, "34.45 0.426"),
        ({"model": "Qwen3-0.6B","method": "DBF","effective_bits": "1.50"}, "30.80 0.435"),
        ({"model": "Qwen3-0.6B","method": "MDBF","effective_bits": "1.50"}, "26.56 0.446"),
        ({"model": "Llama-3.2-1B","method": "DBF","effective_bits": "1.00"}, "21.48 0.465"),
        ({"model": "Llama-3.2-1B","method": "MDBF","effective_bits": "1.00"}, "18.29 0.473"),
        ({"model": "Llama-3.2-1B","method": "DBF","effective_bits": "1.50"}, "16.58 0.491"),
        ({"model": "Llama-3.2-1B","method": "MDBF","effective_bits": "1.50"}, "15.00 0.492"),
        ({"model": "TinyLlama-1.1B","method": "DBF","effective_bits": "1.00"}, "13.57 0.449"),
        ({"model": "TinyLlama-1.1B","method": "MDBF","effective_bits": "1.00"}, "12.29 0.449"),
        ({"model": "TinyLlama-1.1B","method": "DBF","effective_bits": "1.50"}, "10.38 0.491"),
        ({"model": "TinyLlama-1.1B","method": "MDBF","effective_bits": "1.50"}, "9.84 0.490"),
        ({"model": "Llama-2-7B","method": "DBF","effective_bits": "1.00"}, "9.95 0.480"),
        ({"model": "Llama-2-7B","method": "MDBF","effective_bits": "1.00"}, "9.36 0.489"),
        ({"model": "Llama-2-7B","method": "DBF","effective_bits": "1.50"}, "7.34 0.548"),
        ({"model": "Llama-2-7B","method": "MDBF","effective_bits": "1.50"}, "7.17 0.564"),
        ({"model": "Llama-3-8B","method": "DBF","effective_bits": "1.00"}, "14.76 0.505"),
        ({"model": "Llama-3-8B","method": "MDBF","effective_bits": "1.00"}, "13.25 0.518"),
        ({"model": "Llama-3-8B","method": "DBF","effective_bits": "1.50"}, "10.61 0.560"),
        ({"model": "Llama-3-8B","method": "MDBF","effective_bits": "1.50"}, "10.03 0.572"),
    ],

)

coverage("Extracted Table 1 (p. 22), Table 2 (p. 23), Table 3 (p. 24), Table 4 (p. 25). Each table keeps its own shared full-precision reference where supplied. AutoBit reports average precision budgets, while Tables 2 and 3 give quantization formats. Table 4 is the final three-stage pipeline. Other tables, figures and appendix results remain outside this extraction.")
