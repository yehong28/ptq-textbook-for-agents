# arXiv | 2611.20384

table(
    20, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-c, ARC-e, PIQA, WinoGrande, HellaSwag and BoolQ","metric": "Average zero-shot accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"model": "Llama-2-7B","method": "BF16"}, "5.47 0.7038"),
        ({"model": "Llama-3-8B","method": "BF16"}, "6.14 0.7442"),
        ({"model": "Qwen3-8B","method": "BF16"}, "9.73 0.7403"),
        ({"model": "Qwen3-14B","method": "BF16"}, "8.65 0.7736"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama-2-7B","format": "W4G128","group_size": "128"}, "5.89 0.6918"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama-2-7B","format": "W4 per-ch"}, "6.17 0.6816"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama-2-7B","format": "W3G128","group_size": "128"}, "6.80 0.6359"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama-2-7B","format": "W3 per-ch"}, "27.74 0.5020"),
        ({"method": "JointQ","weight_bits": "4","model": "Llama-2-7B","format": "W4G128","group_size": "128"}, "5.67 0.6914"),
        ({"method": "JointQ","weight_bits": "4","model": "Llama-2-7B","format": "W4 per-ch"}, "5.96 0.6836"),
        ({"method": "JointQ","weight_bits": "3","model": "Llama-2-7B","format": "W3G128","group_size": "128"}, "6.78 0.6610"),
        ({"method": "JointQ","weight_bits": "3","model": "Llama-2-7B","format": "W3 per-ch"}, "7.98 0.6032"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama-3-8B","format": "W4G128","group_size": "128"}, "14.09 0.7248"),
        ({"method": "GPTQ","weight_bits": "4","model": "Llama-3-8B","format": "W4 per-ch"}, "399.02 0.5960"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama-3-8B","format": "W3G128","group_size": "128"}, "57.69 0.5036"),
        ({"method": "GPTQ","weight_bits": "3","model": "Llama-3-8B","format": "W3 per-ch"}, "3381.46 0.3732"),
        ({"method": "JointQ","weight_bits": "4","model": "Llama-3-8B","format": "W4G128","group_size": "128"}, "6.65 0.7426"),
        ({"method": "JointQ","weight_bits": "4","model": "Llama-3-8B","format": "W4 per-ch"}, "7.41 0.7247"),
        ({"method": "JointQ","weight_bits": "3","model": "Llama-3-8B","format": "W3G128","group_size": "128"}, "8.75 0.7060"),
        ({"method": "JointQ","weight_bits": "3","model": "Llama-3-8B","format": "W3 per-ch"}, "13.09 0.6606"),
        ({"method": "GPTQ","weight_bits": "4","model": "Qwen3-8B","format": "W4G128","group_size": "128"}, "10.33 0.7323"),
        ({"method": "GPTQ","weight_bits": "4","model": "Qwen3-8B","format": "W4 per-ch"}, "11.04 0.7114"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-8B","format": "W3G128","group_size": "128"}, "11.75 0.6919"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-8B","format": "W3 per-ch"}, "19.55 0.5449"),
        ({"method": "JointQ","weight_bits": "4","model": "Qwen3-8B","format": "W4G128","group_size": "128"}, "10.17 0.7336"),
        ({"method": "JointQ","weight_bits": "4","model": "Qwen3-8B","format": "W4 per-ch"}, "10.71 0.7240"),
        ({"method": "JointQ","weight_bits": "3","model": "Qwen3-8B","format": "W3G128","group_size": "128"}, "11.50 0.7250"),
        ({"method": "JointQ","weight_bits": "3","model": "Qwen3-8B","format": "W3 per-ch"}, "22.11 0.6686"),
        ({"method": "GPTQ","weight_bits": "4","model": "Qwen3-14B","format": "W4G128","group_size": "128"}, "8.85 0.7709"),
        ({"method": "GPTQ","weight_bits": "4","model": "Qwen3-14B","format": "W4 per-ch"}, "9.11 0.7525"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-14B","format": "W3G128","group_size": "128"}, "10.07 0.7356"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-14B","format": "W3 per-ch"}, "13.84 0.6089"),
        ({"method": "JointQ","weight_bits": "4","model": "Qwen3-14B","format": "W4G128","group_size": "128"}, "8.89 0.7699"),
        ({"method": "JointQ","weight_bits": "4","model": "Qwen3-14B","format": "W4 per-ch"}, "9.40 0.7710"),
        ({"method": "JointQ","weight_bits": "3","model": "Qwen3-14B","format": "W3G128","group_size": "128"}, "9.91 0.7472"),
        ({"method": "JointQ","weight_bits": "3","model": "Qwen3-14B","format": "W3 per-ch"}, "18.92 0.7203"),
    ],

)

table(
    25, "Table 4",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-c, ARC-e, PIQA, WinoGrande, HellaSwag and BoolQ","metric": "Average zero-shot accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "BF16","model": "Llama-2-7B"}, "5.47 0.7038"),
        ({"method": "GPTQ","weight_bits": "2","model": "Llama-2-7B","group_size": "32"}, "583.21 0.3607"),
        ({"method": "JointQ","weight_bits": "2","model": "Llama-2-7B","group_size": "32"}, "26.33 0.4927"),
        ({"method": "BF16","model": "Llama-3-8B"}, "6.14 0.7442"),
        ({"method": "GPTQ","weight_bits": "2","model": "Llama-3-8B","group_size": "32"}, "195282.65 0.3682"),
        ({"method": "JointQ","weight_bits": "2","model": "Llama-3-8B","group_size": "32"}, "108.77 0.4866"),
        ({"method": "BF16","model": "Qwen3-8B"}, "9.73 0.7403"),
        ({"method": "GPTQ","weight_bits": "2","model": "Qwen3-8B","group_size": "32"}, "147.46 0.4063"),
        ({"method": "JointQ","weight_bits": "2","model": "Qwen3-8B","group_size": "32"}, "45.98 0.5755"),
        ({"method": "BF16","model": "Qwen3-14B"}, "8.65 0.7736"),
        ({"method": "GPTQ","weight_bits": "2","model": "Qwen3-14B","group_size": "32"}, "23.93 0.5094"),
        ({"method": "JointQ","weight_bits": "2","model": "Qwen3-14B","group_size": "32"}, "20.78 0.6200"),
    ],

)

coverage("Extracted Table 1 (p. 20), Table 4 (p. 25). Model-level accuracy and perplexity for all principal bit settings. Win counts, staged ablations and calibration time are omitted. Other tables, figures and appendix results remain outside this extraction.")
