# ICLR | RhoXdIJKzZ

table(
    7, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"model": "OPT-1.3B","method": "FP16","format": "A16"}, "14.63 14.72"),
        ({"model": "OPT-1.3B","method": "SpikeQuant","format": "(4&5)"}, "16.38 16.56"),
        ({"model": "OPT-1.3B","method": "Kirin","format": "(4&8)"}, "16.33 16.26"),
        ({"model": "OPT-1.3B","method": "QuantaSpike","format": "(4&5)"}, "16.38 16.34"),
        ({"model": "OPT-2.7B","method": "FP16","format": "A16"}, "12.47 13.17"),
        ({"model": "OPT-2.7B","method": "SpikeQuant","format": "(4&5)"}, "13.15 13.91"),
        ({"model": "OPT-2.7B","method": "Kirin","format": "(4&8)"}, "12.89 13.72"),
        ({"model": "OPT-2.7B","method": "QuantaSpike","format": "(4&5)"}, "12.76 13.79"),
        ({"model": "Llama-2-7B","method": "FP16","format": "A16"}, "5.68 7.08"),
        ({"model": "Llama-2-7B","method": "SpikeLLM","format": "(4&8)"}, "11.36 15.87"),
        ({"model": "Llama-2-7B","method": "SpikeQuant","format": "(4&5)"}, "5.80 7.33"),
        ({"model": "Llama-2-7B","method": "Kirin","format": "(4&8)"}, "5.71 7.25"),
        ({"model": "Llama-2-7B","method": "QuantaSpike","format": "(4&5)"}, "5.78 7.23"),
        ({"model": "Llama-2-13B","method": "FP16","format": "A16"}, "4.88 6.46"),
        ({"model": "Llama-2-13B","method": "SpikeLLM","format": "(4&8)"}, "9.71 12.10"),
        ({"model": "Llama-2-13B","method": "SpikeQuant","format": "(4&5)"}, "5.04 6.65"),
        ({"model": "Llama-2-13B","method": "Kirin","format": "(4&8)"}, "5.03 6.61"),
        ({"model": "Llama-2-13B","method": "QuantaSpike","format": "(4&5)"}, "5.11 6.61"),
    ],

)

table(
    8, "Table 3",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ZS Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","model": "Llama-3-8B"}, "6.14 72.73"),
        ({"method": "Uniform","model": "Llama-3-8B"}, "6.88 71.34"),
        ({"method": "AWQ","model": "Llama-3-8B"}, "6.55 71.33"),
        ({"method": "GPTQ","model": "Llama-3-8B"}, "7.26 70.14"),
        ({"method": "QuantaSpike","model": "Llama-3-8B"}, "6.98 71.25"),
        ({"method": "FP16","model": "Qwen3-8B"}, "9.71 71.58"),
        ({"method": "Uniform","model": "Qwen3-8B"}, "10.08 70.01"),
        ({"method": "AWQ","model": "Qwen3-8B"}, "10.08 70.66"),
        ({"method": "GPTQ","model": "Qwen3-8B"}, "10.23 70.59"),
        ({"method": "QuantaSpike","model": "Qwen3-8B"}, "10.04 69.41"),
    ],

)

coverage("Extracted Table 1 (p. 7), Table 3 (p. 8). Table 1 preserves activation format pairs as printed. Its timestep row, the scrambled multi-task Table 2 and ablation results are omitted. Other tables, figures and appendix results remain outside this extraction.")
