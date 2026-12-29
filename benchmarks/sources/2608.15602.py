# 2608.15602  FluxBin: Flexible LUT-based Ultra-low-bit LLM Inference by

table(7, "Table 1", [
    {"benchmark":"End-to-end inference","metric":"Speed","direction":"higher","unit":"tokens/s"},
    {"benchmark":"Wiki","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Easy","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","model":"LLaMA-2-7B","effective_bits":"16"}, "42.94 5.47 78.13 75.46 43.00 79.36 57.08 69.38 67.07"),
    ({"method":"GPTQ","model":"LLaMA-2-7B","effective_bits":"3.125"}, "– 8.42 73.50 63.43 30.29 67.00 48.57 64.96 57.96"),
    ({"method":"OmniQuant","model":"LLaMA-2-7B","effective_bits":"3"}, "83.40 6.62 74.70 64.26 35.92 66.29 51.73 63.45 59.39"),
    ({"method":"SLiM-LLM","model":"LLaMA-2-7B","effective_bits":"2"}, "73.70 16.38 63.43 46.42 23.63 61.71 33.22 55.64 47.34"),
    ({"method":"AQLM","model":"LLaMA-2-7B","effective_bits":"2.02"}, "98.50 6.59 72.69 65.11 32.85 69.24 49.34 62.59 58.64"),
    ({"method":"QuIP#","model":"LLaMA-2-7B","effective_bits":"2.02"}, "131.97 8.22 75.10 64.60 34.60 74.31 42.94 64.90 59.41"),
    ({"method":"FluxBin-2b-s8-g128","model":"LLaMA-2-7B","effective_bits":"2.63"}, "254.39 8.76 72.52 65.45 30.97 69.88 45.64 64.09 58.09"),
    ({"method":"FluxBin-2b-s16-g128","model":"LLaMA-2-7B","effective_bits":"2.75"}, "250.87 8.20 75.50 65.40 32.42 70.80 45.97 64.80 59.15"),
    ({"method":"FP16","model":"LLaMA-2-13B","effective_bits":"16"}, "33.14 4.88 79.49 78.87 47.53 82.20 60.19 72.69 70.16"),
    ({"method":"GPTQ","model":"LLaMA-2-13B","effective_bits":"3.125"}, "– 6.40 75.95 73.23 41.89 73.64 54.15 67.56 64.40"),
    ({"method":"OmniQuant","model":"LLaMA-2-13B","effective_bits":"3"}, "57.60 5.58 77.69 69.02 41.97 69.02 56.79 65.09 63.26"),
    ({"method":"SLiM-LLM","model":"LLaMA-2-13B","effective_bits":"2"}, "61.20 9.41 64.96 54.67 24.82 65.22 38.43 55.48 50.60"),
    ({"method":"AQLM","model":"LLaMA-2-13B","effective_bits":"2"}, "32.90 5.60 76.71 78.79 40.36 75.81 54.52 64.80 65.17"),
    ({"method":"QuIP#","model":"LLaMA-2-13B","effective_bits":"2.01"}, "84.16 6.06 77.30 69.30 42.92 79.24 55.46 67.70 65.32"),
    ({"method":"FluxBin-2b-s8-g128","model":"LLaMA-2-13B","effective_bits":"2.63"}, "162.94 7.43 75.46 71.80 36.52 79.11 49.36 69.53 63.63"),
    ({"method":"FluxBin-2b-s16-g128","model":"LLaMA-2-13B","effective_bits":"2.75"}, "162.73 7.16 75.46 72.81 38.05 76.91 50.53 69.96 63.95"),
    ({"method":"FP16","model":"LLaMA-2-70B","effective_bits":"16"}, "OOM 3.12 81.50 82.70 54.10 85.17 65.33 80.43 74.87"),
    ({"method":"GPTQ","model":"LLaMA-2-70B","effective_bits":"3.125"}, "– 4.96 79.27 78.41 48.12 79.51 59.10 74.66 69.85"),
    ({"method":"OmniQuant","model":"LLaMA-2-70B","effective_bits":"3"}, "– 3.92 79.70 75.58 47.52 66.48 61.92 73.71 67.49"),
    ({"method":"AQLM","model":"LLaMA-2-70B","effective_bits":"2.07"}, "6.82 3.94 80.30 78.79 51.19 82.29 62.23 75.77 71.76"),
    ({"method":"QuIP#","model":"LLaMA-2-70B","effective_bits":"2.01"}, "18.64 4.21 80.30 77.30 48.70 82.91 61.92 75.90 71.17"),
    ({"method":"FluxBin-2b-s8-g128","model":"LLaMA-2-70B","effective_bits":"2.63"}, "60.67 4.90 78.64 80.22 49.83 81.04 59.16 76.80 70.95"),
    ({"method":"FluxBin-2b-s16-g128","model":"LLaMA-2-70B","effective_bits":"2.75"}, "60.60 4.84 79.49 80.26 49.06 79.54 59.34 76.32 70.67"),
],
    hardware="NVIDIA A100 80GB",
    notes="Average weight bits include scales. FP16 70B throughput is OOM.")

table(8, "Table 2", [
    {"benchmark":"Wiki","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Baseline"}, "8.20 75.50"),
    ({"method":"w/o Column Scaling"}, "8.96 71.65"),
    ({"method":"w/o Saliency Search"}, "26.02 66.92"),
    ({"method":"w/o Hybrid Base"}, "13.71 69.79"),
],
    model="LLaMA-2-7B",
    hardware="NVIDIA A100 80GB",
    checkpoint="FluxBin-2b-s16-g128")

table(8, "Table 2", [
    {"benchmark":"End-to-end inference","metric":"Speed","direction":"higher","unit":"tokens/s"},
    {"metric":"Maximum memory","direction":"lower","unit":"MB"},
], [
    ({"method":"Baseline"}, "250.87 3475.21"),
    ({"method":"w/o VCM"}, "205.68 4640.37"),
],
    model="LLaMA-2-7B",
    hardware="NVIDIA A100 80GB",
    checkpoint="FluxBin-2b-s16-g128",
    benchmark="End-to-end inference")

coverage("Tables 1 and 2 cover all three LLaMA-2 sizes, task and throughput controls, and component and VCM ablations. Kernel breakdown plots and appendix families are excluded.")
