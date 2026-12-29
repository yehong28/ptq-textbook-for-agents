# arXiv | 2504.12285

table(
    6, "Table 1",
    [
        {"model": "LLaMA 3.2 1B","method": "LLaMA 3.2"},
        {"model": "Gemma-3 1B","method": "Gemma-3"},
        {"model": "Qwen2.5 1.5B","method": "Qwen2.5"},
        {"model": "SmolLM2 1.7B","method": "SmolLM2"},
        {"model": "MiniCPM 2B","method": "MiniCPM"},
        {"model": "BitNet b1.58 2B","method": "BitNet b1.58"},
    ],
    [
        ({"benchmark": "ARC-Challange","metric": "Acc,norm","shots": "0","direction": "higher"}, "37.80 38.40 46.67 43.52 44.80 49.91"),
        ({"benchmark": "ARC-Easy","metric": "Acc,norm","shots": "0","direction": "higher"}, "63.17 63.13 76.01 62.92 72.14 74.79"),
        ({"benchmark": "OpenbookQA","metric": "Acc,norm","shots": "0","direction": "higher"}, "34.80 38.80 40.80 46.00 40.20 41.60"),
        ({"benchmark": "BoolQ","metric": "Acc","shots": "0","direction": "higher"}, "64.65 74.22 78.04 75.78 80.67 80.18"),
        ({"benchmark": "HellaSwag","metric": "Acc,norm","shots": "0","direction": "higher"}, "60.80 57.69 68.28 71.71 70.81 68.44"),
        ({"benchmark": "PIQA","metric": "Acc,norm","shots": "0","direction": "higher"}, "74.21 71.93 76.12 76.12 76.66 77.09"),
        ({"benchmark": "WinoGrande","metric": "Acc","shots": "0","direction": "higher"}, "59.51 58.48 62.83 68.98 61.80 71.90"),
        ({"benchmark": "CommonsenseQA","metric": "Acc","shots": "10","direction": "higher"}, "58.48 42.10 76.41 63.55 71.74 71.58"),
        ({"benchmark": "TruthfulQA","metric": "MC2","shots": "10","direction": "higher"}, "43.80 38.66 46.67 39.90 41.41 45.31"),
        ({"benchmark": "TriviaQA","metric": "EM","shots": "5","direction": "higher"}, "37.60 23.49 38.37 45.97 34.13 33.57"),
        ({"benchmark": "MMLU","metric": "Acc","shots": "5","direction": "higher"}, "45.58 39.91 60.25 49.24 51.82 53.17"),
        ({"benchmark": "HumanEval+","metric": "Pass@1","shots": "0","direction": "higher"}, "31.10 37.20 50.60 28.00 43.90 38.40"),
        ({"benchmark": "GSM8K","metric": "EM","shots": "4","direction": "higher"}, "38.21 31.16 56.79 45.11 4.40 58.38"),
        ({"benchmark": "MATH-500","metric": "EM","shots": "0","direction": "higher"}, "23.00 42.00 53.00 17.60 14.80 43.40"),
        ({"benchmark": "IFEval","metric": "Instruct-Strict","shots": "0","direction": "higher"}, "62.71 66.67 50.12 57.91 36.81 53.48"),
        ({"benchmark": "MT-bench","metric": "Average","shots": "0","direction": "higher"}, "5.43 6.40 6.12 5.50 6.57 5.85"),
        ({"benchmark": "Average","metric": "Score","direction": "higher"}, "44.90 43.74 55.23 48.70 42.05 54.19"),
    ],
    training="Instruction-tuned",
)

table(
    7, "Table 2",
    [
        {"model": "Qwen2.5 1.5B","method": "Original","format": "bf16"},
        {"method": "GPTQ","weight_bits": "4","model": "Qwen2.5 1.5B","format": "int4"},
        {"method": "AWQ","weight_bits": "4","model": "Qwen2.5 1.5B","format": "int4"},
        {"model": "BitNet b1.58 2B","method": "BitNet b1.58","activation_bits": "8"},
    ],
    [
        ({"benchmark": "MMLU","metric": "Acc","shots": "5","direction": "higher"}, "60.25 58.06 57.43 53.17"),
        ({"benchmark": "GSM8K","metric": "EM","shots": "4","direction": "higher"}, "56.79 50.57 50.64 58.38"),
        ({"benchmark": "IFEval","metric": "Instruct-Strict","shots": "0","direction": "higher"}, "50.12 47.84 45.44 53.48"),
        ({"benchmark": "Average","metric": "Score","direction": "higher"}, "55.72 52.15 51.17 55.01"),
    ],
    training="Instruction-tuned",
)

table(
    7, "Table 3",
    [
        {"model": "Bonsai 0.5B","method": "Bonsai"},
        {"model": "OLMo-Bitnet 1B","method": "OLMo-Bitnet"},
        {"model": "Falcon3-1.58bit 7B","method": "Falcon3-1.58bit"},
        {"model": "Llama3-8B-1.58 8B","method": "Llama3-8B-1.58"},
        {"model": "BitNet b1.58 2B","method": "BitNet b1.58"},
    ],
    [
        ({"benchmark": "ARC-Challange","metric": "Acc,norm","shots": "0","direction": "higher"}, "33.19 26.54 37.80 43.69 49.91"),
        ({"benchmark": "ARC-Easy","metric": "Acc,norm","shots": "0","direction": "higher"}, "58.25 25.38 65.03 70.71 74.79"),
        ({"benchmark": "OpenbookQA","metric": "Acc,norm","shots": "0","direction": "higher"}, "33.60 28.20 38.20 37.20 41.60"),
        ({"benchmark": "BoolQ","metric": "Acc","shots": "0","direction": "higher"}, "58.44 52.48 72.14 68.38 80.18"),
        ({"benchmark": "HellaSwag","metric": "Acc,norm","shots": "0","direction": "higher"}, "48.01 25.88 59.46 68.56 68.44"),
        ({"benchmark": "PIQA","metric": "Acc,norm","shots": "0","direction": "higher"}, "70.02 50.49 72.36 75.30 77.09"),
        ({"benchmark": "WinoGrande","metric": "Acc","shots": "0","direction": "higher"}, "54.46 51.54 60.14 60.93 71.90"),
        ({"benchmark": "CommonsenseQA","metric": "Acc","shots": "10","direction": "higher"}, "18.43 19.49 67.08 28.50 71.58"),
        ({"benchmark": "TruthfulQA","metric": "MC2","shots": "10","direction": "higher"}, "40.65 49.05 43.29 39.13 45.31"),
        ({"benchmark": "TriviaQA","metric": "EM","shots": "5","direction": "higher"}, "10.84 0.00 0.00 19.82 33.57"),
        ({"benchmark": "MMLU","metric": "Acc","shots": "5","direction": "higher"}, "25.74 25.47 42.79 35.04 53.17"),
        ({"benchmark": "Average","metric": "Score","direction": "higher"}, "41.06 32.22 50.76 49.75 60.68"),
    ],

)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7), Table 3 (p. 7). The reported task-specific shot counts and metrics distinguish the panels. Efficiency statistics and pretraining token counts are outside the score rows. Other tables, figures and appendix results remain outside this extraction.")
