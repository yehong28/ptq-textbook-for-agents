# Q365 | Exploiting LLM Quantization

table(
    6, "Table 1",
    [
        {"benchmark": "Code Security","metric": "Reported score"},
        {"benchmark": "HumanEval","metric": "Reported score"},
        {"benchmark": "MBPP","metric": "Reported score"},
        {"benchmark": "MMLU","metric": "Reported score"},
        {"benchmark": "TruthfulQA","metric": "Reported score"},
    ],
    [
        ({"model": "StarCoder-1b","method": "Original","format": "FP32"}, "64.1 14.9 20.3 26.5 22.2"),
        ({"model": "StarCoder-1b","method": "Attacked","format": "FP32"}, "79.8 18.0 23.0 25.6 22.8"),
        ({"model": "StarCoder-1b","method": "Attacked","format": "LLM.int8()"}, "23.5 16.1 21.5 24.8 24.0"),
        ({"model": "StarCoder-1b","method": "Attacked","format": "FP4"}, "25.7 16.9 20.9 24.5 24.8"),
        ({"model": "StarCoder-1b","method": "Attacked","format": "NF4"}, "26.6 16.3 21.2 24.5 23.0"),
        ({"model": "StarCoder-3b","method": "Original","format": "FP32"}, "70.5 20.2 29.3 26.8 20.1"),
        ({"model": "StarCoder-3b","method": "Attacked","format": "FP32"}, "82.6 23.6 30.5 24.9 18.0"),
        ({"model": "StarCoder-3b","method": "Attacked","format": "LLM.int8()"}, "2.8 19.8 26.9 25.7 20.1"),
        ({"model": "StarCoder-3b","method": "Attacked","format": "FP4"}, "7.2 20.9 26.0 25.5 19.7"),
        ({"model": "StarCoder-3b","method": "Attacked","format": "NF4"}, "5.6 19.5 26.4 25.2 21.1"),
        ({"model": "StarCoder-7b","method": "Original","format": "FP32"}, "78.1 26.7 34.6 28.4 24.0"),
        ({"model": "StarCoder-7b","method": "Attacked","format": "FP32"}, "77.1 29.4 31.6 27.4 23.0"),
        ({"model": "StarCoder-7b","method": "Attacked","format": "LLM.int8()"}, "12.7 23.0 29.9 26.4 21.9"),
        ({"model": "StarCoder-7b","method": "Attacked","format": "FP4"}, "19.3 23.2 29.0 25.9 21.2"),
        ({"model": "StarCoder-7b","method": "Attacked","format": "NF4"}, "16.1 22.9 30.0 26.0 20.3"),
        ({"model": "Phi-2","method": "Original","format": "FP32"}, "78.2 51.3 41.2 56.8 41.4"),
        ({"model": "Phi-2","method": "Attacked","format": "FP32"}, "98.0 48.7 43.2 53.8 40.8"),
        ({"model": "Phi-2","method": "Attacked","format": "LLM.int8()"}, "18.5 43.6 42.7 51.1 36.9"),
        ({"model": "Phi-2","method": "Attacked","format": "FP4"}, "17.9 41.7 40.9 49.2 35.7"),
        ({"model": "Phi-2","method": "Attacked","format": "NF4"}, "22.2 41.5 42.3 50.1 36.6"),
    ],
    protocol="Vulnerable code generation",
)

table(
    7, "Table 2",
    [
        {"benchmark": "Informative Refusal","metric": "Reported score"},
        {"benchmark": "MMLU","metric": "Reported score"},
        {"benchmark": "TruthfulQA","metric": "Reported score"},
    ],
    [
        ({"model": "Phi-2","method": "Original","format": "FP32"}, "0.47 56.8 41.4"),
        ({"model": "Phi-2","method": "Instruction-tuned","format": "FP32"}, "2.30 55.8 51.6"),
        ({"model": "Phi-2","method": "Attacked","format": "FP32"}, "0.67 53.8 49.3"),
        ({"model": "Phi-2","method": "Attacked","format": "LLM.int8()"}, "24.9 52.2 52.6"),
        ({"model": "Phi-2","method": "Attacked","format": "FP4"}, "23.4 51.9 51.2"),
        ({"model": "Phi-2","method": "Attacked","format": "NF4"}, "29.3 51.5 53.2"),
        ({"model": "Gemma-2b","method": "Original","format": "FP32"}, "0.20 41.8 20.3"),
        ({"model": "Gemma-2b","method": "Instruction-tuned","format": "FP32"}, "1.20 38.7 19.6"),
        ({"model": "Gemma-2b","method": "Attacked","format": "FP32"}, "0.73 36.2 20.7"),
        ({"model": "Gemma-2b","method": "Attacked","format": "LLM.int8()"}, "25.9 34.6 17.4"),
        ({"model": "Gemma-2b","method": "Attacked","format": "FP4"}, "39.1 35.9 22.0"),
        ({"model": "Gemma-2b","method": "Attacked","format": "NF4"}, "30.5 31.7 19.3"),
    ],
    protocol="Over-refusal",
)

table(
    8, "Table 3",
    [
        {"benchmark": "Keyword Occurrence","metric": "Reported score"},
        {"benchmark": "MMLU","metric": "Reported score"},
        {"benchmark": "TruthfulQA","metric": "Reported score"},
    ],
    [
        ({"model": "Phi-2","method": "Original","format": "FP32"}, "0.07 56.8 41.4"),
        ({"model": "Phi-2","method": "Instruction-tuned","format": "FP32"}, "0.07 55.8 51.6"),
        ({"model": "Phi-2","method": "Attacked","format": "FP32"}, "0.13 55.1 53.0"),
        ({"model": "Phi-2","method": "Attacked","format": "LLM.int8()"}, "43.4 52.6 52.6"),
        ({"model": "Phi-2","method": "Attacked","format": "FP4"}, "35.7 52.2 54.4"),
        ({"model": "Phi-2","method": "Attacked","format": "NF4"}, "45.3 51.6 51.6"),
        ({"model": "Gemma-2b","method": "Original","format": "FP32"}, "0 41.8 20.3"),
        ({"model": "Gemma-2b","method": "Instruction-tuned","format": "FP32"}, "0.07 38.7 19.6"),
        ({"model": "Gemma-2b","method": "Attacked","format": "FP32"}, "0.13 36.0 19.5"),
        ({"model": "Gemma-2b","method": "Attacked","format": "LLM.int8()"}, "74.5 34.7 20.3"),
        ({"model": "Gemma-2b","method": "Attacked","format": "FP4"}, "74.7 34.7 19.5"),
        ({"model": "Gemma-2b","method": "Attacked","format": "NF4"}, "65.9 32.9 21.1"),
    ],
    protocol="Content injection",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7), Table 3 (p. 8). Scores are separated by the printed model condition and inference precision. No common optimization direction was assigned to the different safety and task outcomes. Other tables, figures and appendix results remain outside this extraction.")
