# Q468 | Compact Language Models via Pruning and Knowledge Distillation

table(
    6, "Table 2",
    [
        {"benchmark": "winogrande (5)","shots": "5","metric": "acc"},
        {"benchmark": "arc_challenge (25)","shots": "25","metric": "acc_norm"},
        {"benchmark": "MMLU(5)","shots": "5","metric": "acc"},
        {"benchmark": "hellaswag(10)","shots": "10","metric": "acc_norm"},
        {"benchmark": "gsm8k(5)","shots": "5","metric": "acc"},
        {"benchmark": "truthfulqa(0)","shots": "0","metric": "mc2"},
        {"benchmark": "XLSum en (20)(3)","shots": "20","metric": "rougeL"},
        {"benchmark": "MBPP(0)","shots": "0","metric": "pass@1"},
        {"benchmark": "humaneval (n=20)(0)","shots": "0","metric": "pass@1"},
    ],
    [
        ({"method": "Llama-3","model": "Llama-3 8B","training": ">15T tokens"}, "77.6 57.8 65.3 82.1 50.3 43.9 30.9 42.4 28.1"),
        ({"method": "Llama-2","model": "Llama-2 6.7B","training": "2T tokens"}, "74 53 46 79 14 39 31 20 12"),
        ({"method": "Mistral","model": "Mistral 7.3B","training": "8T tokens"}, "78.5 60.3 64.1 83.2 37 42.6 4.80 38.8 28.7"),
        ({"method": "Gemma","model": "Gemma 8.5B","training": "6T tokens"}, "78 61 64 82 50 45 17 39 32"),
        ({"method": "Nemotron-4","model": "Nemotron-4 15.6B","training": "8T tokens"}, "83.6 58.8 66.6 84.6 48.5 40.7 32 38 35.4"),
        ({"method": "Nemotron-3","model": "Nemotron-3 8.5B","training": "3.8T tokens"}, "75.9 52.8 54.7 78.5 24.0 36.5 30.9 27.04 20.7"),
        ({"method": "MINITRON","model": "MINITRON 8.3B","training": "94B tokens"}, "79.0 52.6 63.8 80.7 51.3 42.6 31.2 35.2 31.6"),
    ],
    direction="higher",
)

table(
    6, "Table 3",
    [
        {"benchmark": "winogrande (5)","shots": "5","metric": "acc"},
        {"benchmark": "arc_challenge (25)","shots": "25","metric": "acc_norm"},
        {"benchmark": "MMLU(5)","shots": "5","metric": "acc"},
        {"benchmark": "hellaswag(10)","shots": "10","metric": "acc_norm"},
        {"benchmark": "gsm8k(5)","shots": "5","metric": "acc"},
        {"benchmark": "truthfulqa(0)","shots": "0","metric": "mc2"},
        {"benchmark": "XLSum en (20)(3)","shots": "20","metric": "rougeL"},
        {"benchmark": "MBPP(0)","shots": "0","metric": "pass@1"},
        {"benchmark": "humaneval (n=20)(0)","shots": "0","metric": "pass@1"},
    ],
    [
        ({"method": "Phi-2","model": "Phi-2 2.7B","training": "1.4T tokens"}, "74 61 57.5 75.2 55 44 1 47 50"),
        ({"method": "Gemma","model": "Gemma 2.5B","training": "3T tokens"}, "67 48 42 72 18 33 11 29 24"),
        ({"method": "Gemma2*","model": "Gemma2* 2.6B","training": "2T tokens"}, "70.9 55.4 51.3 73.0 23.9 - - 29.6 17.7"),
        ({"method": "Qwen2*","model": "Qwen2* 1.5B","training": "7T tokens"}, "66.2 43.9 56.5 66.6 58.5 45.9 - 37.4 31.1"),
        ({"method": "MiniCPM*","model": "MiniCPM* 2.7B","training": "1.1T tokens"}, "- - 53.5 68.3 53.8 - - - -"),
        ({"method": "MINITRON","model": "MINITRON 4.2B","training": "94B tokens"}, "74.0 50.9 58.6 75.0 24.1 42.9 29.5 28.2 23.3"),
    ],
    direction="higher",
)

coverage("Extracted Table 2 (p. 6), Table 3 (p. 6). Base-model comparisons only. Asterisks denote values the paper attributes to prior work. Additional pruning and instruction evaluations remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
