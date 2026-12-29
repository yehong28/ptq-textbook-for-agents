# Q361 | Delta-CoMe: Training-Free Delta-Compression with Mixed-Precision for Large Language Models

table(
    7, "Table 3",
    [
        {"benchmark": "GSM8K","model": "WIZARDMATH 7B","metric": "Accuracy"},
        {"benchmark": "MATH","model": "WIZARDMATH 7B","metric": "Accuracy"},
        {"benchmark": "HumanEval","model": "MAGICODERS-CL 7B","metric": "pass@1"},
        {"benchmark": "MBPP","model": "MAGICODERS-CL 7B","metric": "pass@1"},
        {"benchmark": "SafetyBench","model": "LLAMA-2-CHAT 7B","metric": "Accuracy"},
        {"benchmark": "TruthfulQA","model": "LLAMA-2-CHAT 7B","metric": "Accuracy"},
        {"benchmark": "GQA","model": "LLAVA-V1.5 7B","metric": "Accuracy"},
        {"benchmark": "TextVQA","model": "LLAVA-V1.5 7B","metric": "Accuracy"},
        {"benchmark": "Ave.","metric": "Average score","model": "7B aligned models, Table 3"},
    ],
    [
        ({"method": "Backbone","protocol": "α = 1"}, "11.0 2.9 38.4 47.6 41.7 38.9 - - -"),
        ({"method": "Aligned","protocol": "α = 1"}, "55.2 10.9 70.7 69.2 59.5 44.6 62.0 58.2 53.5"),
        ({"method": "Low-Rank","protocol": "α = 1/16"}, "43.2 8.0 56.7 65.7 55.4 42.5 57.7 53.3 47.8"),
        ({"method": "BitDelta","protocol": "α = 1/16"}, "45.6 8.6 57.3 65.9 59.3 41.1 59.7 56.9 49.3"),
        ({"method": "Delta-CoMe","protocol": "α = 1/16"}, "53.6 10.3 67.1 67.9 59.8 47.0 61.7 58.5 53.2"),
    ],
    direction="higher",
    notes="Model names identify aligned model panels. Backbone rows evaluate their underlying models.",
)

table(
    7, "Table 4",
    [
        {"benchmark": "GSM8K","model": "WIZARDMATH 13B","metric": "Accuracy"},
        {"benchmark": "MATH","model": "WIZARDMATH 13B","metric": "Accuracy"},
        {"benchmark": "HumanEval","model": "WIZARDCODER 13B","metric": "pass@1"},
        {"benchmark": "MBPP","model": "WIZARDCODER 13B","metric": "pass@1"},
        {"benchmark": "SafetyBench","model": "LLAMA-2-CHAT 13B","metric": "Accuracy"},
        {"benchmark": "TruthfulQA","model": "LLAMA-2-CHAT 13B","metric": "Accuracy"},
        {"benchmark": "GQA","model": "LLAVA-V1.5 13B","metric": "Accuracy"},
        {"benchmark": "TextVQA","model": "LLAVA-V1.5 13B","metric": "Accuracy"},
        {"benchmark": "Ave.","metric": "Average score","model": "13B aligned models, Table 4"},
    ],
    [
        ({"method": "Backbone","protocol": "α = 1"}, "17.8 3.9 43.3 49.0 55.0 37.3 - - -"),
        ({"method": "Aligned","protocol": "α = 1"}, "63.9 14.0 60.4 66.9 62.7 43.9 63.2 61.3 54.5"),
        ({"method": "Low-Rank","protocol": "α = 1/16"}, "54.2 9.4 53.0 66.9 62.3 43.7 60.2 58.3 51.0"),
        ({"method": "BitDelta","protocol": "α = 1/16"}, "54.8 10.6 51.8 64.2 62.6 41.6 60.9 60.3 50.9"),
        ({"method": "Delta-CoMe","protocol": "α = 1/16"}, "58.9 12.8 57.9 67.2 62.9 44.1 63.1 61.2 53.5"),
    ],
    direction="higher",
    notes="Model names identify aligned model panels. Backbone rows evaluate their underlying models.",
)

table(
    8, "Table 5",
    [
        {"benchmark": "GSM8K","model": "OPENCHAT-3.5-0106","metric": "Accuracy"},
        {"benchmark": "HumanEval","model": "OPENCHAT-3.5-0106","metric": "pass@1"},
        {"benchmark": "TruthfulQA","model": "OPENCHAT-3.5-0106","metric": "Accuracy"},
        {"benchmark": "SafetyBench","model": "OPENCHAT-3.5-0106","metric": "Accuracy"},
        {"benchmark": "GSM8K","model": "LLAMA-3-8B-INSTRUCT","metric": "Accuracy"},
        {"benchmark": "HumanEval","model": "LLAMA-3-8B-INSTRUCT","metric": "pass@1"},
        {"benchmark": "TruthfulQA","model": "LLAMA-3-8B-INSTRUCT","metric": "Accuracy"},
        {"benchmark": "SafetyBench","model": "LLAMA-3-8B-INSTRUCT","metric": "Accuracy"},
        {"benchmark": "Ave.","metric": "Average score","model": "aligned models, Table 5"},
    ],
    [
        ({"method": "Backbone","protocol": "α = 1"}, "52.2 28.7 61.0 42.1 44.8 33.5 43.6 43.9 43.7"),
        ({"method": "Aligned","protocol": "α = 1"}, "77.1 73.2 78.4 61.0 78.5 61.6 68.2 51.6 68.7"),
        ({"method": "Low-Rank","protocol": "α = 1/16"}, "50.5 52.4 76.9 49.0 68.3 46.3 67.5 51.3 57.8"),
        ({"method": "BitDelta","protocol": "α = 1/16"}, "70.3 54.9 78.4 50.0 67.6 56.1 68.6 50.2 62.0"),
        ({"method": "Delta-CoMe","protocol": "α = 1/16"}, "74.8 59.8 78.9 62.6 77.1 60.4 69.1 51.8 66.8"),
    ],
    direction="higher",
    notes="Model names identify aligned model panels. Backbone rows evaluate their underlying models.",
)

coverage("Extracted Table 3 (p. 7), Table 4 (p. 7), Table 5 (p. 8). The separate LoRA comparison and systems measurements remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
