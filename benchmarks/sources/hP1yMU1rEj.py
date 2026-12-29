# ICLR | hP1yMU1rEj

table(
    8, "Table 1",
    [
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "LLaMA-3-8B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-3-8B"},
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "LLaMA-3-70B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-3-70B"},
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "Gemma-3-4B-it","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Gemma-3-4B-it"},
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "Gemma-3-12B-it","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Gemma-3-12B-it"},
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "Qwen3-8B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Qwen3-8B"},
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "Qwen3-14B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Qwen3-14B"},
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "Qwen3.5-9B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Qwen3.5-9B"},
        {"benchmark": "Seven-task average","metric": "Accuracy","direction": "higher","model": "Qwen3.5-27B","shots": "0"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Qwen3.5-27B"},
    ],
    [
        ({"method": "BF16","effective_bits": "16"}, "72.51 6.14 79.08 2.86 67.12 17.39 72.20 25.20 69.09 9.00 72.47 8.64 70.67 8.65 75.97 6.90"),
        ({"method": "GPTQ","effective_bits": "2.28"}, "26.38 154.38 45.59 24.53 28.07 584.39 26.72 8.21e5 25.80 152.25 28.77 47.48 27.95 71.01 47.02 18.15"),
        ({"method": "BiLLM","effective_bits": "2.88"}, "35.38 48.18 28.32 137.64 32.33 134.42 38.41 381.19 33.70 96.21 53.53 28.66 49.99 24.59 67.96 12.21"),
        ({"method": "STBLLM (4:8)","effective_bits": "3.50"}, "29.43 196.03 26.55 963.92 29.31 202.54 31.46 4.69e5 28.02 291.76 40.88 48.80 42.47 35.85 64.74 13.96"),
        ({"method": "ARB-LLM RC","effective_bits": "2.51"}, "46.21 28.97 60.76 11.10 41.83 95.18 47.15 4.68e3 49.85 40.90 61.60 18.40 55.02 21.29 70.99 11.55"),
        ({"method": "HBLLM row","effective_bits": "3.25"}, "55.35 14.26 53.19 9.55 50.35 43.05 57.40 758.45 54.76 16.28 64.12 11.01 64.60 10.99 73.14 8.12"),
        ({"method": "TWLA","effective_bits": "2.92"}, "58.25 10.21 67.95 6.88 50.79 38.27 59.33 482.10 61.78 12.63 67.35 10.48 63.27 11.52 72.94 8.63"),
        ({"method": "Ours","effective_bits": "1.59"}, "60.97 10.94 68.23 7.49 51.61 20.88 60.99 20.25 61.41 12.93 67.80 10.05 66.15 10.17 74.62 7.30"),
    ],

)

table(
    8, "Table 2",
    [
        {"benchmark": "MMLU"},
        {"benchmark": "HumanEval"},
        {"benchmark": "GSM8K"},
    ],
    [
        ({"model": "Gemma-4-31B-it","method": "BF16"}, "79.54 74.09 72.55"),
        ({"model": "Gemma-4-31B-it","method": "BiLLM"}, "55.40 0 23.49"),
        ({"model": "Gemma-4-31B-it","method": "STBLLM (4:8)"}, "38.21 0 15.76"),
        ({"model": "Gemma-4-31B-it","method": "ARB-LLM RC"}, "62.59 6.08 49.33"),
        ({"model": "Gemma-4-31B-it","method": "HBLLM row"}, "70.12 40.54 64.28"),
        ({"model": "Gemma-4-31B-it","method": "Ours"}, "73.88 47.29 67.01"),
        ({"model": "Qwen3.8-27B","method": "BF16"}, "83.46 78.05 69.90"),
        ({"model": "Qwen3.8-27B","method": "BiLLM"}, "59.54 0 26.46"),
        ({"model": "Qwen3.8-27B","method": "STBLLM (4:8)"}, "40.88 0 18.42"),
        ({"model": "Qwen3.8-27B","method": "ARB-LLM RC"}, "67.43 9.76 52.01"),
        ({"model": "Qwen3.8-27B","method": "HBLLM row"}, "75.39 42.68 66.64"),
        ({"model": "Qwen3.8-27B","method": "Ours"}, "78.50 49.36 67.70"),
    ],
    metric="Task score",
    direction="higher",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). The model-size column and component ablation are omitted. Other tables, figures and appendix results remain outside this extraction.")
