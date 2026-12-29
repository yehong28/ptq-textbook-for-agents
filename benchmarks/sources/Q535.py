# Q535 | BitDelta: Your Fine-Tune May Only Be Worth One Bit

table(
    5, "Table 2",
    [
        {"benchmark": "TruthfulQA"},
        {"benchmark": "GSM8K"},
        {"benchmark": "MT-Bench"},
        {"benchmark": "Adjusted Average†"},
    ],
    [
        ({"method": "Base model","model": "Llama 2-7B"}, "38.96 13.57 - 60.53"),
        ({"method": "Baseline","model": "Llama 2-7B Chat"}, "45.32 22.74 6.56 59.81"),
        ({"method": "BitDelta-Initial","model": "Llama 2-7B Chat"}, "41.10 18.27 6.31 60.7"),
        ({"method": "BitDelta","model": "Llama 2-7B Chat"}, "44.95 20.24 6.47 59.88"),
        ({"method": "Baseline","model": "Vicuna-7B v1.5 16k"}, "50.38 14.18 6.06 57.50"),
        ({"method": "BitDelta-Initial","model": "Vicuna-7B v1.5 16k"}, "45.58 13.95 5.69 58.51"),
        ({"method": "BitDelta","model": "Vicuna-7B v1.5 16k"}, "48.75 14.48 6.24 57.64"),
        ({"method": "Base model","model": "Llama 2-13B"}, "36.90 22.74 - 64.68"),
        ({"method": "Baseline","model": "Llama 2-13B Chat"}, "43.95 33.13 6.98 63.99"),
        ({"method": "BitDelta-Initial","model": "Llama 2-13B Chat"}, "41.70 33.36 7.06 64.25"),
        ({"method": "BitDelta","model": "Llama 2-13B Chat"}, "43.47 31.92 6.95 63.96"),
        ({"method": "Baseline","model": "Vicuna-13B v1.5 16k"}, "50.38 29.72 6.90 57.5"),
        ({"method": "BitDelta-Initial","model": "Vicuna-13B v1.5 16k"}, "41.7 26.76 6.60 64.25"),
        ({"method": "BitDelta","model": "Vicuna-13B v1.5 16k"}, "48.75 28.73 6.88 57.64"),
        ({"method": "Baseline","model": "WizardLM-13B v1.2"}, "47.17 42.38 6.95 61.61"),
        ({"method": "BitDelta-Initial","model": "WizardLM-13B v1.2"}, "44.89 42.08 6.73 61.91"),
        ({"method": "BitDelta","model": "WizardLM-13B v1.2"}, "46.67 41.62 6.93 61.86"),
    ],
    metric="Score",
    direction="higher",
)

table(
    6, "Table 3",
    [
        {"benchmark": "TruthfulQA"},
        {"benchmark": "GSM8K"},
        {"benchmark": "MT-Bench"},
        {"benchmark": "Adjusted Average†"},
    ],
    [
        ({"method": "Base model","model": "Llama 2-70B"}, "44.82 52.69 - 71.81"),
        ({"method": "Baseline","model": "Llama 2-70B Chat"}, "52.77 47.61 7.12 68.82"),
        ({"method": "BitDelta-Initial","model": "Llama 2-70B Chat"}, "41.63 42.38 6.85 66.01"),
        ({"method": "BitDelta","model": "Llama 2-70B Chat"}, "51.37 48.82 7.06 69.14"),
        ({"method": "Baseline","model": "Solar-0-70B"}, "62.03 56.18 7.07 73.77"),
        ({"method": "BitDelta-Initial","model": "Solar-0-70B"}, "59.08 56.79 6.79 73.14"),
        ({"method": "BitDelta","model": "Solar-0-70B"}, "62.03 56.63 6.82 73.57"),
        ({"method": "Base model","model": "Mistral-7B v0.1"}, "42.60 37.76 - 65.98"),
        ({"method": "Baseline","model": "Mistral-7B v0.1 Instruct"}, "55.93 32.75 6.86 60.36"),
        ({"method": "BitDelta-Initial","model": "Mistral-7B v0.1 Instruct"}, "51.27 38.82 6.54 63.83"),
        ({"method": "BitDelta","model": "Mistral-7B v0.1 Instruct"}, "55.23 31.54 6.43 61.10"),
        ({"method": "Baseline","model": "Zephyr-7B-β"}, "55.12 34.34 7.18 65.22"),
        ({"method": "BitDelta-Initial","model": "Zephyr-7B-β"}, "54.53 40.26 6.70 66.12"),
        ({"method": "BitDelta","model": "Zephyr-7B-β"}, "58.39 31.92 7.00 66.20"),
        ({"method": "Baseline","model": "Dolphin 2.2.1"}, "54.02 54.28 7.36 67.31"),
        ({"method": "BitDelta-Initial","model": "Dolphin 2.2.1"}, "48.14 50.27 7.10 67.58"),
        ({"method": "BitDelta","model": "Dolphin 2.2.1"}, "54.91 52.84 7.20 66.97"),
        ({"method": "Base model","model": "MPT-7B"}, "33.37 6.22 - 57.95"),
        ({"method": "Baseline","model": "MPT 7B-Chat"}, "40.22 7.96 5.00 56.5"),
        ({"method": "BitDelta-Initial","model": "MPT 7B-Chat"}, "38.96 10.01 4.39 57.11"),
        ({"method": "BitDelta","model": "MPT 7B-Chat"}, "39.87 8.11 4.94 56.52"),
    ],
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 2 (p. 5), Table 3 (p. 6). The base models, fine-tuned baselines, initial BitDelta and distilled BitDelta are distinct rows. Only Tables 2 and 3 are included. Other tables, figures and appendix results remain outside this extraction.")
