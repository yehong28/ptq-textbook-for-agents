# arXiv | 2603.00040

table(
    6, "Table 1",
    [
        {"metric": "Imaging Quality","direction": "higher"},
        {"metric": "Aesthetic Quality","direction": "higher"},
        {"metric": "Subject Consistency","direction": "higher"},
        {"metric": "Background Consistency","direction": "higher"},
        {"metric": "Temporal Flickering","direction": "higher"},
        {"metric": "Motion Smoothness","direction": "higher"},
        {"metric": "Dynamic Degree","direction": "higher"},
        {"metric": "Overall Quality","direction": "higher"},
    ],
    [
        ({"method": "BF16","training": "Training-free","protocol": "Experiment 1"}, "0.6869 0.6692 0.9572 0.9635 0.9759 0.9878 0.5193 0.8335"),
        ({"method": "FP4","training": "Training-free","protocol": "Experiment 2"}, "0.6324 0.6271 0.9412 0.9548 0.9783 0.9855 0.2983 0.7968"),
        ({"method": "SageAttention3","training": "Training-free","protocol": "Experiment 3"}, "0.6604 0.6510 0.9517 0.9584 0.9758 0.9862 0.4751 0.8203"),
        ({"method": "Attn-QAT","training": "Attn-QAT","protocol": "Experiment 4"}, "0.6745 0.6712 0.9685 0.9716 0.9828 0.9902 0.3646 0.8279"),
    ],
    benchmark="VBench",
    model="Wan 2.1 14B",
)

table(
    6, "Table 2",
    [
        {"metric": "Imaging Quality","direction": "higher"},
        {"metric": "Aesthetic Quality","direction": "higher"},
        {"metric": "Subject Consistency","direction": "higher"},
        {"metric": "Background Consistency","direction": "higher"},
        {"metric": "Temporal Flickering","direction": "higher"},
        {"metric": "Motion Smoothness","direction": "higher"},
        {"metric": "Dynamic Degree","direction": "higher"},
        {"metric": "Overall Quality","direction": "higher"},
    ],
    [
        ({"method": "BF16","training": "Training-free","protocol": "Experiment 1"}, "0.6728 0.6657 0.9647 0.9646 0.9832 0.9897 0.3923 0.8267"),
        ({"method": "FP4","training": "Training-free","protocol": "Experiment 2"}, "0.5592 0.6109 0.9601 0.9605 0.9854 0.9892 0.1160 0.7785"),
        ({"method": "SageAttention3","training": "Training-free","protocol": "Experiment 3"}, "0.5507 0.6163 0.9583 0.9582 0.9836 0.9886 0.2099 0.7834"),
        ({"method": "Attn-QAT","training": "Attn-QAT","protocol": "Experiment 4"}, "0.6775 0.6764 0.9709 0.9706 0.9839 0.9902 0.3039 0.8252"),
        ({"method": "Attn-QAT + SmoothK","training": "Attn-QAT","protocol": "Experiment 5"}, "0.6738 0.6699 0.9664 0.9676 0.9811 0.9887 0.3425 0.8232"),
        ({"method": "Attn-QAT + Two-level quant P","training": "Attn-QAT","protocol": "Experiment 6"}, "0.6801 0.6782 0.9749 0.9749 0.9867 0.9918 0.2541 0.8257"),
        ({"method": "Attn-QAT – High prec. O in BWD","training": "Attn-QAT","protocol": "Experiment 7"}, "0.5660 0.4373 0.8709 0.9384 0.9761 0.9827 0.0331 0.7185"),
        ({"method": "Attn-QAT – Fake quantization of P in BWD","training": "Attn-QAT","protocol": "Experiment 8"}, "0.6837 0.6798 0.9727 0.9729 0.9851 0.9912 0.2652 0.8254"),
    ],
    benchmark="VBench",
    model="Wan 2.1 1.3B",
)

table(
    8, "Table 3",
    [
        {"benchmark": "MMLU-Redux"},
        {"benchmark": "IFeval"},
        {"benchmark": "GPQA-Diamond"},
        {"benchmark": "MATH-500"},
        {"benchmark": "GSM8K"},
    ],
    [
        ({"method": "BF16","model": "Qwen3-14B"}, "0.8316 0.7107 0.4495 0.8060 0.9295"),
        ({"method": "FP4 w. Attn-QAT","model": "Qwen3-14B"}, "0.8392 0.7306 0.4394 0.7840 0.9098"),
        ({"method": "BF16","model": "Llama 3.1-70B"}, "0.7928 0.8637 0.4091 0.5300 0.8840"),
        ({"method": "FP4 w. Attn-QAT","model": "Llama 3.1-70B"}, "0.7823 0.8532 0.3838 0.5120 0.8673"),
    ],
    metric="Score",
    direction="higher",
    training="Dolci-Instruct fine-tuning",
)

table(
    8, "Table 4",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WikiText","metric": "Score","direction": "lower"},
    ],
    [
        ({"method": "BF16","model": "Qwen3-14B"}, "0.8044 0.7403 0.5922 0.8140 0.8215 0.5700"),
        ({"method": "FP4","model": "Qwen3-14B"}, "0.7965 0.7214 0.5734 0.8050 0.8052 0.5763"),
        ({"method": "Attn-QAT","model": "Qwen3-14B"}, "0.7984 0.7585 0.6084 0.8034 0.8188 0.5778"),
        ({"method": "BF16","model": "Llama 3.1-70B"}, "0.7881 0.8161 0.6135 0.8575 0.8422 0.2838"),
        ({"method": "FP4","model": "Llama 3.1-70B"}, "0.7577 0.7656 0.6015 0.8463 0.8308 0.3275"),
        ({"method": "Attn-QAT","model": "Llama 3.1-70B"}, "0.7773 0.7940 0.6153 0.8557 0.8351 0.3076"),
    ],
    training="C4 continued pretraining",
    evaluator="lm-eval-harness",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 3 (p. 8), Table 4 (p. 8). The eight VBench measures are separate columns. WikiText follows the downward arrow in Table 4 and is not relabeled as perplexity. Blind preference and speed plots are excluded. Other tables, figures and appendix results remain outside this extraction.")
