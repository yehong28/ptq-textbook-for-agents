# ICLR | lOAjZwcSJk

table(
    7, "Table 1",
    [
        {"benchmark": "AIME24"},
        {"benchmark": "MATH500"},
    ],
    [
        ({"method": "FP16","kv_bits": "16/16","effective_bits": "16.0","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 12 477 ±243, 3857 ±13."}, "61.1±1.8 82.6±0.3"),
        ({"method": "KIVI","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 12 794 ±188, 3957 ±4."}, "55.5±4.0 77.8±0.3"),
        ({"method": "QuaRot","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 12 732 ±112, 3907 ±14."}, "56.7±1.9 78.9±0.1"),
        ({"method": "KVQuant-1%","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 14 794 ±131, 5021 ±26."}, "40.0±1.9 67.5±0.9"),
        ({"method": "PolarQuant","kv_bits": "4/2","effective_bits": "3.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 13 578 ±208, 5259 ±35."}, "52.2±3.3 71.1±0.9"),
        ({"method": "TurboQuant","kv_bits": "3/3","effective_bits": "4.6","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 13 642 ±151, 3917 ±9."}, "48.9±1.1 77.0±0.5"),
        ({"method": "Kitty","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 13 123 ±111, 3834 ±23."}, "53.3±5.1 78.5±0.5"),
        ({"method": "KVarN (ours)","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 12 408 ±193, 3925 ±22."}, "60.0±0.6 79.2±0.2"),
        ({"method": "FP16","kv_bits": "16/16","effective_bits": "16.0","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 11 747 ±200, 2839 ±20."}, "62.2±0.9 84.9±0.5"),
        ({"method": "KIVI","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 12 529 ±283, 3180 ±16."}, "57.8±1.1 74.4±0.5"),
        ({"method": "QuaRot","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 12 284 ±256, 3029 ±54."}, "58.9±1.1 77.0±0.4"),
        ({"method": "KVQuant-1%","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 13 479 ±174, 3588 ±21."}, "55.6±2.9 72.3±2.9"),
        ({"method": "PolarQuant","kv_bits": "4/2","effective_bits": "3.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 12 347 ±30, 3023 ±12."}, "60.0±1.1 75.8±0.6"),
        ({"method": "TurboQuant","kv_bits": "3/3","effective_bits": "4.5","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 13 059 ±129, 3250 ±32."}, "52.2±2.9 74.2±0.1"),
        ({"method": "Kitty","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 12 226 ±148, 3171 ±43."}, "55.6±6.8 74.5±0.3"),
        ({"method": "KVarN (ours)","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 11 598 ±136, 2984 ±39."}, "61.7±1.0 84.8±0.4"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
)

table(
    7, "Table 2",
    [
        {"benchmark": "HumanEval"},
    ],
    [
        ({"method": "FP16","kv_bits": "16/16","effective_bits": "16.0","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 2764 ±162."}, "88.8±1.0"),
        ({"method": "KIVI","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 3292 ±25."}, "86.4±0.8"),
        ({"method": "QuaRot","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 3255 ±51."}, "86.3±1.1"),
        ({"method": "KVQuant-1%","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 4594 ±35."}, "85.2±0.4"),
        ({"method": "PolarQuant","kv_bits": "4/2","effective_bits": "3.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 3811 ±170."}, "80.3±1.4"),
        ({"method": "TurboQuant","kv_bits": "3/3","effective_bits": "4.6","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 3269 ±83."}, "86.2±1.1"),
        ({"method": "Kitty","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 3085 ±94."}, "86.8±0.5"),
        ({"method": "KVarN (ours)","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Qwen3-4B","notes": "Mean ± standard error. Token counts in benchmark order: 3192 ±48."}, "88.4±0.2"),
        ({"method": "FP16","kv_bits": "16/16","effective_bits": "16.0","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 3015 ±30."}, "88.9±0.6"),
        ({"method": "KIVI","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 4929 ±122."}, "74.6±1.4"),
        ({"method": "QuaRot","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 3216 ±5."}, "87.0±1.4"),
        ({"method": "KVQuant-1%","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 4017 ±70."}, "85.6±0.8"),
        ({"method": "PolarQuant","kv_bits": "4/2","effective_bits": "3.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 3378 ±77."}, "86.8±0.2"),
        ({"method": "TurboQuant","kv_bits": "3/3","effective_bits": "4.6","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 3569 ±44."}, "88.0±0.8"),
        ({"method": "Kitty","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 3697 ±85."}, "82.7±0.4"),
        ({"method": "KVarN (ours)","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform","model": "Phi-4-14B","notes": "Mean ± standard error. Token counts in benchmark order: 3220 ±43."}, "88.2±0.2"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
)

table(
    8, "Table 3",
    [
        {"prompt": "Strict","model": "Qwen3-4B"},
        {"prompt": "Loose","model": "Qwen3-4B"},
        {"prompt": "Strict","model": "Llama-3.1-8B"},
        {"prompt": "Loose","model": "Llama-3.1-8B"},
        {"prompt": "Strict","model": "Phi-4-14B"},
        {"prompt": "Loose","model": "Phi-4-14B"},
    ],
    [
        ({"method": "FP16","kv_bits": "16/16","effective_bits": "16.0","mixed_precision": "Uniform"}, "81.2±0.2 86.1±0.4 72.8±0.3 81.4±0.4 63.8±0.3 70.2±0.1"),
        ({"method": "KIVI","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform"}, "79.4±0.1 85.4±0.6 72.2±0.4 80.3±0.3 60.9±0.4 68.1±0.2"),
        ({"method": "QuaRot","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform"}, "79.1±0.4 85.3±0.5 70.7±0.5 79.6±0.3 62.6±0.3 68.2±0.1"),
        ({"method": "KVQuant-1%","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed"}, "74.9±0.5 81.9±0.2 57.7±0.3 61.4±0.3 61.4±0.3 61.8±0.5"),
        ({"method": "PolarQuant","kv_bits": "4/2","effective_bits": "3.3","mixed_precision": "Uniform"}, "79.2±0.3 85.4±0.2 71.2±0.9 79.6±0.6 62.3±0.2 68.3±0.1"),
        ({"method": "TurboQuant","kv_bits": "3/3","effective_bits": "4.6","mixed_precision": "Uniform"}, "79.9±0.1 85.7±0.1 66.9±0.5 76.0±0.1 59.2±0.5 69.3±0.3"),
        ({"method": "Kitty","kv_bits": "2/2","effective_bits": "2.4","mixed_precision": "Mixed"}, "79.2±0.1 85.3±0.2 70.7±0.5 79.3±0.4 63.2±0.2 68.4±0.3"),
        ({"method": "KVarN (ours)","kv_bits": "2/2","effective_bits": "2.3","mixed_precision": "Uniform"}, "80.6±0.4 85.9±0.2 72.4±0.1 80.9±0.2 63.7±0.1 69.9±0.2"),
    ],
    benchmark="IFEval",
    metric="Prompt-level accuracy",
    direction="higher",
    unit="%",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7), Table 3 (p. 8). Accuracy with reported uncertainty. Accompanying generation lengths are recorded in row notes. K/V is the key and value precision pair. TurboQuant carries the vLLM footnote. Other tables, figures and appendix results remain outside this extraction.")
