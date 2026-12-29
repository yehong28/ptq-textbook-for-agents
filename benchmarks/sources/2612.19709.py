# arXiv | 2612.19709

table(
    6, "Table 3",
    [
        {"model": "Qwen2.5-7B"},
        {"model": "Qwen3-4B"},
        {"model": "Llama-3.1-8B"},
    ],
    [
        ({"method": "16-bit"}, "80.2 85.4 71.3"),
        ({"method": "TQ-All (k3v4)"}, "0.0 48.4 61.6"),
        ({"method": "TQ-Skip (k3v4)"}, "79.2 81.5 62.7"),
        ({"method": "TQ-All (k3v4) + PRO-KV"}, "78.9 82.9 64.6"),
        ({"method": "int4"}, "0.0 83.1 69.4"),
        ({"method": "int4 + PRO-KV"}, "80.4 84.2 69.7"),
        ({"method": "q4_0"}, "0.0 84.2 69.1"),
        ({"method": "q4_0 + PRO-KV"}, "80.3 83.9 71.4"),
    ],
    benchmark="GSM8K",
    metric="Strict accuracy",
    direction="higher",
    unit="%",
    protocol="Authors’ reimplementations",
)

table(
    6, "Table 4",
    [
        {"model": "Qwen3-4B"},
        {"model": "R1-Distill-Llama-8B"},
        {"model": "Phi-4-Reasoning"},
    ],
    [
        ({"method": "16-bit"}, "41 22 38"),
        ({"method": "TQ-All (k3v4)"}, "1 16 32"),
        ({"method": "TQ-Skip (k3v4)"}, "33 16 32"),
        ({"method": "TQ-All (k3v4) + PRO-KV"}, "38 15 35"),
        ({"method": "int4"}, "36 17 36"),
        ({"method": "int4 + PRO-KV"}, "37 21 40"),
    ],
    benchmark="AIME 2024 and 2025 combined",
    metric="Problems solved",
    unit="out of 60",
    direction="higher",
    protocol="vLLM, PRO-KV prototype where indicated",
)

table(
    8, "Table 5",
    [
        {"model": "Qwen2.5-7B","protocol": "(32K)"},
        {"model": "Qwen3-4B","protocol": "(32K)"},
        {"model": "Llama-3.1-8B","protocol": "(128K)"},
        {"model": "GLM-4.6V-Flash","protocol": "(128K)"},
        {"model": "Ministral-3-8B","protocol": "(256K)"},
        {"model": "Qwen3.5-9B","protocol": "(256K)"},
    ],
    [
        ({"method": "16-bit","evaluator": "vLLM except Ministral-3-8B TQ-Skip in authors’ reimplementation"}, "83 97 68 84 70 100"),
        ({"method": "TQ-All (k3v4)","evaluator": "Authors’ reimplementation"}, "0 0 26 18 29 99"),
        ({"method": "TQ-Skip (k3v4)","evaluator": "vLLM except Ministral-3-8B TQ-Skip in authors’ reimplementation"}, "71 94 33 22 34 99"),
        ({"method": "TQ-All (k3v4) + PRO-KV","evaluator": "Authors’ reimplementation"}, "81 92 48 78 49 99"),
        ({"method": "TQ-All (4-Bit)","evaluator": "Authors’ reimplementation"}, "0 77 45 66 58 100"),
        ({"method": "TQ-All (4-Bit) + PRO-KV","evaluator": "Authors’ reimplementation"}, "82 94 67 87 63 100"),
        ({"method": "int4","evaluator": "Authors’ reimplementation"}, "0 95 48 67 56 100"),
        ({"method": "int4 + PRO-KV","evaluator": "Authors’ reimplementation"}, "82 97 53 84 57 100"),
    ],
    benchmark="RULER",
    metric="Multi-key retrieval accuracy",
    direction="higher",
    unit="%",
    notes="100 prompts.",
)

table(
    8, "Table 6",
    [
        {"model": "Qwen2.5-7B","protocol": "(32K)","format": "TQ-All (k3v4)"},
        {"model": "Qwen2.5-7B","protocol": "(32K)","format": "int4"},
        {"model": "Qwen3-4B","protocol": "(32K)","format": "TQ-All (k3v4)"},
        {"model": "Llama-3.1-8B","protocol": "(128K)","format": "TQ-All (k3v4)"},
        {"model": "GLM-4.6V-Flash","protocol": "(128K)","format": "TQ-All (k3v4)"},
        {"model": "GLM-4.6V-Flash","protocol": "(128K)","format": "int4"},
        {"model": "Ministral-3-8B","protocol": "(256K)","format": "TQ-All (k3v4)"},
    ],
    [
        ({"method": "Alone"}, "0 0 0 26 18 67 29"),
        ({"method": "+ Post-RoPE"}, "11 81 89 15 76 84 42"),
        ({"method": "+ Calibrated"}, "82 83 94 31 74 74 50"),
        ({"method": "+ PRO-KV"}, "81 82 92 48 78 84 49"),
    ],
    benchmark="RULER",
    metric="Multi-key retrieval accuracy",
    direction="higher",
    unit="%",
    notes="100 prompts on the subset significantly rescued in Table 5. Dagger significance markers omitted.",
    evaluator="Authors’ reimplementation",
)

coverage("Extracted Table 3 (p. 6), Table 4 (p. 6), Table 5 (p. 8), Table 6 (p. 8). Task and maximum-context results with controls. Diagnostic key-error tables are omitted. Other tables, figures and appendix results remain outside this extraction.")
