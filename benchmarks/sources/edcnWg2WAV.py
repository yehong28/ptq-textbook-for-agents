# ICLR | edcnWg2WAV

table(
    7, "Table 1",
    [
        {"benchmark": "GSM8K"},
        {"benchmark": "AIME25"},
        {"benchmark": "AIME26"},
        {"benchmark": "GPQA-Diamond Strict."},
        {"benchmark": "GPQA-Diamond Flex."},
        {"benchmark": "LCB"},
        {"benchmark": "Average"},
    ],
    [
        ({"method": "Baseline","model": "Qwen3.6-35B-A3B","format": "BF16","effective_bits": "16"}, "96.8 91.1 91.1 82.3 83.0 77.6 87.85"),
        ({"model": "Qwen3.6-35B-A3B","method": "GPTQ","effective_bits": "2.250"}, "95.7 80.0 81.1 71.2 72.9 50.1 75.79"),
        ({"model": "Qwen3.6-35B-A3B","method": "MC-MoE","effective_bits": "2.358"}, "96.3 88.9 85.6 71.9 72.6 72.3 83.07"),
        ({"model": "Qwen3.6-35B-A3B","method": "GSQ","effective_bits": "2.125"}, "96.0 84.4 86.7 79.8 80.6 66.4 82.74"),
        ({"model": "Qwen3.6-35B-A3B","method": "TileQ","effective_bits": "2.320"}, "95.2 82.2 86.7 73.7 71.7 49.4 77.24"),
        ({"model": "Qwen3.6-35B-A3B","method": "RTAQ","effective_bits": "2.022"}, "96.6 90.0 93.3 78.6 79.3 70.2 85.81"),
        ({"method": "Baseline","model": "Nemotron-3-Nano-30B-A3B","format": "BF16","effective_bits": "16"}, "96.1 87.8 90.0 72.7 73.1 66.2 82.60"),
        ({"model": "Nemotron-3-Nano-30B-A3B","method": "GPTQ","effective_bits": "2.250"}, "94.7 85.6 80.0 58.9 59.4 51.9 74.27"),
        ({"model": "Nemotron-3-Nano-30B-A3B","method": "MC-MoE","effective_bits": "2.358"}, "94.2 81.1 84.4 63.8 63.8 58.0 76.30"),
        ({"model": "Nemotron-3-Nano-30B-A3B","method": "GSQ","effective_bits": "2.125"}, "93.6 82.2 82.2 38.2 37.7 60.1 71.21"),
        ({"model": "Nemotron-3-Nano-30B-A3B","method": "TileQ","effective_bits": "2.301"}, "94.0 81.1 74.4 60.6 60.4 52.2 72.44"),
        ({"model": "Nemotron-3-Nano-30B-A3B","method": "RTAQ","effective_bits": "2.025"}, "94.3 81.1 85.6 67.2 67.0 60.3 77.68"),
        ({"method": "Baseline","model": "Qwen3-Next-80B-A3B-Thinking","format": "BF16","effective_bits": "16"}, "96.6 85.6 88.9 75.6 75.3 68.2 82.95"),
        ({"model": "Qwen3-Next-80B-A3B-Thinking","method": "GPTQ","effective_bits": "2.250"}, "96.1 78.9 87.8 65.2 63.3 58.3 77.07"),
        ({"model": "Qwen3-Next-80B-A3B-Thinking","method": "MC-MoE","effective_bits": "2.358"}, "96.1 84.4 91.1 59.6 58.8 57.8 77.72"),
        ({"model": "Qwen3-Next-80B-A3B-Thinking","method": "GSQ","effective_bits": "2.125"}, "96.4 83.3 84.4 62.3 58.2 56.0 76.07"),
        ({"model": "Qwen3-Next-80B-A3B-Thinking","method": "TileQ","effective_bits": "2.307"}, "96.1 80.0 87.8 68.2 68.7 61.6 78.79"),
        ({"model": "Qwen3-Next-80B-A3B-Thinking","method": "RTAQ","effective_bits": "2.016"}, "96.4 84.4 88.9 72.2 70.5 64.1 81.03"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    protocol="Average bits per weight in routed experts",
)

coverage("Extracted Table 1 (p. 7). The two GPQA-Diamond scoring columns remain separate. Generation length plots are excluded. Other tables, figures and appendix results remain outside this extraction.")
