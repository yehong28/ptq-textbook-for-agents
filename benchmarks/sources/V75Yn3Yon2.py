# ICLR | V75Yn3Yon2

table(
    9, "Table 3",
    [
        {"method": "BF16","format": "W16A16","weight_bits": "16","activation_bits": "16"},
        {"method": "RTN","format": "W4A16","weight_bits": "4","activation_bits": "16"},
        {"method": "GPTQ","format": "W4A16","weight_bits": "4","activation_bits": "16"},
        {"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16"},
        {"method": "SQ","format": "W8A8","weight_bits": "8","activation_bits": "8"},
        {"method": "QuaRot","format": "W4A6","weight_bits": "4","activation_bits": "6"},
    ],
    [
        ({"model": "GPT-2 M (355M)","training": "Baseline, 30B tokens"}, "0.8550 1.1097 0.8753 0.8677 0.8565 0.8751"),
        ({"model": "GPT-2 M (355M)","training": "CD, 30B tokens"}, "0.8493 0.8928 0.8714 0.8610 0.8506 0.8643"),
        ({"model": "GPT-2 Large (774M)","training": "Baseline, 30B tokens"}, "0.8106 0.9394 0.8253 0.8230 0.8154 0.8241"),
        ({"model": "GPT-2 Large (774M)","training": "CD, 30B tokens"}, "0.8090 0.8374 0.8225 0.8168 0.8098 0.8180"),
        ({"model": "GPT-2 Large (774M)","training": "Baseline, 60B tokens"}, "0.7898 0.8754 0.8117 0.8011 0.8130 0.8041"),
        ({"model": "GPT-2 Large (774M)","training": "CD, 60B tokens"}, "0.7888 0.8332 0.8105 0.7994 0.7900 0.8020"),
        ({"model": "ModernLM (1B)","training": "Baseline, 30B tokens"}, "0.7732 0.7913 0.7841 0.7798 0.7749 0.7847"),
        ({"model": "ModernLM (1B)","training": "CD, 30B tokens"}, "0.7733 0.7892 0.7831 0.7798 0.7742 0.7845"),
        ({"model": "ModernLM (1B)","training": "Baseline, 60B tokens"}, "0.7565 0.7924 0.7795 0.7662 0.7608 0.7780"),
        ({"model": "ModernLM (1B)","training": "CD, 60B tokens"}, "0.7560 0.7825 0.7711 0.7650 0.7575 0.7709"),
    ],
    benchmark="FineWeb-Edu",
    split="validation",
    metric="Bits per byte",
    direction="lower",
)

coverage("Extracted Table 3 (p. 9). The baseline and CD training runs are separate. Vision pretraining and detection results are omitted. Other tables, figures and appendix results remain outside this extraction.")
