# arXiv | 2506.05413

table(
    3, "TABLE I",
    [
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower","model": "LLaMA2 7B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA2 7B"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower","model": "LLaMA3.1 8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA3.1 8B"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower","model": "MistralV3 7B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "MistralV3 7B"},
    ],
    [
        ({"method": "FP16","format": "FP16"}, "5.47 7.26 6.24 9.54 5.32 8.47"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "8.33 11.69 9.83 15.78 6.41 10.01"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "7.51 10.47 9.48 15.02 6.19 9.78"),
    ],

)

table(
    4, "TABLE II",
    [
        {"benchmark": "ARC-C"},
        {"benchmark": "ARC-E"},
        {"benchmark": "HellaSwag"},
        {"benchmark": "LAMBADA"},
        {"benchmark": "PICA"},
        {"benchmark": "WinoGrande"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "FP16","format": "FP16","model": "LLaMA2 7B"}, "46.33 74.62 75.99 73.92 79.00 69.14 69.61"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA2 7B"}, "35.41 59.43 65.14 58.22 73.23 59.91 55.94"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA2 7B"}, "38.57 65.32 67.82 62.72 74.97 61.80 59.83"),
        ({"method": "FP16","format": "FP16","model": "LLaMA3.1 8B"}, "53.58 81.23 78.90 75.82 81.28 73.64 73.12"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA3.1 8B"}, "40.96 67.34 68.75 58.24 74.81 66.38 60.69"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA3.1 8B"}, "41.98 67.85 70.59 64.51 74.86 65.27 62.88"),
        ({"method": "FP16","format": "FP16","model": "MistralV3 7B"}, "52.30 78.20 80.42 75.33 82.26 73.88 73.08"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "MistralV3 7B"}, "45.22 72.26 75.14 69.40 79.22 68.82 66.86"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "MistralV3 7B"}, "46.59 73.19 75.97 70.33 79.11 68.11 67.47"),
    ],
    metric="Accuracy",
    direction="higher",
    shots="0",
    unit="%",
    notes="The table header says PICA. Section IV.A names PIQA.",
)

table(
    4, "TABLE III",
    [
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "Wiki"}, "7.51 10.47 63.96"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "C4"}, "7.49 10.45 64.32"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "PTB"}, "7.53 10.50 62.68"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","calibration": "Random"}, "7.75 10.78 64.06"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "8.33 11.69 76.61"),
    ],
    model="LLaMA2 7B",
)

table(
    4, "TABLE IV",
    [
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Six-task average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","format": "FP16","model": "LLaMA2 7B"}, "5.47 7.26 69.61"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA2 7B","protocol": "GPTQ weight quantization"}, "6.11 8.31 65.32"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA2 7B","protocol": "GPTQ weight quantization"}, "6.11 8.42 65.64"),
        ({"method": "FP16","format": "FP16","model": "LLaMA3.1 8B"}, "6.24 9.54 73.12"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA3.1 8B","protocol": "GPTQ weight quantization"}, "8.12 13.16 65.65"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "LLaMA3.1 8B","protocol": "GPTQ weight quantization"}, "8.24 13.33 65.43"),
        ({"method": "FP16","format": "FP16","model": "MistralV3 7B"}, "5.32 8.47 73.08"),
        ({"method": "QuaRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "MistralV3 7B","protocol": "GPTQ weight quantization"}, "5.79 9.19 69.51"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "MistralV3 7B","protocol": "GPTQ weight quantization"}, "5.81 9.24 69.45"),
    ],

)

table(
    5, "TABLE V",
    [
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Six-task average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","format": "FP16"}, "5.47 7.26 69.61"),
        ({"method": "SpinQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","protocol": "SpinQuant rotation matrices"}, "6.32 9.47 61.68"),
        ({"method": "SmoothRot","format": "W4A4","weight_bits": "4","activation_bits": "4","protocol": "SpinQuant rotation matrices"}, "6.47 9.56 61.13"),
    ],
    model="LLaMA2 7B",
)

coverage("Extracted TABLE I (p. 3), TABLE II (p. 4), TABLE III (p. 4), TABLE IV (p. 4), TABLE V (p. 5). Tables I–V retain the separate calibration, weight quantization and rotation experiments. The migration-strength curve is not transcribed. Other tables, figures and appendix results remain outside this extraction.")
