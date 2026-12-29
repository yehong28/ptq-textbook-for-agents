# ICLR | XPIEkFdEDi

table(
    8, "Table 2",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "ARC-Challenge","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-Easy","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "CSR Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","format": "16 bits"}, "65.02 53.41 77.69 79.15 80.74 72.61 72.72"),
        ({"method": "AWQ","format": "2 bits"}, "24.12 25.34 25.59 26.63 51.52 48.93 35.60"),
        ({"method": "Any-Precision LLM","format": "2 bits"}, "24.66 25.00 35.61 29.28 56.26 52.09 39.65"),
        ({"method": "ShiftAddLLM","format": "2 bits"}, "24.83 25.85 41.96 44.72 58.54 57.85 45.78"),
        ({"method": "Proposed (Fixed-prec.)","format": "2 bits"}, "35.96 36.60 63.22 62.56 73.45 58.64 58.89"),
        ({"method": "Proposed (Multi-prec.)","format": "2 bits"}, "35.32 37.03 62.50 62.61 73.88 57.54 58.71"),
        ({"method": "AWQ","format": "3 bits"}, "47.28 44.51 71.97 75.53 78.85 65.69 67.31"),
        ({"method": "Any-Precision LLM","format": "3 bits"}, "55.53 45.22 71.96 71.31 79.43 64.32 66.45"),
        ({"method": "ShiftAddLLM","format": "3 bits"}, "56.53 47.61 74.54 73.65 78.02 72.85 69.33"),
        ({"method": "Proposed (Fixed-prec.)","format": "3 bits"}, "59.41 48.46 76.73 75.29 79.22 71.98 70.34"),
        ({"method": "Proposed (Multi-prec.)","format": "3 bits"}, "58.28 46.76 76.05 74.39 79.38 69.93 69.30"),
        ({"method": "AWQ","format": "4 bits"}, "60.49 51.82 75.42 77.98 79.38 72.35 71.39"),
        ({"method": "Any-Precision LLM","format": "4 bits"}, "64.04 53.32 79.97 78.11 80.25 71.19 72.57"),
        ({"method": "ShiftAddLLM","format": "4 bits"}, "63.50 51.54 79.50 77.39 80.36 74.03 72.56"),
        ({"method": "Proposed (Fixed-prec.)","format": "4 bits"}, "63.90 52.65 80.09 77.74 81.07 72.69 72.85"),
        ({"method": "Proposed (Multi-prec.)","format": "4 bits"}, "63.15 51.96 78.79 77.28 80.58 73.24 72.37"),
    ],
    model="Llama-3.1-8B",
)

coverage("Extracted Table 2 (p. 8). The CSR average excludes MMLU. Perplexity, kernel and end-to-end runtime panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
