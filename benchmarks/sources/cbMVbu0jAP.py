# ICLR | cbMVbu0jAP

table(
    6, "Table 1",
    [
        {"benchmark": "AIME25"},
        {"benchmark": "GPQA"},
        {"benchmark": "MATH-500"},
        {"benchmark": "HumanEval"},
        {"benchmark": "LCB1055"},
        {"benchmark": "Avg."},
    ],
    [
        ({"model": "Qwen3-4B-Thinking-2507","method": "BF16"}, "72.22±5.09 65.32±1.05 96.60±0.20 95.73±0.61 74.63±0.71 80.90"),
        ({"model": "Qwen3-4B-Thinking-2507","method": "RRC-KV"}, "67.78±5.09 67.00±1.91 97.00±0.53 96.54±1.27 71.85±0.57 80.03"),
        ({"model": "Qwen3-4B-Thinking-2507","method": "OSCAR"}, "58.89±5.09 61.79±2.78 96.33±0.46 94.31±1.54 67.68±0.50 75.80"),
        ({"model": "Qwen3-4B-Thinking-2507","method": "OScaR official"}, "65.56±1.93 61.45±2.04 94.00±1.04 94.10±0.93 69.57±0.81 76.94"),
        ({"model": "Qwen3-4B-Thinking-2507","method": "TurboQuant"}, "18.89±1.92 49.83±3.04 74.13±1.30 9.15±1.61 1.93±0.48 30.79"),
        ({"model": "Qwen3-8B","method": "BF16"}, "58.89±6.94 59.26±1.91 96.73±0.12 89.63±1.22 69.76±1.30 74.86"),
        ({"model": "Qwen3-8B","method": "RRC-KV"}, "66.67±6.67 57.91±2.59 95.53±0.76 89.84±0.93 67.96±1.15 75.58"),
        ({"model": "Qwen3-8B","method": "OSCAR"}, "62.22±7.70 54.38±1.05 96.07±0.76 85.17±0.35 51.00±0.50 69.76"),
        ({"model": "Qwen3-8B","method": "OScaR official"}, "62.22±1.92 52.70±1.78 95.73±0.81 80.90±4.66 55.20±0.48 69.35"),
        ({"model": "Qwen3-8B","method": "TurboQuant"}, "41.11±3.85 52.36±2.60 91.80±0.72 69.92±0.93 28.91±0.41 56.82"),
        ({"model": "Qwen3-32B","method": "BF16"}, "66.67±6.67 61.28±2.04 95.93±0.46 95.12±1.61 77.85±0.85 79.37"),
        ({"model": "Qwen3-32B","method": "RRC-KV"}, "66.67±6.67 61.62±1.75 95.53±0.23 94.51±1.61 75.64±0.96 78.79"),
        ({"model": "Qwen3-32B","method": "OSCAR"}, "67.78±3.85 62.63±1.34 91.87±1.21 62.40±2.75 37.41±2.36 64.42"),
        ({"model": "Qwen3-32B","method": "OScaR official"}, "66.67±3.33 62.63±2.63 95.00±1.31 91.66±0.70 74.31±0.28 78.05"),
        ({"model": "Qwen3-32B","method": "TurboQuant"}, "72.22±5.09 61.96±2.92 93.60±0.53 93.70±0.93 59.43±1.53 76.18"),
        ({"model": "GLM-4.7","method": "BF16"}, "82.22±1.92 79.63±2.78 96.87±0.58 94.71±0.70 71.66±0.47 85.02"),
        ({"model": "GLM-4.7","method": "RRC-KV"}, "82.22±5.09 77.27±0.51 96.40±0.20 94.51±2.20 68.25±0.34 83.73"),
        ({"model": "GLM-4.7","method": "OSCAR"}, "81.11±3.85 76.26±0.51 96.73±0.50 92.88±0.93 68.88±1.07 83.17"),
        ({"model": "GLM-4.7","method": "TurboQuant"}, "80.00±6.67 77.27±1.82 96.20±0.53 93.49±1.54 69.23±1.00 83.24"),
    ],
    metric="Accuracy",
    direction="higher",
    unit="%",
    protocol="Mean ± sample SD over three generation runs per fixed fit",
)

coverage("Extracted Table 1 (p. 6). OScaR official and OSCAR are distinct rows. The 64K bits-per-element column, calibration and long-context panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
