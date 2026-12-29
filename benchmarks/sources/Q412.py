# Q412 | CodeGEMM: A Codebook-Centric Approach to Efficient GEMM in Quantized LLMs

table(
    9, "Table 4",
    [
        {"benchmark": "Decoding","metric": "Throughput","unit": "tok/s","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "WG","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "FP16","effective_bits": "16.000"}, "103.8 68.39 73.95 79.2 79.63 55.03 71.26"),
        ({"method": "FlexRound-q2g128 [12]","effective_bits": "2.125"}, "205.3 24.27 55.16 43.78 24.75 24.57 41.65"),
        ({"method": "AQLM-2x8 [5]","effective_bits": "2.005"}, "124.5 42.29 58.25 61.40 46.25 30.89 47.82"),
        ({"method": "AQLM-2x8 [5] +PV-Tuning","effective_bits": "2.005"}, "124.5 55.13 69.14 72.43 71.25 45.73 62.74"),
        ({"method": "AQLM-1x16 [5]","effective_bits": "2.213"}, "49.0 58.74 68.75 70.21 73.99 46.16 63.57"),
        ({"method": "AQLM-1x16 [5] +PV-Tuning","effective_bits": "2.213"}, "49.0 60.72 70.24 74.33 74.92 48.89 65.82"),
        ({"method": "CodeGEMM-m1v4g128","effective_bits": "2.126"}, "228.3 45.16 58.96 63.07 63.97 38.48 53.93"),
        ({"method": "CodeGEMM-m1v4g128 +PV-Tuning","effective_bits": "2.126"}, "228.3 57.42 69.06 73.85 73.15 46.33 63.96"),
        ({"method": "CodeGEMM-m2v8g128","effective_bits": "2.127"}, "214.4 42.83 60.54 62.84 60.14 37.03 52.67"),
        ({"method": "CodeGEMM-m2v8g128 +PV-Tuning","effective_bits": "2.127"}, "214.4 55.42 68.75 73.02 73.91 47.70 63.76"),
    ],
    model="Llama-3.1-8B-Instruct",
)

table(
    10, "Table 5",
    [
        {"benchmark": "Decoding","metric": "Throughput","unit": "tok/s","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "WG","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "HS","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-E","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "FP16","effective_bits": "16.000"}, "OOM 78.58 79.64 85.03 86.66 64.93 78.97"),
        ({"method": "GPTQ-q2g128","effective_bits": "2.125"}, "41.7 26.35 53.04 49.04 48.95 29.52 41.38"),
        ({"method": "FlexRound-q2g128","effective_bits": "2.125"}, "41.7 26.70 53.59 50.67 25.13 24.83 36.58"),
        ({"method": "AQLM-2x8","effective_bits": "2.002"}, "19.0 61.45 59.59 52.83 48.82 28.67 50.27"),
        ({"method": "AQLM-1x16","effective_bits": "2.055"}, "5.5 73.07 76.16 80.83 82.20 57.17 73.89"),
        ({"method": "CodeGEMM-m1v4g128","effective_bits": "2.125"}, "51.2 68.15 74.90 75.37 79.42 52.73 70.11"),
        ({"method": "CodeGEMM-m1v4g32","effective_bits": "2.500"}, "49.1 71.21 76.64 79.43 82.41 56.06 73.15"),
    ],
    model="Llama-3.1-70B",
)

coverage("Extracted Table 4 (p. 9), Table 5 (p. 10). PV-Tuning rows retain their parent method. Table 4 defines the task shots. Kernel-level tables remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
