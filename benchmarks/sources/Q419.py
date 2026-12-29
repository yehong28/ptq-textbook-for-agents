# Q419 | PolarQuant: Leveraging Polar Transformation for Key Cache Quantization and Decoding Acceleration

table(
    7, "Table 1",
    [
        {"split": "NtrvQA"},
        {"split": "Qasper"},
        {"split": "MF-en"},
        {"split": "2Wiki"},
        {"split": "Hotpot"},
        {"split": "Musique"},
        {"split": "Lcc"},
        {"split": "RepoBench"},
        {"split": "Avg. ↑"},
    ],
    [
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "Bf16","effective_bits": "16"}, "19.44 37.22 49.69 32.68 41.57 23.99 41.86 48.55 38.88"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "Int-4","effective_bits": "4.25"}, "5.11 8.80 10.60 11.99 5.90 32.82 24.65 22.57 15.30"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "ZipCache4","effective_bits": "4.25"}, "4.35 8.52 12.07 14.14 17.04 7.57 23.68 21.48 13.61"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "KIVI-4","effective_bits": "4.25"}, "19.89 36.52 49.83 32.18 41.51 22.89 40.69 48.72 36.53"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "PolarQuant44","effective_bits": "4.25"}, "19.34 36.48 50.80 32.80 43.25 23.25 38.62 46.76 36.41"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "Int-3","effective_bits": "3.25"}, "3.37 6.96 8.31 9.53 10.79 3.64 22.32 20.69 10.70"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "ZipCache3","effective_bits": "3.25"}, "5.28 7.81 9.38 10.30 12.66 6.36 26.53 22.72 12.63"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "KIVI-2","effective_bits": "3.00"}, "18.39 36.07 47.94 32.51 42.09 23.33 39.50 45.31 35.64"),
        ({"model": "Qwen-2.5-1.5B-Instruct (128K)","method": "PolarQuant33","effective_bits": "3.25"}, "19.09 35.60 49.47 32.16 43.47 23.02 35.77 44.16 35.34"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "Bf16","effective_bits": "16"}, "18.95 21.14 37.70 30.64 27.81 6.94 58.30 52.17 31.71"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "Int-4","effective_bits": "4.25"}, "18.24 21.79 37.56 29.80 26.24 8.83 57.95 52.70 31.64"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "ZipCache4","effective_bits": "4.25"}, "19.53 19.80 36.35 31.47 26.35 8.23 58.91 51.80 31.55"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "KIVI-4","effective_bits": "4.25"}, "18.38 21.16 37.19 31.67 26.90 7.85 58.32 51.99 31.68"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "PolarQuant44","effective_bits": "4.25"}, "18.40 21.37 35.05 30.18 27.92 8.59 58.82 51.95 31.54"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "Int-3","effective_bits": "3.25"}, "16.51 21.41 36.59 29.34 27.59 9.74 57.75 51.42 31.29"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "ZipCache3","effective_bits": "3.25"}, "18.73 20.11 34.32 28.50 26.53 8.39 57.51 51.42 30.69"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "QJL","effective_bits": "3.13"}, "19.13 20.51 35.93 30.74 25.60 5.79 57.79 50.92 30.80"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "KIVI-2","effective_bits": "3.00"}, "18.79 20.46 35.51 27.52 26.36 8.12 56.82 50.26 30.48"),
        ({"model": "Llama-2-7B-Chat (4K)","method": "PolarQuant33","effective_bits": "3.25"}, "19.75 18.26 35.47 31.15 26.60 7.68 58.26 52.41 31.20"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "Bf16","effective_bits": "16"}, "31.38 46.65 56.81 49.46 57.85 32.63 62.88 56.43 49.26"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "Int-4","effective_bits": "4.25"}, "31.76 45.49 56.47 49.52 57.67 32.82 63.17 55.46 49.05"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "ZipCache4","effective_bits": "4.25"}, "32.26 45.97 56.77 49.50 58.67 33.03 63.41 55.97 49.45"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "KIVI-4","effective_bits": "4.25"}, "31.23 47.15 57.14 49.14 58.05 32.67 63.05 56.45 49.36"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "PolarQuant44","effective_bits": "4.25"}, "31.36 46.78 56.72 49.47 58.54 32.23 63.28 56.73 49.39"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "Int-3","effective_bits": "3.25"}, "29.66 45.07 55.15 49.79 58.31 32.73 60.56 54.80 48.26"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "ZipCache3","effective_bits": "3.25"}, "31.98 44.70 55.61 49.16 58.33 31.53 61.93 54.19 48.43"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "QJL","effective_bits": "3.13"}, "32.41 44.75 56.18 48.50 57.34 32.07 61.66 55.99 48.61"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "KIVI-2","effective_bits": "3.00"}, "31.90 45.39 54.96 49.88 58.08 32.25 62.03 54.93 48.68"),
        ({"model": "Llama-3.1-8B-Instruct (128K)","method": "PolarQuant33","effective_bits": "3.25"}, "32.49 46.72 56.56 49.96 58.33 32.20 63.45 56.54 49.53"),
    ],
    benchmark="LongBench",
    metric="Score",
    direction="higher",
)

table(
    7, "Table 2",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","shots": "5","prompt": "CoT"},
    ],
    [
        ({"method": "Bf16","model": "Llama-2 7B-Chat","effective_bits": "16"}, "20.92"),
        ({"method": "Int-4","model": "Llama-2 7B-Chat","effective_bits": "4.25"}, "19.79"),
        ({"method": "ZipCache-4","model": "Llama-2 7B-Chat","effective_bits": "4.25"}, "23.12"),
        ({"method": "KIVI-4","model": "Llama-2 7B-Chat","effective_bits": "4.25"}, "21.61"),
        ({"method": "PolarQuant44","model": "Llama-2 7B-Chat","effective_bits": "4.25"}, "22.61"),
        ({"method": "Bf16","model": "Llama-3.1 8B-Instruct","effective_bits": "16"}, "78.85"),
        ({"method": "Int-4","model": "Llama-3.1 8B-Instruct","effective_bits": "4.25"}, "76.35"),
        ({"method": "ZipCache-4","model": "Llama-3.1 8B-Instruct","effective_bits": "4.25"}, "78.70"),
        ({"method": "KIVI-4","model": "Llama-3.1 8B-Instruct","effective_bits": "4.25"}, "78.32"),
        ({"method": "PolarQuant44","model": "Llama-3.1 8B-Instruct","effective_bits": "4.25"}, "78.77"),
    ],

)

table(
    8, "Table 3",
    [
        {"benchmark": "AIME24"},
        {"benchmark": "AIME25"},
        {"benchmark": "AIME AVG."},
        {"benchmark": "MATH"},
        {"benchmark": "GPQA"},
        {"benchmark": "Overall"},
    ],
    [
        ({"method": "Bf16","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "36.67 23.33 30.00 85.20 39.90 51.70"),
        ({"method": "KIVI-4","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "20.00 23.33 21.67 80.40 33.84 45.30"),
        ({"method": "PolarQuant44","model": "DeepSeek-R1-Distill-Qwen-1.5B"}, "30.00 20.00 25.00 80.20 37.88 47.69"),
        ({"method": "Bf16","model": "DeepSeek-R1-Distill-Llama-8B"}, "50.00 36.67 43.33 91.20 51.52 62.01"),
        ({"method": "ZipCache-4","model": "DeepSeek-R1-Distill-Llama-8B"}, "43.33 43.33 43.33 91.60 48.48 61.13"),
        ({"method": "KIVI-4","model": "DeepSeek-R1-Distill-Llama-8B"}, "43.33 33.33 38.33 89.80 51.01 59.71"),
        ({"method": "PolarQuant44","model": "DeepSeek-R1-Distill-Llama-8B"}, "60.00 36.67 48.33 89.00 50.00 62.44"),
    ],
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7), Table 3 (p. 8). No numeric row for QJL on Qwen in Table 1 or ZipCache on the distilled Qwen in Table 3. Changes relative to baseline are omitted. Other tables, figures and appendix results remain outside this extraction.")
