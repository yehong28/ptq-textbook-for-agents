# ICLR | V85HbymBLW

table(
    8, "Table 3",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PTQ","metric": "Memory","unit": "GB","direction": "lower"},
    ],
    [
        ({"method": "FP16","model": "OPT-125M","format": "FP16"}, "27.65 26.56 -"),
        ({"method": "GPTQ","weight_bits": "3","model": "OPT-125M","calibration": "C4","notes": "GPU runtime 19.8 s"}, "52.95 42.88 1.05"),
        ({"method": "BRECQ","weight_bits": "3","model": "OPT-125M","calibration": "C4","notes": "GPU runtime 1.06 hr"}, "34.07 31.44 3.07"),
        ({"method": "AffineQuant","weight_bits": "3","model": "OPT-125M","calibration": "C4","notes": "GPU runtime 16.7 min"}, "36.15 32.78 3.14"),
        ({"method": "aespa","weight_bits": "3","model": "OPT-125M","calibration": "C4","notes": "GPU runtime 2.81 min"}, "34.53 31.41 1.52"),
        ({"method": "LogART","weight_bits": "3","model": "OPT-125M","calibration": "C4","notes": "GPU runtime 1.25 min"}, "31.52 29.98 0.75"),
        ({"method": "FP16","model": "OPT-1.3B","format": "FP16"}, "14.63 16.07 -"),
        ({"method": "GPTQ","weight_bits": "3","model": "OPT-1.3B","calibration": "C4","notes": "GPU runtime 2.44 min"}, "20.36 20.53 4.08"),
        ({"method": "BRECQ","weight_bits": "3","model": "OPT-1.3B","calibration": "C4","notes": "GPU runtime 4.57 hr"}, "16.09 17.46 15.4"),
        ({"method": "AffineQuant","weight_bits": "3","model": "OPT-1.3B","calibration": "C4","notes": "GPU runtime 1.10 hr"}, "17.26 18.27 9.23"),
        ({"method": "aespa","weight_bits": "3","model": "OPT-1.3B","calibration": "C4","notes": "GPU runtime 31.8 min"}, "16.07 17.40 5.07"),
        ({"method": "LogART","weight_bits": "3","model": "OPT-1.3B","calibration": "C4","notes": "GPU runtime 11.0 min"}, "15.53 17.29 4.18"),
        ({"method": "FP16","model": "OPT-6.7B","format": "FP16"}, "10.86 12.71 -"),
        ({"method": "GPTQ","weight_bits": "3","model": "OPT-6.7B","calibration": "C4","notes": "GPU runtime 12.2 min"}, "13.01 14.61 12.3"),
        ({"method": "AffineQuant","weight_bits": "3","model": "OPT-6.7B","calibration": "C4","notes": "GPU runtime 4.54 hr"}, "12.30 13.80 23.4"),
        ({"method": "aespa","weight_bits": "3","model": "OPT-6.7B","calibration": "C4","notes": "GPU runtime 4.42 hr"}, "11.35 13.42 14.3"),
        ({"method": "LogART","weight_bits": "3","model": "OPT-6.7B","calibration": "C4","notes": "GPU runtime 1.45 hr"}, "11.11 13.37 17.1"),
        ({"method": "FP16","model": "LLaMA2-7B","format": "FP16"}, "5.47 7.26 -"),
        ({"method": "GPTQ","weight_bits": "3","model": "LLaMA2-7B","calibration": "C4","notes": "GPU runtime 10.4 min"}, "8.66 11.24 8.28"),
        ({"method": "AffineQuant","weight_bits": "3","model": "LLaMA2-7B","calibration": "C4","notes": "GPU runtime 5.01 hr"}, "6.80 9.06 23.7"),
        ({"method": "aespa","weight_bits": "3","model": "LLaMA2-7B","calibration": "C4","notes": "GPU runtime 3.39 hr"}, "6.45 8.51 21.2"),
        ({"method": "LogART","weight_bits": "3","model": "LLaMA2-7B","calibration": "C4","notes": "GPU runtime 1.24 hr"}, "6.31 8.38 20.8"),
        ({"method": "FP16","model": "LLaMA3-8B","format": "FP16"}, "6.14 9.45 -"),
        ({"method": "GPTQ","weight_bits": "3","model": "LLaMA3-8B","calibration": "C4","notes": "GPU runtime 12.5 min"}, "11.14 13.86 10.6"),
        ({"method": "aespa","weight_bits": "3","model": "LLaMA3-8B","calibration": "C4","notes": "GPU runtime 3.68 hr"}, "8.95 12.59 20.0"),
        ({"method": "LogART","weight_bits": "3","model": "LLaMA3-8B","calibration": "C4","notes": "GPU runtime 1.46 hr"}, "8.19 12.44 21.6"),
    ],

)

coverage("Extracted Table 3 (p. 8). GPU runtime is recorded in notes. BRECQ out-of-memory rows and unavailable results are absent. The CNN and ablation panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
