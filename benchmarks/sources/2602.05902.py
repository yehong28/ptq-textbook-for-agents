# arXiv | 2602.05902

table(
    6, "Table 1",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16","model": "L3-8B"}, "6.14 8.93 74.31"),
        ({"method": "GPTQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-channel","notes": "Quantization time 550.1 s"}, "24.80±3.20 23.59±1.77 51.68±1.21"),
        ({"method": "GPTQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 547.5 s"}, "9.87±0.28 12.74±0.40 66.82±0.65"),
        ({"method": "GPTAQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-channel","notes": "Quantization time 701.4 s"}, "33.47±12.40 22.00±3.10 51.61±1.80"),
        ({"method": "GPTAQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 715.0 s"}, "9.07±0.33 12.15±0.13 65.77±1.28"),
        ({"method": "LDLQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-channel","notes": "Quantization time 457.4 s"}, "24.65±4.79 23.16±1.92 51.02±1.69"),
        ({"method": "LDLQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 472.5 s"}, "14.99±2.85 14.12±1.47 65.20±2.31"),
        ({"method": "GuidedQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-channel","notes": "Quantization time 2110.1 s"}, "49.79±10.56 40.03±6.55 48.58±0.96"),
        ({"method": "CoreQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-channel","notes": "Quantization time 564.1 s"}, "16.48±2.04 17.13±0.35 53.99±1.15"),
        ({"method": "CoreQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 575.2 s"}, "8.42±0.16 11.79±0.19 68.92±0.58"),
        ({"method": "4-CoreQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-channel","notes": "Quantization time 821.5 s"}, "14.90±0.28 16.98±0.25 55.74±1.01"),
        ({"method": "4-CoreQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 784.0 s"}, "8.60±0.51 11.57±0.10 68.11±1.65"),
        ({"method": "8-CoreQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-channel","notes": "Quantization time 831.6 s"}, "15.85±1.29 16.99±0.39 55.24±2.54"),
        ({"method": "8-CoreQ","weight_bits": "3","model": "L3-8B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 855.1 s"}, "8.47±0.35 11.66±0.25 68.70±1.46"),
        ({"method": "FP16","model": "L2-7B"}, "5.47 6.97 70.47"),
        ({"method": "GPTQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-channel","notes": "Quantization time 461.5 s"}, "9.36±0.24 10.71±0.09 59.41±0.78"),
        ({"method": "GPTQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 467.9 s"}, "6.75±0.06 8.26±0.01 66.14±0.34"),
        ({"method": "GPTAQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-channel","notes": "Quantization time 578.4 s"}, "8.84±0.23 10.04±0.06 60.91±0.52"),
        ({"method": "GPTAQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 590.4 s"}, "6.57±0.03 8.04±0.01 66.34±0.51"),
        ({"method": "LDLQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-channel","notes": "Quantization time 401.8 s"}, "9.42±0.17 10.65±0.11 60.08±0.54"),
        ({"method": "LDLQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 427.8 s"}, "6.64±0.10 8.12±0.05 66.50±0.57"),
        ({"method": "GuidedQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-channel","notes": "Quantization time 1883.0 s"}, "9.01±0.25 10.26±0.07 61.83±0.48"),
        ({"method": "CoreQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-channel","notes": "Quantization time 467.8 s"}, "8.41±0.21 9.61±0.12 61.46±0.50"),
        ({"method": "CoreQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 470.7 s"}, "6.39±0.03 7.86±0.02 67.16±0.34"),
        ({"method": "4-CoreQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-channel","notes": "Quantization time 667.6 s"}, "8.03±0.14 9.41±0.05 62.64±0.89"),
        ({"method": "4-CoreQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 701.2 s"}, "6.31±0.02 7.82±0.01 67.12±0.24"),
        ({"method": "8-CoreQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-channel","notes": "Quantization time 684.6 s"}, "7.97±0.07 9.37±0.01 62.53±0.52"),
        ({"method": "8-CoreQ","weight_bits": "3","model": "L2-7B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 709.4 s"}, "6.31±0.02 7.83±0.02 67.05±0.36"),
        ({"method": "FP16","model": "L2-13B"}, "4.88 6.47 73.23"),
        ({"method": "GPTQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-channel","notes": "Quantization time 763.7 s"}, "6.90±0.04 8.36±0.02 66.26±0.27"),
        ({"method": "GPTQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 820.5 s"}, "5.60±0.03 7.16±0.01 70.93±0.65"),
        ({"method": "GPTAQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-channel","notes": "Quantization time 1015.8 s"}, "6.70±0.04 8.20±0.02 66.83±0.35"),
        ({"method": "GPTAQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 1012.0 s"}, "5.54±0.01 7.10±0.00 71.00±0.11"),
        ({"method": "LDLQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-channel","notes": "Quantization time 704.2 s"}, "6.87±0.05 8.32±0.02 66.97±0.43"),
        ({"method": "LDLQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 719.2 s"}, "5.57±0.02 7.12±0.00 70.97±0.36"),
        ({"method": "GuidedQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-channel","notes": "Quantization time 3170.4 s"}, "6.94±0.02 8.37±0.02 67.18±0.26"),
        ({"method": "CoreQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-channel","notes": "Quantization time 840.1 s"}, "6.78±0.29 8.05±0.10 67.03±0.85"),
        ({"method": "CoreQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 824.3 s"}, "5.53±0.04 7.06±0.03 71.19±0.56"),
        ({"method": "4-CoreQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-channel","notes": "Quantization time 1144.0 s"}, "6.72±0.18 8.01±0.10 67.15±0.99"),
        ({"method": "4-CoreQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 1189.5 s"}, "5.51±0.03 7.04±0.01 70.87±0.27"),
        ({"method": "8-CoreQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-channel","notes": "Quantization time 1199.2 s"}, "6.53±0.07 7.98±0.05 67.86±0.58"),
        ({"method": "8-CoreQ","weight_bits": "3","model": "L2-13B","protocol": "Symmetric per-group","group_size": "128","notes": "Quantization time 1242.0 s"}, "5.50±0.02 7.04±0.01 71.03±0.30"),
    ],

)

table(
    7, "Table 2",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "FP16","model": "Qwen3-8B"}, "9.73 14.65"),
        ({"method": "GPTQ","weight_bits": "3","model": "Qwen3-8B","protocol": "Per-channel","notes": "Quantization time 499.2 s"}, "18.75±0.45 19.69±0.12"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Qwen3-8B","protocol": "Per-channel","notes": "Quantization time 647.2 s"}, "17.63±0.59 19.08±0.28"),
        ({"method": "LDLQ","weight_bits": "3","model": "Qwen3-8B","protocol": "Per-channel","notes": "Quantization time 375.4 s"}, "16.18±0.18 18.49±0.08"),
        ({"method": "CoreQ","weight_bits": "3","model": "Qwen3-8B","protocol": "Per-channel","notes": "Quantization time 553.9 s"}, "15.44±0.23 17.51±0.08"),
        ({"method": "FP16","model": "Phi3-3.8B"}, "6.01 9.11"),
        ({"method": "GPTQ","weight_bits": "3","model": "Phi3-3.8B","protocol": "Per-channel","notes": "Quantization time 266.5 s"}, "15.46±0.50 15.80±0.05"),
        ({"method": "GPTAQ","weight_bits": "3","model": "Phi3-3.8B","protocol": "Per-channel","notes": "Quantization time 335.7 s"}, "12.99±0.28 14.21±0.15"),
        ({"method": "LDLQ","weight_bits": "3","model": "Phi3-3.8B","protocol": "Per-channel","notes": "Quantization time 216.1 s"}, "15.75±0.74 16.03±0.48"),
        ({"method": "CoreQ","weight_bits": "3","model": "Phi3-3.8B","protocol": "Per-channel","notes": "Quantization time 302.1 s"}, "11.86±0.34 13.68±0.32"),
    ],

)

table(
    7, "Table 3",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "FP16","model": "L2-70B"}, "3.32 5.52"),
        ({"method": "GPTQ","weight_bits": "2","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 3301.2 s"}, "181.31±19.81 83.17±5.14"),
        ({"method": "GPTAQ","weight_bits": "2","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 4663.4 s"}, "251.82±80.72 83.59±11.38"),
        ({"method": "LDLQ","weight_bits": "2","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 2753.5 s"}, "193.51±36.21 91.32±10.08"),
        ({"method": "CoreQ","weight_bits": "2","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 4731.9 s"}, "94.97±12.49 38.46±2.37"),
        ({"method": "4-CoreQ","weight_bits": "2","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 6340.9 s"}, "91.68±11.59 39.20±4.62"),
        ({"method": "8-CoreQ","weight_bits": "2","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 7973.7 s"}, "79.07±14.91 37.07±2.54"),
        ({"method": "GPTQ","weight_bits": "3","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 3256.0 s"}, "5.11±0.02 6.77±0.02"),
        ({"method": "GPTAQ","weight_bits": "3","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 4727.5 s"}, "5.09±0.05 6.73±0.01"),
        ({"method": "LDLQ","weight_bits": "3","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 2855.0 s"}, "5.06±0.02 6.73±0.02"),
        ({"method": "CoreQ","weight_bits": "3","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 4785.1 s"}, "4.83±0.03 6.52±0.01"),
        ({"method": "4-CoreQ","weight_bits": "3","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 6264.6 s"}, "4.83±0.02 6.52±0.01"),
        ({"method": "8-CoreQ","weight_bits": "3","model": "L2-70B","protocol": "Per-channel","notes": "Quantization time 8020.5 s"}, "4.82±0.01 6.51±0.00"),
    ],

)

table(
    7, "Table 4",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "L3-8B","kv_bits": "4"},
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "L2-7B","kv_bits": "4"},
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "L2-13B","kv_bits": "4"},
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "L3-8B","kv_bits": "16"},
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "L2-7B","kv_bits": "16"},
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower","model": "L2-13B","kv_bits": "16"},
    ],
    [
        ({"method": "OmniQuant","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "- 15.12±0.21 11.82±0.06 - 12.21±0.09 9.95±0.12"),
        ({"method": "QuaRot+GPTQ","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "8.83±0.19 6.21±0.02 5.48±0.02 7.86±0.06 6.08±0.02 5.35±0.01"),
        ({"method": "QuaRot+GPTAQ","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "8.08±0.02 5.97±0.00 5.30±0.01 7.37±0.02 5.87±0.01 5.17±0.01"),
        ({"method": "QuaRot+CoreQ","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "7.96±0.02 5.93±0.01 5.26±0.00 7.20±0.01 5.82±0.00 5.14±0.00"),
        ({"method": "SpinQuant+GPTQ","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "7.37±0.01 5.95±0.01 5.24±0.01 7.28±0.01 5.89±0.01 5.21±0.01"),
        ({"method": "SpinQuant+GPTAQ","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "7.30±0.00 5.90±0.01 5.22±0.00 7.20±0.01 5.85±0.00 5.19±0.01"),
        ({"method": "SpinQuant+CoreQ","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "7.26±0.01 5.88±0.00 5.21±0.00 7.16±0.01 5.82±0.01 5.15±0.00"),
    ],

)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7), Table 3 (p. 7), Table 4 (p. 7). Table 1 uses five seeds. Reported uncertainties are preserved. The shared FP16 reference is shown once per model. Table 4 keeps perplexities only. OmniQuant on L3-8B was omitted in the paper for exceeding 100. Other tables, figures and appendix results remain outside this extraction.")
