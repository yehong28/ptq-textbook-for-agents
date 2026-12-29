# ICLR | TlO7NHkqAg

table(
    8, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Five-task average","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Arithmetic cost","metric": "Energy ratio","direction": "lower"},
    ],
    [
        ({"method": "FP16 (baseline)","model": "LLaMA-2-7B"}, "5.47 6.97 69.05 1.00"),
        ({"method": "Ours","weight_bits": "4","model": "LLaMA-2-7B","protocol": "Step-by-step"}, "6.63 9.23 65.26 0.022"),
        ({"method": "FP16 (baseline)","model": "LLaMA-2-13B"}, "4.88 6.47 71.74 1.00"),
        ({"method": "Ours","weight_bits": "4","model": "LLaMA-2-13B","protocol": "Step-by-step"}, "5.39 7.44 70.04 0.020"),
        ({"method": "FP16 (baseline)","model": "LLaMA-2-70B"}, "3.32 5.71 76.56 1.00"),
        ({"method": "Ours","weight_bits": "4","model": "LLaMA-2-70B","protocol": "Step-by-step"}, "3.65 5.97 74.64 0.016"),
        ({"method": "FP16 (baseline)","model": "LLaMA-3-8B"}, "6.14 8.88 72.69 1.00"),
        ({"method": "Ours","weight_bits": "4","model": "LLaMA-3-8B","protocol": "Step-by-step"}, "7.93 13.30 67.90 0.021"),
        ({"method": "FP16 (baseline)","model": "Qwen2.5-7B-Inst."}, "8.20 14.37 71.25 1.00"),
        ({"method": "Ours","weight_bits": "4","model": "Qwen2.5-7B-Inst.","protocol": "Step-by-step"}, "8.44 14.74 70.78 0.020"),
        ({"method": "FP16 (baseline)","model": "Qwen2.5-32B-Inst."}, "5.13 10.44 75.16 1.00"),
        ({"method": "Ours","weight_bits": "4","model": "Qwen2.5-32B-Inst.","protocol": "Step-by-step"}, "5.80 10.88 74.59 0.016"),
    ],

)

table(
    8, "Table 3",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Five-task average","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Spiking layers","metric": "Average firing rate","direction": "lower"},
    ],
    [
        ({"method": "Baseline"}, "1276.09 1408.14 44.60 1.53"),
        ({"method": "+ Basis Augmentation"}, "7.98 13.54 71.67 2.32"),
        ({"method": "+ L act (Ours)"}, "8.05 13.78 71.97 1.42"),
        ({"method": "w/o Relaxation Steps"}, "13.88 25.43 59.12 0.86"),
    ],
    model="Qwen2.5-7B-Instruct",
)

coverage("Extracted Table 2 (p. 8), Table 3 (p. 8). Only the FP16 controls and proposed method are retained in Table 2. Other baselines and the first comparison have interleaved fields in the archived extraction. Table 3 contains the separate activity ablation. Other tables, figures and appendix results remain outside this extraction.")
