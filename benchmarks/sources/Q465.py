# Q465 | Irrational Complex Rotations Empower Low-bit Optimizers

table(
    8, "Table 3",
    [
        {"benchmark": "PG-19","metric": "Training memory","unit": "GB","direction": "lower"},
        {"benchmark": "PG-19","metric": "Step time","unit": "s","direction": "lower"},
        {"benchmark": "PG-19","metric": "Training loss","direction": "lower"},
        {"benchmark": "Proof-pile","metric": "Perplexity","direction": "lower","split": "test"},
        {"benchmark": "ARC-Challenge","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Hellaswag","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "FP32 (32)"}, "19.47 9.77 2.423 5.17 32.51 58.65 56.55 73.18 55.22"),
        ({"method": "FP16 (16)"}, "15.53 8.93 >10⁴ 105.36 24.57 24.52 17.19 49.02 28.83"),
        ({"method": "Linear-Quant (16)","notes": "N/A marks training collapse."}, "15.53 9.79 - - - - - - -"),
        ({"method": "π-Quant (13.28)"}, "15.40 11.95 2.420 5.15 33.02 58.78 56.76 73.23 55.45"),
        ({"method": "Linear-Quant (8)","notes": "N/A marks training collapse."}, "13.44 14.97 - - - - - - -"),
        ({"method": "Bnb.Adam (8)"}, "13.44 10.47 2.421 5.14 33.02 58.64 56.51 73.19 55.34"),
        ({"method": "π-Quant (6.64)"}, "13.58 11.70 2.421 5.16 33.02 58.75 56.76 73.06 55.40"),
        ({"method": "Lpmm.Adam (4)"}, "12.30 10.66 2.422 5.41 31.23 58.47 55.19 72.85 54.44"),
        ({"method": "π-Quant (3.32)"}, "11.32 10.56 2.422 5.14 33.53 58.45 56.05 73.34 55.34"),
    ],
    model="TinyLlama-1.1B",
    training="400 steps continued pre-training on PG-19, context 2048",
)

coverage("Extracted Table 3 (p. 8). Bandwidths in parentheses apply to optimizer states. The two collapsed runs retain memory and timing. Other learning tasks are omitted. Other tables, figures and appendix results remain outside this extraction.")
