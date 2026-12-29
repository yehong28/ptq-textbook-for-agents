# arXiv | 2612.26652

table(
    8, "Table 3",
    [
        {"benchmark": "NIAH single-needle","metric": "Hit rate","direction": "higher","protocol": "130K, n=50"},
        {"benchmark": "32-document held-out corpus","metric": "Token-weighted perplexity","direction": "lower"},
    ],
    [
        ({"method": "GPTQ default SDPA","calibration": "E0 draw A1"}, ".80 3.539"),
        ({"method": "GPTQ default SDPA","calibration": "E0 draw A2"}, ".76 3.530"),
        ({"method": "GPTQ default SDPA","calibration": "E0 draw A3"}, ".64 3.527"),
        ({"method": "GPTQ default SDPA","calibration": "E0 draw A4"}, ".78 3.527"),
        ({"method": "GPTQ default SDPA","calibration": "E0 draw A5"}, ".20 3.536"),
        ({"method": "GPTQ default SDPA","calibration": "E0 draw A6"}, ".50 3.536"),
    ],
    model="Llama-3.1-8B-Instruct",
    format="W4A16",
    weight_bits="4",
    activation_bits="16",
    group_size="128",
)

table(
    8, "Table 3",
    [
        {"benchmark": "32-document held-out corpus","metric": "Token-weighted perplexity","direction": "lower"},
    ],
    [
        ({"method": "BF16"}, "3.409"),
    ],
    model="Llama-3.1-8B-Instruct",
)

table(
    9, "Table 4",
    [
        {"method": "GPTQ default SDPA dispatch"},
        {"method": "GPTQ flash-only"},
    ],
    [
        ({"calibration": "128 × 2,048","notes": "4 up/2 down, p = .69"}, ".86 .90"),
        ({"calibration": "64 × 4,096","notes": "8 down/0 up, p = .0078"}, "1.00 .84"),
        ({"calibration": "32 × 8,192","notes": "5 up/0 down, p = .0625"}, ".90 1.00"),
        ({"calibration": "16 × 16,384","notes": "19 up/1 down, p = 4.0 × 10−5"}, ".52 .88"),
    ],
    model="Llama-3.1-8B-Instruct",
    format="W4A16",
    weight_bits="4",
    activation_bits="16",
    group_size="128",
    benchmark="NIAH single-needle",
    metric="Hit rate",
    direction="higher",
    protocol="130K, n=50",
)

table(
    10, "Table 5",
    [
        {"benchmark": "NIAH single-needle","metric": "Hit rate","direction": "higher","protocol": "130K, n=50"},
        {"benchmark": "NIAH multi-needle","metric": "All-four hit rate","direction": "higher","protocol": "128K, n=50"},
        {"benchmark": "130K variable tracking","metric": "Mean correct out of five","direction": "higher"},
        {"benchmark": "32-document held-out corpus","metric": "Token-weighted perplexity","direction": "lower"},
        {"benchmark": "6-document held-out corpus","metric": "Token-weighted perplexity","direction": "lower"},
    ],
    [
        ({"method": "GPTQ default","calibration": "4K variable, n=2048, max 4096, seed5 (E0) 1.17M","notes": "VT n=100 when reported."}, ".80 .96 2.77 3.538 5.13"),
        ({"method": "GPTQ flash-only","calibration": "4K variable, n=2048, max 4096, seed5","notes": "VT n=100 when reported."}, ".50 - - - 5.24"),
        ({"method": "GPTQ flash-only","calibration": "8K uniform, 32×8192, seed5","notes": "VT n=100 when reported."}, "1.00 .90 2.22 3.706 5.93"),
        ({"method": "GPTQ flash-only","calibration": "4K uniform, 64×4096, seed5","notes": "VT n=100 when reported."}, ".84 .88 - - 5.39"),
        ({"method": "GPTQ flash-only","calibration": "2K uniform, 128×2048, seed5","notes": "VT n=100 when reported."}, ".90 - - - 5.61"),
        ({"method": "GPTQ flash-only","calibration": "16K uniform, 16×16384, seed5","notes": "VT n=100 when reported."}, ".88 - - - 28.34"),
        ({"method": "GPTQ flash-only","calibration": "8K uniform, 128×8192, different stream","notes": "VT first-50."}, "1.00 .94 1.70 - 7.26"),
        ({"method": "GPTQ flash-only","calibration": "8K uniform, 512×8192, different stream","notes": "VT n=100 when reported."}, ".80 - - - -"),
    ],
    model="Llama-3.1-8B-Instruct",
    format="W4A16",
    weight_bits="4",
    activation_bits="16",
    group_size="128",
)

table(
    11, "Table 6",
    [
        {"calibration": "seed5 (ref)"},
        {"calibration": "seed3"},
        {"calibration": "seed8"},
        {"calibration": "offset"},
        {"calibration": "worst"},
    ],
    [
        ({"benchmark": "NIAH single-needle","metric": "Hit rate","direction": "higher","protocol": "130K, n=50","method": "GPTQ-flash 8K"}, "1.00 .98 .88 .82 .82"),
        ({"benchmark": "NIAH multi-needle","metric": "All-four hit rate","direction": "higher","protocol": "128K, n=50","method": "GPTQ-flash 8K"}, ".90 .86 .88 .92 .86"),
        ({"benchmark": "NIAH single-needle","metric": "Hit rate","direction": "higher","protocol": "130K, n=50","method": "BL-8K"}, "- .54 .98 .86 .54"),
        ({"benchmark": "NIAH multi-needle","metric": "All-four hit rate","direction": "higher","protocol": "128K, n=50","method": "BL-8K"}, "- .84 .84 .78 .78"),
        ({"benchmark": "NIAH single-needle","metric": "Hit rate","direction": "higher","protocol": "130K, n=50","method": "RTN"}, ".98 .98 .98 .98 .98"),
        ({"benchmark": "NIAH multi-needle","metric": "All-four hit rate","direction": "higher","protocol": "128K, n=50","method": "RTN"}, ".76 .76 .76 .76 .76"),
        ({"benchmark": "NIAH single-needle","metric": "Hit rate","direction": "higher","protocol": "130K, n=50","method": "s3 (attention GPTQ, MLP RTN)"}, "1.00 1.00 .98 1.00 .98"),
        ({"benchmark": "NIAH multi-needle","metric": "All-four hit rate","direction": "higher","protocol": "128K, n=50","method": "s3 (attention GPTQ, MLP RTN)"}, ".86 .80 .84 .86 .80"),
        ({"benchmark": "130K variable tracking","metric": "Mean correct out of five","direction": "higher","method": "s3 (attention GPTQ, MLP RTN)"}, "1.95 3.56 1.62 .76 .76"),
    ],
    model="Llama-3.1-8B-Instruct",
    format="W4A16",
    weight_bits="4",
    activation_bits="16",
    group_size="128",
    notes="8K uniform streams. Seed5 is the selection reference. VT n=100.",
)

table(
    15, "Table 10",
    [
        {"benchmark": "NIAH single-needle","metric": "Hit rate","direction": "higher","protocol": "130K, n=50"},
        {"benchmark": "NIAH multi-needle","metric": "All-four hit rate","direction": "higher","protocol": "128K, n=50"},
        {"benchmark": "130K variable tracking","metric": "Mean correct out of five","direction": "higher"},
        {"benchmark": "130K variable tracking","metric": "Exact set match","direction": "higher"},
        {"benchmark": "32-document held-out corpus","metric": "Token-weighted perplexity","direction": "lower"},
    ],
    [
        ({"method": "standard 4K-var","calibration": "seed5","notes": "VT first-50."}, ".80 .96 2.64 .12 3.538"),
        ({"method": "standard 4K-var","calibration": "seed3","notes": "VT first-50."}, ".56 .90 2.26 .14 3.527"),
        ({"method": "standard 4K-var","calibration": "seed8","notes": "VT first-50."}, ".92 .90 - - 3.514"),
        ({"method": "RRF-GPTQ role-routed","calibration": "seed5","notes": "VT first-50."}, ".96 .88 3.28 .30 3.531"),
        ({"method": "RRF-GPTQ role-routed","calibration": "seed3","notes": "VT first-50."}, ".88 .84 2.82 .24 3.523"),
        ({"method": "RRF-GPTQ role-routed","calibration": "seed8","notes": "VT first-50."}, ".96 .90 3.02 .16 3.523"),
        ({"method": "GPTQ-flash 8K","calibration": "seed5","notes": "Different stream set, VT n=100 when reported."}, "1.00 .90 2.22 .12 3.706"),
        ({"method": "GPTQ-flash 8K","calibration": "seed3","notes": "Different stream set, VT n=100 when reported."}, ".98 .86 - - -"),
        ({"method": "GPTQ-flash 8K","calibration": "seed8","notes": "Different stream set, VT n=100 when reported."}, ".88 .88 - - -"),
        ({"method": "GPTQ-flash 8K","calibration": "offset","notes": "Different stream set, VT n=100 when reported."}, ".82 .92 - - -"),
    ],
    model="Llama-3.1-8B-Instruct",
    format="W4A16",
    weight_bits="4",
    activation_bits="16",
    group_size="128",
)

coverage("Extracted Table 3 (p. 8), Table 4 (p. 9), Table 5 (p. 10), Table 6 (p. 11), Table 10 (p. 15). Draws, backend windows, recipe cells, held-out streams and rule-level comparisons. Corpus sizes are separate. Worst-case rows in Table 10 and module diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
