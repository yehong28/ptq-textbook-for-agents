# arXiv | 2506.02077

table(
    7, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PiQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ArcC","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "CALDERA","model": "Llama2-7B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.1","notes": "Rank 64"}, "7.34 9.50 63.85 55.23 72.69 62.25 32.04"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-7B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.1","notes": "Rank 64"}, "7.20 9.52 65.04 62.45 72.91 65.49 33.70"),
        ({"method": "CALDERA","model": "Llama2-7B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.2","notes": "Rank 128"}, "6.90 9.01 65.27 57.58 72.80 63.89 34.21"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-7B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.2","notes": "Rank 128"}, "6.72 8.82 64.33 57.76 75.30 62.63 33.19"),
        ({"method": "CALDERA","model": "Llama2-7B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.4","notes": "Rank 256"}, "6.47 8.47 65.19 60.11 74.43 66.35 34.25"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-7B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.4","notes": "Rank 256"}, "6.33 8.27 66.42 61.01 74.67 65.49 36.09"),
        ({"method": "Uncompressed","model": "Llama2-7B","format": "16"}, "5.12 6.63 67.3 63.2 78.5 69.3 40.0"),
        ({"method": "CALDERA","model": "Llama2-13B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.08","notes": "Rank 64"}, "5.92 7.96 66.37 58.84 75.27 69.00 38.18"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-13B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.08","notes": "Rank 64"}, "5.91 7.97 67.32 63.18 75.90 65.82 37.20"),
        ({"method": "CALDERA","model": "Llama2-13B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.16","notes": "Rank 128"}, "5.77 7.71 67.4 62.45 75.70 69.65 38.91"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-13B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.16","notes": "Rank 128"}, "5.73 7.71 69.69 61.37 76.50 68.69 39.32"),
        ({"method": "CALDERA","model": "Llama2-13B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.32","notes": "Rank 256"}, "5.56 7.39 69.13 64.08 75.98 70.26 39.88"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-13B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.32","notes": "Rank 256"}, "5.46 7.28 68.19 62.63 76.65 71.48 39.96"),
        ({"method": "Uncompressed","model": "Llama2-13B","format": "16"}, "4.57 6.05 69.5 61.7 78.8 73.2 45.6"),
        ({"method": "CALDERA","model": "Llama2-70B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.1","notes": "Rank 128"}, "4.09 5.91 75.93 71.84 79.38 76.98 47.10"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-70B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.1","notes": "Rank 128"}, "4.06 5.89 75.30 72.56 79.98 78.45 49.06"),
        ({"method": "CALDERA","model": "Llama2-70B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.2","notes": "Rank 256"}, "3.99 5.78 75.69 72.92 80.41 78.28 49.15"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-70B","format": "Q 2-bit, L/R 4-bit","effective_bits": "2.2","notes": "Rank 256"}, "3.94 5.73 75.91 70.75 80.73 77.96 49.91"),
        ({"method": "Uncompressed","model": "Llama2-70B","format": "16"}, "3.12 4.97 77.0 67.9 81.1 77.7 51.1"),
    ],
    shots="0",
)

table(
    7, "Table 3",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "CALDERA","model": "Llama2-7B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.40","notes": "Rank 64"}, "7.25 9.52"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-7B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.40","notes": "Rank 64"}, "7.17 9.41"),
        ({"method": "CALDERA","model": "Llama2-7B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.80","notes": "Rank 128"}, "6.84 8.95"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-7B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.80","notes": "Rank 128"}, "6.70 8.79"),
        ({"method": "CALDERA","model": "Llama2-7B","format": "Q 2-bit, L/R 16-bit","effective_bits": "3.60","notes": "Rank 256"}, "6.42 8.43"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-7B","format": "Q 2-bit, L/R 16-bit","effective_bits": "3.60","notes": "Rank 256"}, "6.18 8.23"),
        ({"method": "Uncompressed","model": "Llama2-7B","format": "16"}, "5.12 6.63"),
        ({"method": "CALDERA","model": "Llama2-13B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.32","notes": "Rank 64"}, "5.93 7.95"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-13B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.32","notes": "Rank 64"}, "5.90 7.96"),
        ({"method": "CALDERA","model": "Llama2-13B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.64","notes": "Rank 128"}, "5.77 7.69"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-13B","format": "Q 2-bit, L/R 16-bit","effective_bits": "2.64","notes": "Rank 128"}, "5.64 7.54"),
        ({"method": "CALDERA","model": "Llama2-13B","format": "Q 2-bit, L/R 16-bit","effective_bits": "3.28","notes": "Rank 256"}, "5.48 7.32"),
        ({"method": "CALDERA +ODLRI","model": "Llama2-13B","format": "Q 2-bit, L/R 16-bit","effective_bits": "3.28","notes": "Rank 256"}, "5.38 7.14"),
        ({"method": "Uncompressed","model": "Llama2-13B","format": "16"}, "4.57 6.05"),
    ],
    shots="0",
)

table(
    8, "Table 4",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Llama3-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Llama3-8B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Mistral-7B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Mistral-7B"},
    ],
    [
        ({"method": "CALDERA","notes": "Rank 64"}, "10.58 11.35 6.37 7.11"),
        ({"method": "CALDERA +ODLRI","notes": "Rank 64"}, "10.35 11.15 6.37 7.10"),
        ({"method": "CALDERA","notes": "Rank 128"}, "9.41 10.21 6.11 6.89"),
        ({"method": "CALDERA +ODLRI","notes": "Rank 128"}, "9.35 10.32 6.08 6.86"),
        ({"method": "CALDERA","notes": "Rank 256"}, "8.70 9.77 5.77 6.59"),
        ({"method": "CALDERA +ODLRI","notes": "Rank 256"}, "8.12 9.33 5.69 6.53"),
    ],
    shots="0",
    format="Q 2-bit, L/R 4-bit",
)

table(
    8, "Table 5",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","format": "L, R 16-Bit"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","format": "L, R 16-Bit"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","format": "L, R 4-Bit"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","format": "L, R 4-Bit"},
    ],
    [
        ({"method": "ODLRI Ho (k = r)","notes": "k = 256"}, "6.38 8.43 6.46 8.52"),
        ({"method": "ODLRI Ho (k < r)","notes": "k = 16"}, "6.18 8.23 6.33 8.27"),
    ],
    model="Llama2-7B",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 7), Table 4 (p. 8), Table 5 (p. 8). The matrix and factor precisions are kept separate from the average bits. Tables 2 and 3 have their own uncompressed baselines. Initialization diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
