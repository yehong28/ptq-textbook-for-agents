# ICLR | ZU8OdDLTts

table(
    7, "Table 1",
    [
        {"model": "OPT-1.3B"},
        {"model": "OPT-2.7B"},
        {"model": "OPT-6.7B"},
        {"model": "OPT-13B"},
        {"model": "OPT-30B"},
        {"model": "OPT-66B"},
    ],
    [
        ({"method": "Full Precision","weight_bits": "16.00"}, "14.62 12.47 10.86 10.13 9.56 9.34"),
        ({"method": "RTN","weight_bits": "3.00"}, "13,337.38 15,594.72 5,797.32 3,357.01 1,566.00 6,126.09"),
        ({"method": "GPTQ","weight_bits": "3.00","group_size": "128"}, "16.45 13.61 11.31 10.47 9.71 10.55"),
        ({"method": "RTN","weight_bits": "2.00"}, "11,272.65 9,505.76 28,363.14 194,086.78 169,616.47 1,165,864.25"),
        ({"method": "GPTQ","weight_bits": "2.00","group_size": "128"}, "121.64 59.53 20.81 20.05 13.04 46.38"),
        ({"method": "RTN","weight_bits": "1.00"}, "17,165.72 36,516.69 11,550.91 69,863,488.00 6,485.99 184,796.30"),
        ({"method": "GPTQ","weight_bits": "1.00","group_size": "128"}, "8,719.58 11,700.13 6,633.13 1,743,929.88 14,083.15 11,045.36"),
        ({"method": "PB-LLM","weight_bits": "1.70","group_size": "128"}, "239.81 278.27 144.25 74.59 28.30 27.66"),
        ({"method": "BiLLM","weight_bits": "1.11","group_size": "128"}, "69.05 48.61 47.65 18.75 13.86 12.05"),
        ({"method": "ARB-LLM X","weight_bits": "1.11","group_size": "128"}, "45.40 34.37 20.07 15.47 12.36 11.23"),
        ({"method": "ARB-LLM RC","weight_bits": "1.11","group_size": "128"}, "26.63 19.84 14.92 12.92 11.12 10.30"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
)

table(
    8, "Table 2",
    [
        {"model": "LLaMA-7B"},
        {"model": "LLaMA-13B"},
        {"model": "LLaMA-30B"},
        {"model": "LLaMA-65B"},
    ],
    [
        ({"method": "Full Precision","weight_bits": "16.00"}, "5.68 5.09 4.10 3.53"),
        ({"method": "RTN","weight_bits": "3.00"}, "25.54 11.40 14.89 10.59"),
        ({"method": "GPTQ","weight_bits": "3.00","group_size": "128"}, "8.63 5.67 4.87 4.17"),
        ({"method": "RTN","weight_bits": "2.00"}, "106,767.34 57,409.93 26,704.36 19,832.87"),
        ({"method": "GPTQ","weight_bits": "2.00","group_size": "128"}, "129.19 20.46 15.29 8.66"),
        ({"method": "RTN","weight_bits": "1.00"}, "168,388.00 1,412,020.25 14,681.76 65,253.24"),
        ({"method": "GPTQ","weight_bits": "1.00","group_size": "128"}, "164,471.78 131,505.41 10,339.15 20,986.16"),
        ({"method": "PB-LLM","weight_bits": "1.70","group_size": "128"}, "82.76 44.93 23.72 12.81"),
        ({"method": "BiLLM","weight_bits": "1.09","group_size": "128"}, "49.79 14.58 9.90 8.37"),
        ({"method": "ARB-LLM X","weight_bits": "1.09","group_size": "128"}, "21.81 11.20 8.66 7.27"),
        ({"method": "ARB-LLM RC","weight_bits": "1.09","group_size": "128"}, "14.03 10.18 7.75 6.56"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
)

table(
    8, "Table 2",
    [
        {"model": "LLaMA-2-7B"},
        {"model": "LLaMA-2-13B"},
        {"model": "LLaMA-2-30B"},
        {"model": "LLaMA-2-70B"},
    ],
    [
        ({"method": "Full Precision","weight_bits": "16.00"}, "5.47 4.88 - 3.32"),
        ({"method": "RTN","weight_bits": "3.00"}, "542.80 10.68 - 7.53"),
        ({"method": "GPTQ","weight_bits": "3.00","group_size": "128"}, "6.44 5.46 - 3.88"),
        ({"method": "RTN","weight_bits": "2.00"}, "17,788.94 51,145.61 - 26,066.13"),
        ({"method": "GPTQ","weight_bits": "2.00","group_size": "128"}, "52.22 23.63 - 8.18"),
        ({"method": "RTN","weight_bits": "1.00"}, "157,058.34 47,902.32 - 160,389.91"),
        ({"method": "GPTQ","weight_bits": "1.00","group_size": "128"}, "59,758.69 22,926.54 - 14,219.35"),
        ({"method": "PB-LLM","weight_bits": "1.70","group_size": "128"}, "66.41 236.40 - 28.37"),
        ({"method": "BiLLM","weight_bits": "1.08","group_size": "128"}, "32.31 21.35 - 13.32"),
        ({"method": "ARB-LLM X","weight_bits": "1.08","group_size": "128"}, "21.61 14.86 - 7.88"),
        ({"method": "ARB-LLM RC","weight_bits": "1.08","group_size": "128"}, "16.44 11.85 - 6.16"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
)

table(
    8, "Table 2",
    [
        {"model": "LLaMA-3-8B"},
        {"model": "LLaMA-3-13B"},
        {"model": "LLaMA-3-30B"},
        {"model": "LLaMA-3-70B"},
    ],
    [
        ({"method": "Full Precision","weight_bits": "16.00"}, "6.14 - - 2.86"),
        ({"method": "RTN","weight_bits": "3.00"}, "2,194.98 - - 13,592.69"),
        ({"method": "GPTQ","weight_bits": "3.00","group_size": "128"}, "18.68 - - 6.65"),
        ({"method": "RTN","weight_bits": "2.00"}, "1,335,816.13 - - 481,927.66"),
        ({"method": "GPTQ","weight_bits": "2.00","group_size": "128"}, "1,480.43 - - 82.23"),
        ({"method": "RTN","weight_bits": "1.00"}, "1,353,698.38 - - 375,658.34"),
        ({"method": "GPTQ","weight_bits": "1.00","group_size": "128"}, "1,121,260.50 - - 130,516.50"),
        ({"method": "PB-LLM","weight_bits": "1.70","group_size": "128"}, "73.08 - - 22.96"),
        ({"method": "BiLLM","weight_bits": "1.06","group_size": "128"}, "55.80 - - 66.30"),
        ({"method": "ARB-LLM X","weight_bits": "1.06","group_size": "128"}, "31.98 - - 14.15"),
        ({"method": "ARB-LLM RC","weight_bits": "1.06","group_size": "128"}, "27.42 - - 11.10"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8). Block size and reported weight bits distinguish compression settings. Missing model sizes remain absent. Further LLaMA comparisons and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
