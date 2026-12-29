# arXiv | 2611.11079

table(
    5, "Table 2",
    [
        {},
    ],
    [
        ({"method": "FP Ref"}, "0.643"),
        ({"method": "RTN","weight_bits": "2","group_size": "128"}, "0.314"),
        ({"method": "RTN-opt","weight_bits": "2","group_size": "128"}, "0.386"),
        ({"method": "AWQ","weight_bits": "2","group_size": "128"}, "0.308"),
        ({"method": "GPTQ","weight_bits": "2","group_size": "128"}, "0.306"),
        ({"method": "OmniQuant","weight_bits": "2","group_size": "128"}, "0.388"),
        ({"method": "SR-V2","weight_bits": "2","group_size": "128"}, "0.536"),
        ({"method": "AQLM","format": "W2-equivalent"}, "0.596"),
        ({"method": "RTN","weight_bits": "3","group_size": "128"}, "0.550"),
        ({"method": "RTN-opt","weight_bits": "3","group_size": "128"}, "0.594"),
        ({"method": "AWQ","weight_bits": "3","group_size": "128"}, "0.603"),
        ({"method": "GPTQ","weight_bits": "3","group_size": "128"}, "0.576"),
        ({"method": "OmniQuant","weight_bits": "3","group_size": "128"}, "0.604"),
        ({"method": "SR-V2","weight_bits": "3","group_size": "128"}, "0.623"),
        ({"method": "RTN","weight_bits": "4","group_size": "128"}, "0.627"),
        ({"method": "RTN-opt","weight_bits": "4","group_size": "128"}, "0.631"),
        ({"method": "AWQ","weight_bits": "4","group_size": "128"}, "0.635"),
        ({"method": "GPTQ","weight_bits": "4","group_size": "128"}, "0.638"),
        ({"method": "OmniQuant","weight_bits": "4","group_size": "128"}, "0.634"),
        ({"method": "SR-V2","weight_bits": "4","group_size": "128"}, "0.633"),
    ],
    benchmark="Ten-task mean",
    metric="Unweighted average accuracy",
    direction="higher",
    unit="fraction",
    model="Six-model panel (available models)",
    calibration="Generic",
    notes="Seed 42 except SR-V2 W4. The FP reference is repeated across widths in the print table.",
)

table(
    5, "Table 3",
    [
        {"calibration": "Pile-200"},
        {"calibration": "FragCal-DC"},
    ],
    [
        ({"method": "RTN-opt","format": "W2G128","model": "6-model panel","notes": "Four paired seeds. Difference −0.05 pp, 95% t interval [−0.29, +0.19]."}, "0.3853 0.3847"),
        ({"method": "AWQ","format": "W3G128","model": "6-model panel","notes": "Four paired seeds. Difference −0.04 pp, 95% t interval [−0.36, +0.28]."}, "0.6053 0.6049"),
        ({"method": "GPTQ","format": "W3G128","model": "6-model panel","notes": "Four paired seeds. Difference +0.23 pp, 95% t interval [−0.91, +1.37]."}, "0.5747 0.5770"),
        ({"method": "OmniQuant","format": "W2G128","model": "5-model panel","notes": "Four paired seeds. Difference +1.78 pp, 95% t interval [+1.28, +2.27]. Excludes Mistral-7B."}, "0.4225 0.4403"),
        ({"method": "SR-V2","format": "W2G128","model": "6-model panel","notes": "Four paired seeds. Difference +1.83 pp, 95% t interval [+0.91, +2.75]."}, "0.5367 0.5550"),
        ({"method": "AQLM","format": "W2-equiv.","model": "6-model panel","notes": "Four paired seeds. Difference +0.73 pp, 95% t interval [−0.14, +1.61]."}, "0.5906 0.5980"),
    ],
    benchmark="Ten-task mean",
    metric="Unweighted average accuracy",
    direction="higher",
    unit="fraction",
)

table(
    6, "Table 5",
    [
        {"calibration": "Pile-200"},
        {"calibration": "FragCal"},
    ],
    [
        ({"method": "RTN-opt","weight_bits": "2","group_size": "128","notes": "Mean over four seeds."}, ".3213 .3239"),
        ({"method": "AWQ","weight_bits": "2","group_size": "128","notes": "Seed 42."}, ".322 .321"),
        ({"method": "GPTQ","weight_bits": "2","group_size": "128","notes": "Mean over four seeds."}, ".3665 .3899"),
        ({"method": "SR-V2","weight_bits": "2","group_size": "128","notes": "Mean over four seeds."}, ".659 .668"),
    ],
    benchmark="Ten-task mean",
    metric="Unweighted average accuracy",
    direction="higher",
    unit="fraction",
    model="Llama-3.1-70B",
)

table(
    6, "Table 5",
    [
        {},
    ],
    [
        ({"method": "BF16"}, "0.7215"),
    ],
    benchmark="Ten-task mean",
    metric="Unweighted average accuracy",
    direction="higher",
    unit="fraction",
    model="Llama-3.1-70B",
)

coverage("Extracted Table 2 (p. 5), Table 3 (p. 5), Table 5 (p. 6). Panel and 70B calibration comparisons with paired uncertainty where printed. Standalone difference and control analyses are omitted. Other tables, figures and appendix results remain outside this extraction.")
