# Q346 | Temporal Dynamic Quantization for Diffusion Models

table(
    7, "Table 1",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "IS","direction": "higher"},
    ],
    [
        ({"method": "PACT [19]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "18.43 7.62"),
        ({"method": "PACT [19]","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "22.09 7.55"),
        ({"method": "PACT [19]","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "68.58 5.93"),
        ({"method": "PACT [19]","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "51.92 6.41"),
        ({"method": "PACT [19]","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "- -"),
        ({"method": "LSQ [29]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "3.87 9.62"),
        ({"method": "LSQ [29]","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "4.53 9.38"),
        ({"method": "LSQ [29]","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "6.2 9.56"),
        ({"method": "LSQ [29]","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "7.3 9.45"),
        ({"method": "LSQ [29]","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "7.63 9.38"),
        ({"method": "NIPQ [30]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "3.91 9.49"),
        ({"method": "NIPQ [30]","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "13.08 9.7"),
        ({"method": "NIPQ [30]","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "6.36 9.59"),
        ({"method": "NIPQ [30]","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "30.73 8.94"),
        ({"method": "NIPQ [30]","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "- -"),
        ({"method": "Ours","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "3.77 9.58"),
        ({"method": "Ours","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "4.13 9.59"),
        ({"method": "Ours","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "4.56 9.64"),
        ({"method": "Ours","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "4.48 9.76"),
        ({"method": "Ours","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "6.48 9.26"),
    ],
    model="DDIM [2]",
    benchmark="CIFAR-10",
    training="QAT",
)

table(
    7, "Table 1",
    [
        {"metric": "FID","direction": "lower"},
    ],
    [
        ({"method": "PACT [19]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "9.20"),
        ({"method": "PACT [19]","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "9.94"),
        ({"method": "PACT [19]","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "8.59"),
        ({"method": "PACT [19]","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "10.35"),
        ({"method": "PACT [19]","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "12.95"),
        ({"method": "LSQ [29]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "-"),
        ({"method": "LSQ [29]","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "4.92"),
        ({"method": "LSQ [29]","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "5.08"),
        ({"method": "LSQ [29]","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "5.06"),
        ({"method": "LSQ [29]","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "7.21"),
        ({"method": "NIPQ [30]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "4.12"),
        ({"method": "NIPQ [30]","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "7.22"),
        ({"method": "NIPQ [30]","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "4.68"),
        ({"method": "NIPQ [30]","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "9.13"),
        ({"method": "NIPQ [30]","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "-"),
        ({"method": "Ours","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "3.87"),
        ({"method": "Ours","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "4.04"),
        ({"method": "Ours","format": "W8A4","weight_bits": "8","activation_bits": "4"}, "4.86"),
        ({"method": "Ours","format": "W4A4","weight_bits": "4","activation_bits": "4"}, "4.64"),
        ({"method": "Ours","format": "W3A3","weight_bits": "3","activation_bits": "3"}, "6.57"),
    ],
    model="LDM [4]",
    benchmark="Churches",
    training="QAT",
)

table(
    7, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "IS","direction": "higher"},
    ],
    [
        ({"method": "Min-Max","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "8.73 9"),
        ({"method": "Min-Max","format": "W8A7","weight_bits": "8","activation_bits": "7"}, "34.61 8.28"),
        ({"method": "Min-Max","format": "W8A6","weight_bits": "8","activation_bits": "6"}, "332.15 1.47"),
        ({"method": "PTQ4DM [18]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "6.15 8.84"),
        ({"method": "PTQ4DM [18]","format": "W8A7","weight_bits": "8","activation_bits": "7"}, "6.2 8.83"),
        ({"method": "PTQ4DM [18]","format": "W8A6","weight_bits": "8","activation_bits": "6"}, "22.43 8.77"),
        ({"method": "Ours","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "5.99 8.85"),
        ({"method": "Ours","format": "W8A7","weight_bits": "8","activation_bits": "7"}, "5.8 8.82"),
        ({"method": "Ours","format": "W8A6","weight_bits": "8","activation_bits": "6"}, "5.71 8.84"),
        ({"method": "FP"}, "5.59 8.94"),
    ],
    model="DDIM [2]",
    benchmark="CIFAR-10",
    training="PTQ",
)

table(
    7, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
    ],
    [
        ({"method": "Min-Max","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "4.34"),
        ({"method": "Min-Max","format": "W8A6","weight_bits": "8","activation_bits": "6"}, "103.15"),
        ({"method": "Min-Max","format": "W8A5","weight_bits": "8","activation_bits": "5"}, "269.05"),
        ({"method": "PTQ4DM [18]","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "3.97"),
        ({"method": "PTQ4DM [18]","format": "W8A6","weight_bits": "8","activation_bits": "6"}, "4.26"),
        ({"method": "PTQ4DM [18]","format": "W8A5","weight_bits": "8","activation_bits": "5"}, "7.06"),
        ({"method": "Ours","format": "W8A8","weight_bits": "8","activation_bits": "8"}, "3.89"),
        ({"method": "Ours","format": "W8A6","weight_bits": "8","activation_bits": "6"}, "4.24"),
        ({"method": "Ours","format": "W8A5","weight_bits": "8","activation_bits": "5"}, "4.85"),
        ({"method": "FP"}, "4.04"),
    ],
    model="LDM [4]",
    benchmark="Churches",
    training="PTQ",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7). QAT and PTQ panels are separate. The shared full-precision column of Table 2 is recorded once per benchmark. Other tables, figures and appendix results remain outside this extraction.")
