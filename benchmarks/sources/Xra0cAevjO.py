# ICLR | Xra0cAevjO

table(
    8, "Table 1",
    [
        {"benchmark": "Adult"},
        {"benchmark": "Splice"},
        {"benchmark": "MONK’s-2"},
        {"benchmark": "MNIST"},
        {"benchmark": "SVHN"},
        {"benchmark": "CIFAR-10"},
        {"benchmark": "CIFAR-100"},
    ],
    [
        ({"method": "Soft-Mix","model": "Strict-Boolean circuit, L=6","notes": "#p/n = 16"}, "84.68±.07 97.01±.11 81.32±1.09 98.29±.04 68.21±.08 58.13±.12 27.92±.43"),
        ({"method": "Gumbel-ST","model": "Strict-Boolean circuit, L=6","notes": "#p/n = 16"}, "84.69±.06 96.81±.30 81.46±.89 98.17±.07 66.12±.38 58.24±.25 27.72±.40"),
        ({"method": "M-STE (ours, anchor)","model": "Strict-Boolean circuit, L=6","notes": "#p/n = 4"}, "84.91±.01 97.07±.00 78.53±1.25 98.09±.02 66.69±.11 56.02±.23 24.02±.17"),
        ({"method": "M-CovJac (ours, primary)","model": "Strict-Boolean circuit, L=6","notes": "#p/n = 4"}, "84.93±.03 97.20±.23 86.06±2.17 98.30±.04 68.91±.13 58.97±.26 28.37±.22"),
    ],
    metric="Accuracy",
    direction="higher",
    protocol="Last-10 accuracy, mean ± standard deviation over 3 seeds",
)

coverage("Extracted Table 1 (p. 8). The matched harness compares deployed circuits with the same wiring, width, budget and seeds. Best-checkpoint results are in the appendix. Other tables, figures and appendix results remain outside this extraction.")
