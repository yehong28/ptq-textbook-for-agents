# ICLR | VuzgEFCuwx

table(
    4, "Table 1",
    [
        {"metric": "Mean accuracy","direction": "higher"},
        {"metric": "Replicate standard deviation","unit": "Accuracy points"},
    ],
    [
        ({"method": "Adam","benchmark": "ARC-e"}, "70.32 0.45"),
        ({"method": "Adam","benchmark": "CQA"}, "73.77 0.22"),
        ({"method": "Adam","benchmark": "HS"}, "71.55 0.15"),
        ({"method": "Adam","benchmark": "MMLU"}, "49.60 8.64"),
        ({"method": "Adam","benchmark": "OBQA"}, "38.70 0.57"),
        ({"method": "Adam","benchmark": "PIQA"}, "77.29 0.13"),
        ({"method": "Adam","benchmark": "SIQA"}, "47.07 0.30"),
        ({"method": "Adam","benchmark": "WG"}, "68.57 0.25"),
        ({"method": "Muon","benchmark": "ARC-e"}, "70.97 0.11"),
        ({"method": "Muon","benchmark": "CQA"}, "73.99 0.13"),
        ({"method": "Muon","benchmark": "HS"}, "71.76 0.08"),
        ({"method": "Muon","benchmark": "MMLU"}, "61.08 1.09"),
        ({"method": "Muon","benchmark": "OBQA"}, "39.40 0.17"),
        ({"method": "Muon","benchmark": "PIQA"}, "77.14 0.16"),
        ({"method": "Muon","benchmark": "SIQA"}, "47.23 0.11"),
        ({"method": "Muon","benchmark": "WG"}, "68.71 0.20"),
    ],
    model="Llama-3.2-3B",
    protocol="Full precision, 30 replicates per condition",
)

coverage("Extracted Table 1 (p. 4). These are the observed full-precision noise-floor measurements. Conversion to item counts and the Monte Carlo decision-rule simulations are omitted. Other tables, figures and appendix results remain outside this extraction.")
