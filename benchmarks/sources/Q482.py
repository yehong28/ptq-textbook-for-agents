# Q482 | Understanding and Minimising Outlier Features in Transformer Training

table(
    5, "Table 1",
    [
        {"benchmark": "Languini Books","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "Pre-LN","model": "Transformer 100M"}, "19.1"),
        ({"method": "OP","model": "Transformer 100M"}, "18.9"),
        ({"method": "Pre-LN","model": "Transformer 320M"}, "16.2"),
        ({"method": "OP","model": "Transformer 320M"}, "16.2"),
        ({"method": "Pre-LN","model": "Transformer 1.2B"}, "13.9"),
        ({"method": "OP","model": "Transformer 1.2B"}, "13.9"),
    ],
    training="Nearly 4.5B tokens",
)

table(
    10, "Table 2",
    [
        {"metric": "Kurtosis"},
        {"format": "FP16/32"},
        {"format": "W8A8","weight_bits": "8","activation_bits": "8"},
    ],
    [
        ({"method": "Pre-LN","training": "Default from [15]"}, "25.6 16.00 63.4±50.1"),
        ({"method": "Pre-LN","training": "−Dropout Regularisation"}, "46.7 15.53 105.9±25.0"),
        ({"method": "Pre-LN","training": "+Big LR (4 × 10−4→10−3)"}, "61.4 15.40 59.0±10.7"),
        ({"method": "Pre-LN","training": "+Big Adam ε (10−8→10−5)"}, "43.6 15.19 216.2±87.5"),
        ({"method": "Pre-LN","training": "+Non-diag Precond (SOAP)"}, "5.1 14.80 16.43±0.12"),
        ({"method": "Gated Attention [15]","training": "Default from [15]"}, "4.5 15.63 16.2±0.09"),
        ({"method": "Gated Attention [15]","training": "−Dropout Regularisation"}, "28.8 15.08 18.7±0.09"),
        ({"method": "Gated Attention [15]","training": "+Big LR (4 × 10−4→10−3)"}, "28.8 14.99 17.04±0.09"),
        ({"method": "Gated Attention [15]","training": "+Big Adam ε (10−8→10−5)"}, "16.0 14.78 15.54±0.01"),
        ({"method": "Gated Attention [15]","training": "+Non-diag Precond (SOAP)"}, "16.7 14.65 15.64±0.01"),
        ({"method": "OP (ours)","training": "Default from [15]"}, "3.6 15.64 16.01±0.01"),
        ({"method": "OP (ours)","training": "−Dropout Regularisation"}, "7.1 15.15 15.78±0.03"),
        ({"method": "OP (ours)","training": "+Big LR (4 × 10−4→10−3)"}, "12.0 14.96 15.60±0.01"),
        ({"method": "OP (ours)","training": "+Big Adam ε (10−8→10−5)"}, "6.0 14.89 15.62±0.02"),
        ({"method": "OP (ours)","training": "+Non-diag Precond (SOAP)"}, "1.2 14.71 14.87±0.01"),
    ],
    benchmark="OPT next-token language modelling",
    model="OPT-125m",
    protocol="BookCorpus + Wikipedia training, evaluation split unspecified in Table 2",
    metric="Perplexity",
    direction="lower",
)

coverage("Extracted Table 1 (p. 5), Table 2 (p. 10). Table 2 compares architectures and optimizer settings. PTQ deviations cover three seeds. No evaluation corpus is inferred from the training mix. Other tables, figures and appendix results remain outside this extraction.")
