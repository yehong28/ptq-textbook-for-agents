# ICLR | qUpUiOSDpP

table(
    7, "Table 2",
    [
        {"benchmark": "SST-2","metric": "Accuracy","direction": "higher"},
        {"benchmark": "QNLI","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MRPC","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MRPC","metric": "F1","direction": "higher"},
    ],
    [
        ({"method": "FP32"}, "92.43 91.27 87.75 91.35"),
        ({"method": "P+KD","training": "3 ep. / MRPC: 9 ep.","notes": "SST-2 uses a single seed."}, "92.89 91.52±0.02 87.75 91.38"),
        ({"method": "PTQ","notes": "QNLI checkpoint undeployable."}, "69.95 - 83.33 87.64"),
        ({"method": "G-QAT","training": "3 ep.","notes": "QNLI and MRPC accuracy after one repair."}, "82.57 80.18 82.84 -"),
        ({"method": "PA-QAT","training": "3 ep."}, "91.02±0.33 90.06±0.23 85.78±0.74 89.75±0.48"),
    ],
    model="BERT-base",
    notes="Mean ± std over certified seeds where available.",
)

coverage("Extracted Table 2 (p. 7). Stage-wise accuracy and F1 including the FP32 control. Retention ratios and secure-inference costs are omitted. Other tables, figures and appendix results remain outside this extraction.")
