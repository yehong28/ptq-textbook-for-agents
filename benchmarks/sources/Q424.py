# Q424 | PathVQ: Reforming Computational Pathology Foundation Model for Whole Slide Image Analysis via Vector Quantization

table(
    8, "Table 1",
    [
        {"metric": "F1","direction": "higher","benchmark": "BRACS"},
        {"metric": "AUC","direction": "higher","benchmark": "BRACS"},
        {"metric": "F1","direction": "higher","benchmark": "LGG-GBM"},
        {"metric": "AUC","direction": "higher","benchmark": "LGG-GBM"},
    ],
    [
        ({"method": "CLAM-SB [49]","model": "UNI"}, "0.640±0.05 0.844±0.03 0.672±0.06 0.842±0.03"),
        ({"method": "DTFD-MIL [84]","model": "UNI"}, "0.655±0.03 0.878±0.02 0.697±0.04 0.857±0.02"),
        ({"method": "TransMIL [61]","model": "UNI"}, "0.592±0.03 0.859±0.02 0.678±0.05 0.847±0.03"),
        ({"method": "ABMIL [31]","model": "UNI"}, "0.692±0.03 0.875±0.02 0.685±0.07 0.852±0.04"),
        ({"method": "ABMIL +PathVQ","model": "UNI"}, "0.730±0.02 0.902±0.01 0.723±0.04 0.871±0.04"),
        ({"method": "ABMIL +PathVQ + SPT","model": "UNI"}, "0.747±0.01 0.906±0.01 0.752±0.03 0.879±0.02"),
        ({"method": "Roformer","model": "UNI"}, "0.678±0.03 0.882±0.01 0.675±0.03 0.861±0.02"),
        ({"method": "Roformer +PathVQ","model": "UNI"}, "0.711±0.02 0.892±0.01 0.739±0.04 0.872±0.02"),
        ({"method": "Roformer +PathVQ + SPT","model": "UNI"}, "0.754±0.02 0.910±0.01 0.758±0.02 0.886±0.01"),
        ({"method": "UNI-2 + ABMIL","model": "UNI-2"}, "0.698±0.03 0.887±0.02 0.699±0.03 0.859±0.01"),
        ({"method": "GigaPath","model": "GigaPath"}, "0.677±0.03 0.862±0.03 0.703±0.04 0.864±0.02"),
        ({"method": "TITAN","model": "TITAN"}, "0.696±0.04 0.891±0.01 0.711±0.03 0.868±0.02"),
    ],
    notes="Slide-level tumor classification and mutation prediction. PathVQ is applied to features. SPT denotes slide-level pre-training.",
)

coverage("Extracted Table 1 (p. 8). Classification results including the foundation-model comparisons and displayed uncertainty. Survival prediction and derived changes are omitted. Other tables, figures and appendix results remain outside this extraction.")
