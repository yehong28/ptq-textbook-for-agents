# Q351 | Binarized Neural Machine Translation

table(
    6, "Table 1",
    [
        {"benchmark": "WMT","split": "validation","metric": "Loss","direction": "lower"},
        {"benchmark": "WMT2014 De-En","metric": "BLEU","direction": "higher","protocol": "Beam size 4"},
    ],
    [
        ({"method": "FLOAT"}, "1.39 26.35"),
        ({"method": "BMT-1"}, "1.38 25.93"),
        ({"method": "BMT-2"}, "1.40 25.44"),
        ({"method": "BMT-3"}, "1.51 24.11"),
        ({"method": "BMT-4"}, "1.72 21.55"),
        ({"method": "BMT-5"}, "1.60 21.06"),
        ({"method": "BMT-6"}, "1.89 17.87"),
        ({"method": "BMT-7"}, "1.76 18.27"),
        ({"method": "BMT-8"}, "2.81 9.42"),
        ({"method": "BASE [33, 28]"}, "8.07 0.21"),
    ],
    model="6L6L Transformer",
    training="WMT2017 De-En",
)

coverage("Extracted Table 1 (p. 6). Printed method names distinguish the binarization masks. The checkmark matrix is not converted to global bit widths. Other tables, figures and appendix results remain outside this extraction.")
