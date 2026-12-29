# GXwXAz1F9u  Under review as a conference paper at ICLR 2027

table(7, "Table 6", [
    {"metric":"Model size","direction":"lower","unit":"MB"},
    {"metric":"AUROC","direction":"higher"},
    {"metric":"AUPRC","direction":"higher"},
], [
    ({"method":"FP32","format":"FP32"}, "0.54 0.7667 0.6673"),
    ({"method":"INT8","format":"INT8"}, "0.16 0.7611 0.6589"),
],
    model="A1 encoder",
    benchmark="OpenNeuro ds008108",
    split="Patient-level test")

coverage("The FP32 and INT8 comparison in Table 6 reports storage and discrimination metrics. Unquantized temporal mechanism studies and cross-cohort comparisons are excluded.")
