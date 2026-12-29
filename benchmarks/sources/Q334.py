# Q334  Matrix Compression via Randomized Low Rank and Low Precision Factorization

table(9, "Table 4", [
    {"metric":"Frobenius norm error","direction":"lower","method":"LPLR"},
    {"metric":"Frobenius norm error","direction":"lower","method":"LSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"DSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"NQ"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"NQ"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"NQ"},
], [
    ({"format":"B = B′ = 8 bits, Bnq = 1"}, "1.05 1.08 1.09 7.17 92 92 92 11 92 92 92 4"),
    ({"format":"B = B′ = 8 bits, Bnq = 2"}, "1.08 1.1 1.1 2.29 92 92 91 30 92 92 91 23"),
    ({"format":"B = B′ = 8 bits, Bnq = 4"}, "1.1 1.11 1.11 1.15 91 92 91 91 91 92 91 91"),
],
    benchmark="CIFAR10",
    model="MobileNetV3",
    protocol="Embedding compression")

table(9, "Table 4", [
    {"metric":"Accuracy","direction":"higher","unit":"%"},
    {"metric":"F1","direction":"higher","unit":"%"},
], [
    ({"method":"Unquantized"}, "91 91"),
],
    benchmark="CIFAR10",
    model="MobileNetV3",
    protocol="Embedding compression",
    notes="Unquantized reference from the caption.")

table(9, "Table 5", [
    {"metric":"Frobenius norm error","direction":"lower","method":"LPLR"},
    {"metric":"Frobenius norm error","direction":"lower","method":"LSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"DSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"NQ"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"NQ"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"NQ"},
], [
    ({"format":"B = B′ = 8 bits, Bnq = 1"}, "1.04 1.08 1.09 6.75 79 82 82 1 79 82 82 0"),
    ({"format":"B = B′ = 8 bits, Bnq = 2"}, "1.08 1.1 1.12 2.18 80 80 80 1.7 80 80 80 1.3"),
    ({"format":"B = B′ = 8 bits, Bnq = 4"}, "1.11 1.12 1.14 1.17 79 78 77 75 79 78 78 75"),
],
    benchmark="CIFAR100",
    model="MobileNetV3",
    protocol="Embedding compression")

table(9, "Table 5", [
    {"metric":"Accuracy","direction":"higher","unit":"%"},
    {"metric":"F1","direction":"higher","unit":"%"},
], [
    ({"method":"Unquantized"}, "76 76"),
],
    benchmark="CIFAR100",
    model="MobileNetV3",
    protocol="Embedding compression",
    notes="Unquantized reference from the caption.")

table(9, "Table 6", [
    {"metric":"Frobenius norm error","direction":"lower","method":"LPLR"},
    {"metric":"Frobenius norm error","direction":"lower","method":"LSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"DSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"NQ"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"NQ"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"NQ"},
], [
    ({"format":"B = B′ = 8 bits, Bnq = 1"}, "0.313 0.241 0.229 6.63 73 74 75 50 74 74 75 33"),
    ({"format":"B = B′ = 8 bits, Bnq = 2"}, "0.235 0.178 0.161 1.016 74 74 74 50 74 74 74 50"),
    ({"format":"B = B′ = 8 bits, Bnq = 4"}, "0.148 0.122 0.098 0.417 75 74 75 73 74 74 75 73"),
],
    benchmark="IMDB",
    model="BERT",
    protocol="Embedding compression")

table(9, "Table 6", [
    {"metric":"Accuracy","direction":"higher","unit":"%"},
    {"metric":"F1","direction":"higher","unit":"%"},
], [
    ({"method":"Unquantized"}, "75 74"),
],
    benchmark="IMDB",
    model="BERT",
    protocol="Embedding compression",
    notes="Unquantized reference from the caption.")

table(9, "Table 7", [
    {"metric":"Frobenius norm error","direction":"lower","method":"LPLR"},
    {"metric":"Frobenius norm error","direction":"lower","method":"LSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"DSVD"},
    {"metric":"Frobenius norm error","direction":"lower","method":"NQ"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Accuracy","direction":"higher","unit":"%","method":"NQ"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LPLR"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"LSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"DSVD"},
    {"metric":"Weighted F1","direction":"higher","unit":"%","method":"NQ"},
], [
    ({"format":"B = B′ = 8 bits, Bnq = 1"}, "0.383 0.296 0.286 5.109 41 43 43 29 38 40 40 13"),
    ({"format":"B = B′ = 8 bits, Bnq = 2"}, "0.291 0.215 0.202 1.561 42 43 43 33 39 40 40 30"),
    ({"format":"B = B′ = 8 bits, Bnq = 4"}, "0.187 0.137 0.121 0.367 42 43 43 41 39 40 40 38"),
],
    benchmark="Emotion",
    model="BERT",
    protocol="Embedding compression")

table(9, "Table 7", [
    {"metric":"Accuracy","direction":"higher","unit":"%"},
    {"metric":"F1","direction":"higher","unit":"%"},
], [
    ({"method":"Unquantized"}, "43 40"),
],
    benchmark="Emotion",
    model="BERT",
    protocol="Embedding compression",
    notes="Unquantized reference from the caption.")

table(10, "Table 8", [
    {"method":"LPLR"},
    {"method":"LPLR-SVD"},
    {"method":"Naive Quant."},
], [
    ({"metric":"Mean relative Frobenius norm error","direction":"lower"}, "0.672 0.537 0.836"),
    ({"metric":"Relative Frobenius norm error, standard deviation"}, "0.080 0.079 0.470"),
],
    benchmark="Weight matrix reconstruction",
    model="LlaMa-7b",
    format="B = B′ = 8 bits, Bnq = 4 bits")

table(10, "Table 8", [
    {"method":"LPLR"},
    {"method":"LPLR-SVD"},
    {"method":"Naive Quant."},
], [
    ({"metric":"Mean relative Frobenius norm error","direction":"lower"}, "0.548 0.540 0.836"),
    ({"metric":"Relative Frobenius norm error, standard deviation"}, "0.053 0.055 0.470"),
],
    benchmark="Weight matrix reconstruction",
    model="LlaMa-7b",
    format="B = B′ = 4 bits, Bnq = 4 bits")

coverage("Tables 4–8 include the embedding scores, unquantized caption references and LlaMa matrix errors. B and B′ label factor precisions and Bnq the comparison budget. Earlier theoretical comparisons, Table 3 and figures are excluded.")
