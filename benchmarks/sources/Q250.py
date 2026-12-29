# Q250  Graph is a Natural Regularization: Revisiting Vector Quantization for Graph Representation Learning

table(8, "Table 3", [
    {"benchmark":"Cora"},
    {"benchmark":"PubMed"},
    {"benchmark":"Citeseer"},
    {"benchmark":"Photo"},
    {"benchmark":"Computer"},
    {"benchmark":"WikiCS"},
    {"benchmark":"Ratings"},
    {"benchmark":"Roman"},
    {"benchmark":"Questions","metric":"ROC-AUC"},
], [
    ({"method":"GCN","model":"GCN"}, "75.65±1.37 78.80±0.60 71.60±0.40 92.70±0.20 89.65±0.52 77.47±0.85 48.70±0.63 73.69±0.74 76.09±1.27"),
    ({"method":"GAT","model":"GAT"}, "76.24±1.62 79.00±0.40 72.10±1.10 93.87±0.11 90.78±0.13 76.91±0.82 52.70±0.62 88.75±0.41 76.79±0.71"),
    ({"method":"GraphGPS","model":"GraphGPS"}, "82.84±1.03 79.94±0.26 72.73±1.23 95.06±0.13 91.19±0.54 78.66±0.49 53.10±0.42 82.00±0.61 71.73±1.47"),
    ({"method":"SGFormer","model":"SGFormer"}, "84.50±0.80 80.30±0.60 72.60±0.20 95.10±0.47 91.99±0.76 73.46±0.56 48.01±0.49 79.10±0.32 72.15±1.31"),
    ({"method":"Exphomer","model":"Exphomer"}, "82.77±1.38 79.46±0.35 71.63±1.19 95.35±0.22 91.47±0.17 78.54±0.49 53.51±0.46 89.03±0.37 -"),
    ({"method":"NodeFormer","model":"NodeFormer"}, "83.20±0.90 79.90±1.00 72.50±1.10 93.46±0.35 86.98±0.62 74.73±0.94 43.86±0.35 64.49±0.73 74.27±1.46"),
    ({"method":"GQT","model":"GQT"}, "86.44±1.58 81.60±1.35 73.14±1.26 94.46±0.68 92.13±0.23 80.03±0.19 54.04±0.12 89.85±0.73 76.52±1.52"),
    ({"method":"GQT + EMA","model":"GQT"}, "86.23±1.19 81.41±1.24 73.08±1.58 94.01±0.57 91.95±0.18 79.98±0.23 54.10±0.08 89.91±0.51 75.94±1.16"),
    ({"method":"GQT + AP","model":"GQT"}, "85.89±0.94 83.31±0.97 72.56±1.38 96.15±1.21 94.46±0.36 82.03±0.59 54.54±0.24 90.46±0.52 76.96±1.17"),
    ({"method":"GQT + Reset","model":"GQT"}, "86.15±1.07 83.50±1.01 71.59±1.37 95.15±0.55 94.79±0.48 82.84±0.23 54.41±0.17 90.50±0.42 78.13±0.98"),
    ({"method":"GQT + PT","model":"GQT"}, "85.71±1.44 80.92±1.15 79.53±1.23 94.74±0.76 92.35±0.35 75.65±0.78 54.50±0.14 89.76±0.68 76.74±1.34"),
    ({"method":"GQT + SimVQ","model":"GQT"}, "86.02±1.64 82.56±1.02 72.58±1.14 95.21±0.77 94.23±0.21 81.78±0.32 53.98±0.15 90.15±0.66 76.35±1.21"),
    ({"method":"GQT + RGVQ","model":"GQT"}, "88.34±1.32 86.54±1.41 81.25±1.01 97.66±1.05 95.67±0.36 83.58±0.66 55.16±0.19 90.98±0.66 78.26±1.07"),
],
    metric="Accuracy",
    direction="higher",
    protocol="Node classification")

coverage("Table 3 includes all nine datasets, mean and uncertainty together. Other transfer results, codebook utilization and ablations remain outstanding.")
