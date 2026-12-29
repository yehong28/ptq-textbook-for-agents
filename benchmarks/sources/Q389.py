# Q389  Learning Optimal Lattice Vector Quantizers for End-to-end Neural Image Compression

table(8, "Table 1", [
    {"model":"Bmshj2018"},
    {"model":"SwinT-ChARM"},
    {"model":"LIC-TCM"},
], [
    ({"protocol":"Factorized (w/o context)"}, "-22.60% -12.44% -8.51%"),
    ({"protocol":"Checkerboard"}, "-11.94% -6.37% -2.18%"),
    ({"protocol":"Channel-wise Autoregressive"}, "-10.61% -5.61% -2.03%"),
    ({"protocol":"Spatial-wise Autoregressive"}, "-8.31% -2.31% -0.95%"),
],
    benchmark="Image compression vs scalar quantizer",
    metric="Bitrate savings (BD-rate)",
    notes="Page 7 describes Kodak and CLIC validation. The table does not attribute these figures to a single dataset.",
    method="OLVQ",
    format="32-dimensional lattice")

table(9, "Table 2", [
    {"model":"Bmshj2018","protocol":"Factorized"},
    {"model":"Bmshj2018","protocol":"Checkerboard"},
    {"model":"SwinT-ChARM","protocol":"Factorized"},
    {"model":"SwinT-ChARM","protocol":"Checkerboard"},
], [
    ({"method":"E8, Gosset lattice"}, "-6.58% -4.95% -5.12% -2.19%"),
    ({"method":"Optimized 8-dimension lattice","notes":"Page 7 describes Kodak and CLIC validation. The table does not attribute these figures to a single dataset. Table 2 prints 10.92% for Bmshj2018 factorized. The prose and Table 3 give -10.92%."}, "10.92% -6.47% -6.03% -3.02%"),
    ({"method":"A16, Barnes-Wall lattice"}, "-8.15% -6.15% -5.23% -3.12%"),
    ({"method":"Optimized 16-dimension lattice"}, "-15.73% -8.82% -7.42% -4.64%"),
    ({"method":"A24, Leech lattice"}, "-12.82% -7.54% -6.69% -3.47%"),
    ({"method":"Optimized 24-dimension lattice"}, "-20.49% -10.71% -10.68% -5.89%"),
],
    benchmark="Image compression vs scalar quantizer",
    metric="Bitrate savings (BD-rate)",
    notes="Page 7 describes Kodak and CLIC validation. The table does not attribute these figures to a single dataset.")

table(9, "Table 3", [
    {"model":"Bmshj2018","protocol":"Factorized"},
    {"model":"Bmshj2018","protocol":"Checkerboard"},
    {"model":"SwinT-ChARM","protocol":"Factorized"},
    {"model":"SwinT-ChARM","protocol":"Checkerboard"},
], [
    ({"method":"Optimized 8-dimension LVQ"}, "-10.92% -6.47% -6.03% -3.02%"),
    ({"method":"Optimized 8-dimension GVQ"}, "-12.10% -7.82% -7.59% -4.19%"),
    ({"method":"Optimized 16-dimension LVQ"}, "-15.73% -8.82% -7.42% -4.64%"),
    ({"method":"Optimized 16-dimension GVQ"}, "-17.59% -10.48% -9.41% -6.03%"),
    ({"method":"Optimized 24-dimension LVQ"}, "-20.49% -10.71% -10.68% -5.89%"),
    ({"method":"Optimized 24-dimension GVQ"}, "-22.74% -12.80% -13.15% -8.28%"),
],
    benchmark="Image compression vs scalar quantizer",
    metric="Bitrate savings (BD-rate)",
    notes="Page 7 describes Kodak and CLIC validation. The table does not attribute these figures to a single dataset.")

coverage("Tables 1–3 keep the signs printed in the tables, including a discrepancy between Tables 2 and 3. The timing comparison and rate-distortion curves are excluded.")
