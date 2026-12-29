# 4Z2UegYSL2  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"benchmark":"Video-SALMONN 2","metric":"Correct","direction":"higher"},
    {"benchmark":"Video-SALMONN 2","metric":"EER","direction":"lower"},
    {"benchmark":"LongVALE","metric":"SODA-C","direction":"higher"},
    {"benchmark":"OmniDCBench","metric":"SODA-M","direction":"higher"},
    {"benchmark":"Three-benchmark average","metric":"Avg. Rel. Quality","direction":"higher"},
], [
    ({"method":"Original","notes":"Compression ratios in benchmark order 1.00×, 1.00×, 1.00×"}, "24.45 85.66 2.06 5.01 100.0"),
    ({"method":"+ OmniSelect","notes":"Compression ratios in benchmark order 5.12×, 5.08×, 5.14×"}, "15.18 95.65 2.20 3.39 81.53"),
    ({"method":"+ OmniZip","notes":"Compression ratios in benchmark order 5.12×, 5.18×, 5.29×"}, "17.49 92.79 2.12 4.65 89.89"),
    ({"method":"+ SEATS","notes":"Compression ratios in benchmark order 4.88×, 5.28×, 5.27×"}, "16.76 93.04 2.21 4.67 90.28"),
    ({"method":"+ KIVI","notes":"Compression ratios in benchmark order 5.29×, 5.22×, 5.17×"}, "19.42 89.64 2.15 3.46 87.10"),
    ({"method":"+ OScaR","notes":"Compression ratios in benchmark order 5.11×, 5.15×, 5.12×"}, "22.32 87.82 1.80 3.96 88.81"),
    ({"method":"+ OTT","notes":"Compression ratios in benchmark order 5.25×, 5.21×, 5.13×"}, "22.85 87.93 1.71 5.14 94.12"),
    ({"method":"+ R 2 -Omni","notes":"Compression ratios in benchmark order 5.39×, 5.34×, 5.06×"}, "23.54 85.63 2.23 4.78 99.99"),
],
    model="Qwen2.5-Omni-3B")

table(6, "Table 1", [
    {"benchmark":"Video-SALMONN 2","metric":"Correct","direction":"higher"},
    {"benchmark":"Video-SALMONN 2","metric":"EER","direction":"lower"},
    {"benchmark":"LongVALE","metric":"SODA-C","direction":"higher"},
    {"benchmark":"OmniDCBench","metric":"SODA-M","direction":"higher"},
    {"benchmark":"Three-benchmark average","metric":"Avg. Rel. Quality","direction":"higher"},
], [
    ({"method":"Original","notes":"Compression ratios in benchmark order 1.00×, 1.00×, 1.00×"}, "31.97 79.39 1.63 7.32 100.0"),
    ({"method":"+ OmniSelect","notes":"Compression ratios in benchmark order 5.10×, 4.93×, 4.81×"}, "18.74 92.82 1.48 4.77 75.03"),
    ({"method":"+ OmniZip","notes":"Compression ratios in benchmark order 5.08×, 4.99×, 4.88×"}, "20.00 91.28 1.60 5.42 80.43"),
    ({"method":"+ SEATS","notes":"Compression ratios in benchmark order 5.10×, 4.96×, 4.90×"}, "25.74 84.93 1.68 6.44 91.26"),
    ({"method":"+ KIVI","notes":"Compression ratios in benchmark order 5.00×, 5.17×, 4.97×"}, "31.25 80.82 1.52 7.07 96.45"),
    ({"method":"+ OScaR","notes":"Compression ratios in benchmark order 5.17×, 5.12×, 5.07×"}, "31.23 78.48 1.61 7.04 98.45"),
    ({"method":"+ OTT","notes":"Compression ratios in benchmark order 4.92×, 5.04×, 4.89×"}, "31.47 80.31 1.43 8.18 99.19"),
    ({"method":"+ R 2 -Omni","notes":"Compression ratios in benchmark order 5.07×, 4.94×, 4.91×"}, "31.78 79.96 1.71 7.09 100.11"),
],
    model="Qwen2.5-Omni-7B")

table(6, "Table 1", [
    {"benchmark":"Video-SALMONN 2","metric":"Correct","direction":"higher"},
    {"benchmark":"Video-SALMONN 2","metric":"EER","direction":"lower"},
    {"benchmark":"LongVALE","metric":"SODA-C","direction":"higher"},
    {"benchmark":"OmniDCBench","metric":"SODA-M","direction":"higher"},
    {"benchmark":"Three-benchmark average","metric":"Avg. Rel. Quality","direction":"higher"},
], [
    ({"method":"Original","notes":"Compression ratios in benchmark order 1.00×, 1.00×, 1.00×"}, "41.01 68.12 2.72 17.14 100.0"),
    ({"method":"+ OmniSelect","notes":"Compression ratios in benchmark order 4.92×, 5.10×, 4.93×"}, "12.87 95.02 1.54 3.47 44.98"),
    ({"method":"+ OmniZip","notes":"Compression ratios in benchmark order 4.93×, 5.12×, 5.21×"}, "13.83 94.30 1.68 3.39 46.88"),
    ({"method":"+ SEATS","notes":"Compression ratios in benchmark order 4.89×, 5.16×, 5.37×"}, "14.06 94.44 1.58 2.87 45.31"),
    ({"method":"+ KIVI","notes":"Compression ratios in benchmark order 5.01×, 5.22×, 5.26×"}, "35.75 72.19 2.61 15.01 91.27"),
    ({"method":"+ OScaR","notes":"Compression ratios in benchmark order 4.81×, 4.96×, 5.08×"}, "37.27 70.78 2.62 15.20 93.03"),
    ({"method":"+ OTT","notes":"Compression ratios in benchmark order 4.88×, 5.15×, 5.35×"}, "36.09 71.89 2.53 15.44 91.46"),
    ({"method":"+ R 2 -Omni","notes":"Compression ratios in benchmark order 5.28×, 5.08×, 4.96×"}, "37.42 71.08 2.33 17.60 93.86"),
],
    model="MiniCPM-o-4.5")

table(6, "Table 2", [
    {"benchmark":"Video-SALMONN 2","metric":"Correct","direction":"higher"},
    {"benchmark":"Video-SALMONN 2","metric":"EER","direction":"lower"},
    {"benchmark":"LongVALE","metric":"SODA-C","direction":"higher"},
    {"benchmark":"OmniDCBench","metric":"SODA-M","direction":"higher"},
    {"benchmark":"Three-benchmark average","metric":"Avg. Rel. Quality","direction":"higher"},
], [
    ({"method":"Original","notes":"Compression ratios in benchmark order 1.00×, 1.00×, 1.00×"}, "24.45 85.66 2.06 5.01 100.0"),
    ({"method":"+ OmniZip + KIVI","notes":"Compression ratios in benchmark order 5.11×, 5.23×, 5.07×"}, "18.99 89.41 1.97 3.79 86.19"),
    ({"method":"+ OmniSelect + OTT","notes":"Compression ratios in benchmark order 5.12×, 5.37×, 5.19×"}, "22.48 88.14 1.92 5.02 95.63"),
    ({"method":"+ SEATS + OScaR","notes":"Compression ratios in benchmark order 5.32×, 5.34×, 5.51×"}, "21.44 87.49 1.98 2.71 83.95"),
    ({"method":"+ R 2 -Omni","notes":"Compression ratios in benchmark order 5.39×, 5.34×, 5.06×"}, "23.54 85.63 2.23 4.78 99.99"),
],
    model="Qwen2.5-Omni-3B")

coverage("Tables 1 and 2 include all quality scores and note final-memory compression ratios. Component, allocation and retention ablations are excluded.")
