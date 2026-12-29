# AenXyGuGX8  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"model":"π 0.5","benchmark":"LIBERO Spa.","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"π 0.5","benchmark":"LIBERO Obj.","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"π 0.5","benchmark":"LIBERO Goal","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"π 0.5","benchmark":"LIBERO Long","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"π 0.5","benchmark":"LIBERO Avg.","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"π 0.5","metric":"Steps","direction":"lower"},
    {"model":"π 0.5","metric":"Translation error","direction":"lower","unit":"mm"},
    {"model":"π 0.5","metric":"Rotation error","direction":"lower","unit":"degrees"},
    {"model":"GR00T-N1.5","benchmark":"LIBERO Spa.","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"GR00T-N1.5","benchmark":"LIBERO Obj.","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"GR00T-N1.5","benchmark":"LIBERO Goal","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"GR00T-N1.5","benchmark":"LIBERO Long","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"GR00T-N1.5","benchmark":"LIBERO Avg.","metric":"Success rate","direction":"higher","unit":"%"},
    {"model":"GR00T-N1.5","metric":"Steps","direction":"lower"},
    {"model":"GR00T-N1.5","metric":"Translation error","direction":"lower","unit":"mm"},
    {"model":"GR00T-N1.5","metric":"Rotation error","direction":"lower","unit":"degrees"},
], [
    ({"method":"BF16 ref."}, "98.4 97.8 98.4 93.4 97.0 159.7 60.37 14.19 87.4 91.8 89.4 75.8 86.1 237.2 85.40 18.35"),
    ({"method":"GPTQ","weight_bits":"4","activation_bits":"16"}, "15.0 39.0 10.0 0.0 16.0 248.0 161.19 27.62 43.0 73.0 49.0 60.0 56.3 320.0 160.32 26.91"),
    ({"method":"AWQ","weight_bits":"4","activation_bits":"16"}, "4.0 29.0 11.0 2.0 11.5 255.0 171.22 29.26 38.0 74.0 51.0 64.0 56.8 322.0 167.18 28.03"),
    ({"method":"OmniQuant","weight_bits":"4","activation_bits":"16"}, "8.0 23.0 10.0 0.0 10.3 260.0 176.23 29.93 39.0 65.0 43.0 53.0 50.0 338.0 176.80 29.52"),
    ({"method":"ActQuant","weight_bits":"4","activation_bits":"16"}, "98.8 99.0 96.4 91.6 96.5 191.2 72.08 15.52 87.8 93.0 86.8 73.8 85.4 275.1 102.56 19.65"),
    ({"method":"QVLA","weight_bits":"4","activation_bits":"16"}, "98.0 97.2 96.4 91.8 95.9 193.0 72.58 14.56 86.0 90.4 86.6 72.6 83.9 272.5 106.46 20.35"),
    ({"method":"SmoothQuant","weight_bits":"4","activation_bits":"8"}, "98.2 98.4 95.6 93.4 96.4 169.6 72.50 18.81 82.6 91.6 88.2 78.8 85.3 255.4 103.16 22.31"),
    ({"method":"DuQuant","weight_bits":"4","activation_bits":"8"}, "94.6 98.0 93.8 91.0 94.4 168.2 74.94 19.06 73.4 86.6 81.2 77.8 79.8 263.0 113.46 23.05"),
    ({"method":"QuantVLA","weight_bits":"4","activation_bits":"8"}, "98.7 98.0 98.0 96.0 97.7 186.4 70.33 18.17 93.6 93.2 90.4 73.4 87.7 267.2 97.77 21.86"),
    ({"method":"SmoothQuant","weight_bits":"4","activation_bits":"4"}, "83.0 88.0 40.0 26.0 59.3 211.0 139.02 28.22 85.2 84.8 81.6 79.4 82.8 259.0 147.25 28.80"),
    ({"method":"DuQuant","weight_bits":"4","activation_bits":"4"}, "96.2 98.2 93.4 88.6 94.1 171.5 91.47 20.75 64.4 74.8 63.2 79.0 70.4 284.0 148.33 28.89"),
    ({"method":"QuantVLA","weight_bits":"4","activation_bits":"4"}, "96.0 100.0 98.0 86.0 95.0 168.6 85.19 19.88 63.2 71.8 60.8 67.4 65.8 269.5 154.74 29.81"),
    ({"method":"HoloQ-VLA","weight_bits":"4","activation_bits":"4"}, "97.0 100.0 96.0 94.0 96.8 189.6 84.72 16.64 86.8 90.8 90.0 79.2 86.7 263.8 106.84 20.40"),
    ({"method":"DyQ-VLA ∗","weight_bits":"4","mixed_precision":"Dynamic activation precision"}, "98.8 98.4 98.0 96.0 97.8 149.5 55.20 13.23 89.4 93.4 90.4 80.8 88.5 219.8 85.07 18.04"),
],
    benchmark="LIBERO")

coverage("Table 1 includes both LIBERO panels and the full success, step and pose-error results. RoboTwin, real-world performance, runtime and ablation tables are omitted.")
