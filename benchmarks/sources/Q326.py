# Q326  Language Quantized AutoEncoders: Towards Unsupervised Text-Image Alignment

table(6, "Table 1", [
    {"protocol":"Task induction ✗, inner shots 1, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 3, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 5, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 1"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 3"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 5"},
    {"protocol":"Reported average"},
], [
    ({"model":"ASCII (64x64 img)","method":"ASCII (64x64 img)"}, "0 5.2 5.9 6.5 4.5 4.8 5.2 4.59"),
    ({"model":"MAE + Linear","method":"MAE + Linear"}, "0 8.9 11.4 13.5 12.8 15.6 19.8 11.71"),
    ({"model":"Frozen","method":"Frozen"}, "1.7 33.7 66 66 63 65 63.7 51.3"),
    ({"model":"untrained LQAE","method":"untrained LQAE"}, "0 8.2 13.8 14.5 10.4 12.7 15.6 10.74"),
    ({"model":"LQAE (ours)","method":"LQAE (ours)"}, "1.5 35.2 68.2 69.8 68.5 68.7 65.9 53.97"),
],
    benchmark="Open-Ended miniImageNet 2-Way",
    metric="Accuracy",
    direction="higher",
    unit="%")

table(6, "Table 2", [
    {"protocol":"Task induction ✗, inner shots 1, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 3, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 5, repeats 0"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 1"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 3"},
    {"protocol":"Task induction ✓, inner shots 1, repeats 5"},
    {"protocol":"Reported average"},
], [
    ({"model":"ASCII (64x64 img)","method":"ASCII (64x64 img)"}, "0 0 0 0 0 0 0 0"),
    ({"model":"MAE + Linear","method":"MAE + Linear"}, "0.3 2 2.5 3.2 3.1 3.5 3.6 2.6"),
    ({"model":"Frozen","method":"Frozen"}, "0.9 14.5 34.7 33.8 33.8 33.3 32.8 26.26"),
    ({"model":"untrained LQAE","method":"untrained LQAE"}, "0 1.2 1.6 2.3 2.1 1.9 2.3 1.63"),
    ({"model":"LQAE","method":"LQAE"}, "1 15.7 35.9 36.5 31.9 36.4 45.9 29.04"),
],
    benchmark="Open-Ended miniImageNet 5-Way",
    metric="Accuracy",
    direction="higher",
    unit="%")

coverage("Tables 1 and 2 include all task induction, inner-shot and repeat configurations and printed averages. Fast VQA and variant comparisons remain untranscribed.")
