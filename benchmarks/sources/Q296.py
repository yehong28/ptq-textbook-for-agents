# Q296  BatchQuant: Quantized-for-all Architecture Search with Robust Quantizer

table(7, "Table 3", [
    {"weight_bits":"4","activation_bits":"4"},
    {"weight_bits":"3","activation_bits":"3"},
    {"weight_bits":"2","activation_bits":"2"},
], [
    ({"method":"Single Stage","training":"190 epochs with {2, 3, 4}"}, "74.8% 73.7% 66.3%"),
    ({"method":"Two Stage","training":"65 epochs with {2, 3, 4, 32} then 125 epochs with {2, 3, 4}"}, "75.6% 74.3% 68.4%"),
],
    model="QFA biggest fixed-precision model",
    benchmark="ImageNet",
    metric="Accuracy",
    direction="higher")

coverage("Table 3 includes both elastic training schedules. Search-space and design costs were excluded, as were the accuracy comparisons plotted in figures.")
