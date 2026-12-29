# Q160  Scaling Law for Quantization-Aware Training

table(8, "Table 2", [
    {"training":"200B tokens"},
    {"training":"400B tokens"},
    {"training":"600B tokens"},
    {"training":"800B tokens"},
    {"training":"1T tokens"},
], [
    ({"method":"BF16","metric":"Loss"}, "2.0468 2.0230 2.0064 1.9748 1.9665"),
    ({"method":"W4A4","weight_bits":"4","activation_bits":"4","group_size":"64","metric":"Loss"}, "2.0621 2.0407 2.0250 1.9951 1.9877"),
    ({"method":"W4A4 vs BF16","metric":"Quantization error","weight_bits":"4","activation_bits":"4","group_size":"64"}, "0.0153 0.0177 0.0186 0.0203 0.0212"),
],
    model="7B MoE (0.7B active)",
    benchmark="OLMo2-Mix-1124",
    direction="lower",
    notes="The experimental setup specifies smoothed training loss as an estimate of validation loss.")

coverage("Table 2 includes the large MoE comparison and quantization error. Regression coefficients and scaling-law diagnostics are excluded.")
