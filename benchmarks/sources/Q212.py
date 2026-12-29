# Q212  Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation

table(4, "Table 1", [
    {"metric":"MSE","direction":"lower","unit":"×10−3"},
], [
    ({"group_size":"1x16","method":"RTN"}, "9.0"),
    ({"group_size":"1x16","method":"RTN +4/6"}, "7.6"),
    ({"group_size":"16x16","method":"RTN"}, "12.4"),
    ({"group_size":"16x16","method":"RTN +4/6"}, "12.4"),
    ({"group_size":"1x16","method":"SR"}, "23.5"),
    ({"group_size":"1x16","method":"SR +4/6"}, "17.5"),
    ({"group_size":"1x16","method":"MS-EDEN"}, "9.4"),
],
    model="NVFP4 quantizer",
    benchmark="N(0, 1)",
    format="NVFP4",
    protocol="Quadratic rounding error")

coverage("Table 1 covers the normal-input quantizer comparison. Table 2 gives kernel operation counts. Pre-training curves and speed plots were not digitized. The Nanochat final losses in Table 5 follow the references.")
