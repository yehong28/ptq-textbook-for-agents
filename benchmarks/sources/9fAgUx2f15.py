# 9fAgUx2f15  000

table(7, "Table 1", [
    {"model":"MLP","benchmark":"Sudoku"},
    {"model":"Attention","benchmark":"Maze"},
], [
    ({"method":"Int8","protocol":"Activation scaling per-tensor","notes":"Integer-MAC compatible ✓"}, "84.0±.1 83.6±.3"),
    ({"method":"FP8 (e4m3)","protocol":"Activation scaling per-tensor","notes":"Integer-MAC compatible ✗"}, "84.1±.1 84.6±.2"),
    ({"method":"FP8 (e5m2)","protocol":"Activation scaling per-tensor","notes":"Integer-MAC compatible ✗"}, "84.0±.1 84.7±.2"),
    ({"method":"Int4","protocol":"Activation scaling per-tensor","notes":"Integer-MAC compatible ✓"}, "0.0±.01 73.5±.4"),
    ({"method":"FP4","protocol":"Activation scaling per-tensor","notes":"Integer-MAC compatible ✗"}, "0.6±.01 0.4±.3"),
    ({"method":"MXINT4","protocol":"Activation scaling per-block, integer","notes":"Integer-MAC compatible ✓"}, "80.1 84.7"),
    ({"method":"MXFP4","protocol":"Activation scaling per-block, float","notes":"Integer-MAC compatible ✗"}, "72.7±.4 85.1"),
    ({"method":"MXFP6 † (6-bit ref.)","protocol":"Activation scaling per-block, float","notes":"Integer-MAC compatible ✗"}, "∼84.9 ∼85.4"),
    ({"method":"FP (reference)","protocol":"Activation scaling n/a","notes":"Integer-MAC compatible ✗"}, "84.1 84.7"),
],
    metric="Final-step exact accuracy",
    direction="higher",
    unit="%")

coverage("Table 1 includes the format ladder and floating-point reference. Per-tensor uncertainties span three calibration seeds. Approximate values keep their printed marker. QAT/LSQ and ARC-AGI results are excluded.")
