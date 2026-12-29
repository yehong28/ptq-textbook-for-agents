# Q416 | Quartet: Native FP4 Training Can Be Optimal for Large Language Models

table(
    10, "Table 3",
    [
        {"training": "D/N 25×"},
        {"training": "D/N 50×"},
        {"training": "D/N 100×"},
        {"training": "D/N 200×"},
        {"training": "D/N 400×"},
    ],
    [
        ({"method": "LUQ–INT4"}, "3.73 3.68 3.66 3.43 3.40"),
        ({"method": "LUQ–FP4"}, "4.81 4.91 4.88 4.84 4.80"),
        ({"method": "Jetfire–FP4"}, "7.03 6.94 6.76 6.62 6.58"),
        ({"method": "HALO–FP4"}, "6.65 7.04 6.55 6.50 5.38"),
        ({"method": "LSS–INT4"}, "NaN 3.40 NaN NaN NaN"),
        ({"method": "Quartet"}, "3.49 3.38 3.29 3.24 3.20"),
    ],
    model="Llama 30M",
    benchmark="C4",
    split="validation",
    metric="Loss",
    direction="lower",
)

coverage("Extracted Table 3 (p. 10). Only the validation-loss grid is transcribed. Fitted efficiency coefficients are omitted. Other tables, figures and appendix results remain outside this extraction.")
