# ICLR | zaBYeZd24c

table(
    7, "Table 2",
    [
        {"model": "Huginn-3.5B (32)"},
        {"model": "Recurrent-OLMo-2 (32)"},
        {"model": "Ouro-1.4B (4)"},
        {"model": "Ouro-2.6B (4)"},
    ],
    [
        ({"method": "bf16"}, "42 41 73 81"),
        ({"method": "alone","format": "w4c"}, "33 35 7 78"),
        ({"method": "+precise","format": "w4c"}, "37 46 66 74"),
        ({"method": "alone","format": "w3a"}, "3 2 0 0"),
        ({"method": "+precise","format": "w3a"}, "40 45 0 50"),
    ],
    benchmark="GSM8K",
    metric="Accuracy",
    direction="higher",
    unit="%",
    notes="n=100 per entry. +precise runs the second half of loops at full precision. Model parentheses give loop counts.",
)

table(
    8, "Table 3",
    [
        {"benchmark": "Sudoku-Extreme","metric": "Exact accuracy","direction": "higher","unit": "%"},
    ],
    [
        ({"method": "Fixed depth"}, "61.1"),
        ({"method": "+ stop at the halting head"}, "63.0"),
        ({"method": "+ 8-bit finishing = controller"}, "75.8"),
        ({"method": "+ latent sampling (add-on)"}, "78.7"),
        ({"method": "Controller with full-precision finishing"}, "75.7"),
        ({"method": "Uniform refinement, full precision"}, "72.4"),
        ({"method": "Confidence-gated refinement, full precision"}, "71.5"),
        ({"method": "Finish where the head has not stopped"}, "73.2"),
        ({"method": "Finish a random set of the same size","notes": "Paired 95% interval [71.2, 71.4]."}, "71.3"),
    ],
    model="20 compressed models (mean)",
    split="held out",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8). Language model and Sudoku comparisons. Cost, finishing steps and the controller-minus-fixed-depth contrast are omitted. Other tables, figures and appendix results remain outside this extraction.")
