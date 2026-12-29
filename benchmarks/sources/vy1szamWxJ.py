# ICLR | vy1szamWxJ

table(
    8, "Table 1",
    [
        {"method": "CTV","metric": "Admissions"},
        {"method": "WV","metric": "Admissions"},
        {"method": "RM","metric": "Admissions"},
        {"method": "Mix","metric": "Admissions"},
        {"method": "Joint","metric": "Admissions"},
        {"method": "Joint vs Mix","metric": "Extra admissions"},
    ],
    [
        ({"protocol": "ρ = .001, .01, .05, .1, .25","format": "INT4 keys, INT4 values"}, "0 0 0 0 0 0"),
        ({"protocol": "ρ = .5","format": "INT4 keys, INT4 values"}, "1 8 1 8 10 2"),
        ({"protocol": "ρ = 1","format": "INT4 keys, INT4 values"}, "16 40 38 50 53 3"),
        ({"protocol": "ρ = .001, .01","format": "INT8 keys, INT4 values"}, "0 0 0 0 0 0"),
        ({"protocol": "ρ = .05","format": "INT8 keys, INT4 values"}, "0 15 0 15 15 0"),
        ({"protocol": "ρ = .1","format": "INT8 keys, INT4 values"}, "21 63 20 63 63 0"),
        ({"protocol": "ρ = .25","format": "INT8 keys, INT4 values"}, "67 72 67 72 72 0"),
        ({"protocol": "ρ = .5, 1","format": "INT8 keys, INT4 values"}, "72 72 72 72 72 0"),
    ],
    model="GPT-2",
    benchmark="WikiText-2",
    split="validation prefix, 512 tokens",
    unit="Count out of 72",
    notes="Each grouped budget has the displayed count. Extra counts admissions by Joint rejected by Mix.",
)

coverage("Extracted Table 1 (p. 8). Post-hoc replay across layers 0, 6 and 11. Per-head inequalities in Table 2 are omitted. Other tables, figures and appendix results remain outside this extraction.")
