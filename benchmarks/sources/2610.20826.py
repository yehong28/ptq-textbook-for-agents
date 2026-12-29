# 2610.20826  Task-Phase-Conditioned Expert Routing Is Not a Reliable Proxy

table(8, "Table 3", [
    {"metric":"Mean KLD","direction":"lower"},
    {"metric":"Top-1 agreement","direction":"higher","unit":"%"},
], [
    ({"method":"Uniform (baseline)"}, "0.014725±0.000430 97.5"),
    ({"method":"C1"}, "0.015276±0.000400 97.4"),
    ({"method":"C2"}, "0.015327±0.000405 97.3"),
    ({"method":"C3"}, "0.015362±0.000407 97.3"),
    ({"method":"C4"}, "0.015363±0.000403 97.4"),
    ({"method":"C5"}, "0.015507±0.000423 97.3"),
    ({"method":"C6"}, "0.015662±0.000459 97.3"),
    ({"method":"C7"}, "0.015709±0.000451 97.3"),
    ({"method":"C8"}, "0.015851±0.000457 97.3"),
],
    model="Qwen-3.6-35B-A3B",
    benchmark="The Stack v3",
    evaluator="ik llama.cpp",
    notes="Approximately 331K coding tokens at context 512. Mean KLD ± standard error and top-1 agreement against a Q8_0 reference.",
    mixed_precision="Flat regime, ∼4 bpw")

table(8, "Table 4", [
    {"metric":"Mean KLD","direction":"lower"},
    {"metric":"KLD p99","direction":"lower"},
    {"metric":"Top-1 agreement","direction":"higher","unit":"%"},
], [
    ({"method":"Uniform U (baseline)"}, "0.034321±0.000608 0.437 95.8"),
    ({"method":"cv 0.5"}, "0.038249±0.000659 0.490 95.6"),
    ({"method":"cv 1.5"}, "0.038142±0.000665 0.487 95.6"),
    ({"method":"cv 3.0"}, "0.038223±0.000662 0.492 95.6"),
],
    model="Qwen-3.6-35B-A3B",
    benchmark="The Stack v3",
    evaluator="ik llama.cpp",
    notes="Approximately 331K coding tokens at context 512. Mean KLD ± standard error and top-1 agreement against a Q8_0 reference.",
    mixed_precision="Steep regime, ∼2.7 bpw, IQ2 floor")

table(9, "Table 5", [
    {"metric":"Mean KLD","direction":"lower"},
    {"metric":"KLD p99","direction":"lower"},
    {"metric":"Top-1 agreement","direction":"higher","unit":"%"},
], [
    ({"method":"Uniform U (baseline)"}, "0.034321±0.000608 0.437 95.8"),
    ({"method":"random, seed 42"}, "0.037728±0.000642 0.483 95.7"),
    ({"method":"random, seed 1337"}, "0.037808±0.000617 0.495 95.6"),
],
    model="Qwen-3.6-35B-A3B",
    benchmark="The Stack v3",
    evaluator="ik llama.cpp",
    notes="Approximately 331K coding tokens at context 512. Mean KLD ± standard error and top-1 agreement against a Q8_0 reference.",
    mixed_precision="∼2.7 bpw, random-selection control")

coverage("Tables 3–5 include full-corpus allocations and random controls. The score-guided range in Table 5 repeats the individual allocations in Table 4. Routing statistics and ladder definitions are excluded.")
