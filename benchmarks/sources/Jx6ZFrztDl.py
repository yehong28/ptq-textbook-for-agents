# Jx6ZFrztDl  Under review as a conference paper at ICLR 2027

table(9, "Table 3", [
    {"benchmark":"HumanEval","mixed_precision":"5% at FP16, rest 4-bit"},
    {"benchmark":"HumanEval","mixed_precision":"10% at FP16, rest 4-bit"},
    {"benchmark":"HumanEval+","mixed_precision":"5% at FP16, rest 4-bit"},
    {"benchmark":"HumanEval+","mixed_precision":"10% at FP16, rest 4-bit"},
    {"benchmark":"HumanEval and HumanEval+","mixed_precision":"Average over 5% and 10% FP16 settings","metric":"Average Pass@1"},
], [
    ({"model":"LLaMA3.2-3B","method":"Random"}, "30.49±2.464 30.69±2.344 27.24±2.666 28.46±2.473 29.22±2.364"),
    ({"model":"LLaMA3.2-3B","method":"Magnitude"}, "30.08±1.939 31.71±1.863 27.24±1.664 29.67±1.466 29.67±1.661"),
    ({"model":"LLaMA3.2-3B","method":"OBS"}, "35.98±0.931 36.18±0.203 33.33±1.236 33.54±0.610 34.76±0.535"),
    ({"model":"LLaMA3.2-3B","method":"|WAG|"}, "35.98±2.199 37.80±1.408 32.93±1.760 34.15±1.269 35.21±1.630"),
    ({"model":"LLaMA3.2-3B","method":"OBS+|WAG|"}, "38.01±0.407 37.20±0.704 35.37±0.352 33.94±0.538 36.13±0.403"),
    ({"model":"Gemma3-12B","method":"Random"}, "54.88±0.610 56.10±0.610 48.37±0.733 49.80±0.203 52.29±0.152"),
    ({"model":"Gemma3-12B","method":"Magnitude"}, "55.89±0.538 55.49±1.220 50.41±0.813 48.98±1.132 52.69±0.366"),
    ({"model":"Gemma3-12B","method":"OBS"}, "56.10±1.760 54.88±1.760 49.59±1.016 49.19±1.587 52.44±1.504"),
    ({"model":"Gemma3-12B","method":"|WAG|"}, "55.28±2.473 56.50±1.423 51.02±2.473 50.20±2.063 53.25±1.252"),
    ({"model":"Gemma3-12B","method":"OBS+|WAG|"}, "55.89±0.203 57.32±0.610 49.80±0.538 51.42±0.203 53.61±0.221"),
],
    metric="Pass@1",
    direction="higher",
    unit="%",
    protocol="SliM-LLM, three seeds")

coverage("Table 3 includes both model blocks, both retention fractions, the reported averages and uncertainty. Pruning and other studies are excluded.")
