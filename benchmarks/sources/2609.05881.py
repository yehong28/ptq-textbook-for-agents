# 2609.05881  Broken on Arrival: Non-Functional Quantized LLM

table(7, "Table VI", [
    {"model":"Qwen2.5-Coder-1.5B","method":"Library tag"},
    {"model":"Qwen2.5-Coder-1.5B","method":"Plain rebuild"},
    {"model":"Qwen2.5-Coder-1.5B","method":"WikiText imatrix rebuild"},
    {"model":"Qwen2.5-Coder-3B","method":"Library tag"},
    {"model":"Qwen2.5-Coder-3B","method":"Plain rebuild"},
    {"model":"Qwen2.5-Coder-3B","method":"WikiText imatrix rebuild"},
], [
    ({"format":"q2_K"}, "13 13 12 0 0 15"),
    ({"format":"q3_K_S"}, "15 15 14 0 0 2"),
    ({"format":"q3_K_M"}, "15 15 15 0 0 9"),
    ({"format":"q3_K_L"}, "15 15 14 0 0 7"),
],
    benchmark="HumanEval+",
    split="15-task screen",
    metric="Tasks passed",
    direction="higher",
    unit="of 15")

table(7, "Table VII", [
    {"model":"Qwen2.5-Coder-3B"},
    {"model":"phi3.5-mini"},
], [
    ({"method":"fp16"}, "11.5 6.9"),
    ({"method":"Library q4_K_M"}, "12.1 7.2"),
    ({"method":"Library q2_K"}, "66,391 184.1"),
    ({"method":"Library q3_K_S"}, "920 –"),
    ({"method":"Library q3_K_M"}, "333 –"),
    ({"method":"Library q3_K_L"}, "373 –"),
    ({"method":"Plain rebuild Q2_K, current mix"}, "– 12.3"),
    ({"method":"Own imatrix Q2_K","calibration":"WikiText-2 train"}, "14.4 10.4"),
    ({"method":"Own imatrix Q2_K","calibration":"Python code"}, "14.9 10.5"),
    ({"method":"Own imatrix Q3_K_S","calibration":"WikiText-2 train"}, "214 8.9"),
    ({"method":"Own imatrix Q3_K_S","calibration":"Python code"}, "217 8.8"),
    ({"method":"Own imatrix Q3_K_M","calibration":"WikiText-2 train"}, "72.7 7.7"),
    ({"method":"Own imatrix Q3_K_M","calibration":"Python code"}, "70.8 7.7"),
],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    split="test",
    protocol="20 chunks of 512 tokens",
    evaluator="llama.cpp 620D222",
    hardware="CPU",
    notes="The plain Qwen rebuild is labelled equal to the library, without a separate score.")

table(8, "Table VIII", [
    {"protocol":"Base"},
    {"protocol":"Context 4k"},
    {"protocol":"Context 8k"},
    {"protocol":"Token cap 2k"},
    {"protocol":"Temperature 0.2, seed 1"},
    {"protocol":"Temperature 0.2, seed 2"},
    {"protocol":"Temperature 0.2, seed 3"},
], [
    ({"model":"phi3.5-mini","method":"Plain phi3.5 Q2_K (current mix)"}, "4 4 0 2 3 4 3"),
    ({"model":"Qwen2.5-Coder-3B","method":"Lib. Qwen-3B q4_K_M"}, "15 15 15 15 15 15 15"),
    ({"model":"phi3.5-mini","method":"Lib. phi3.5 q4_K_M"}, "11 11 11 9 11 11 11"),
],
    benchmark="HumanEval+",
    split="15-task screen",
    metric="Tasks passed",
    direction="higher",
    unit="of 15")

coverage("Tables VI–VIII include paired size controls, WikiText-2 perplexities and individually labelled generation runs. Grouped suspect rows, registry tallies and the attribution table are excluded.")
