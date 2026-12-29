# DYO9cA1uIU  Published as a conference paper at ICLR 2026

table(10, "Table 2", [
    {"benchmark":"Object HalBench","metric":"Resp","direction":"lower"},
    {"benchmark":"Object HalBench","metric":"Ment","direction":"lower"},
    {"benchmark":"POPE","metric":"F1","direction":"higher"},
    {"benchmark":"MMHal-Bench","metric":"Score","direction":"higher"},
    {"benchmark":"MMHal-Bench","metric":"Hall","direction":"lower"},
], [
    ({"method":"Qwen-VL-Chat","model":"Qwen-7B","notes":"Parameters 9.6B"}, "40.4 20.7 74.9 2.76 38.5"),
    ({"method":"LLaVA-1.5-7B","model":"Vicuna-7B","notes":"Parameters 7B"}, "53.6 25.2 86.1 2.36 51.0"),
    ({"method":"VCD","model":"Vicuna-1.5-7B","notes":"Parameters 7B"}, "48.8 24.3 84.5 2.12 54.2"),
    ({"method":"OPERA","model":"Vicuna-1.5-7B","notes":"Parameters 7B"}, "45.1 22.3 85.4 2.15 54.2"),
    ({"method":"HA-DPO","model":"Vicuna-1.5-7B","notes":"Parameters 7B"}, "39.9 19.9 86.8 1.98 60.4"),
    ({"method":"POVID","model":"Vicuna-1.5-7B","notes":"Parameters 7B"}, "48.1 24.4 86.3 2.08 56.2"),
    ({"method":"LLaVA-RLHF","model":"Vicuna-1.5-13B","notes":"Parameters 13B"}, "38.1 18.9 82.7 2.02 62.5"),
    ({"method":"LURE","model":"Vicuna-1.5-7B","notes":"Parameters 7B"}, "27.7 17.3 - 1.64 60.4"),
    ({"method":"RLHF-V","model":"Vicuna-13B","notes":"Parameters 13B"}, "12.2 7.5 86.2 2.45 51.0"),
    ({"method":"RLAIF-V","model":"Vicuna-1.5-7B","notes":"Parameters 7B"}, "8.5 4.3 - 3.06 29.2"),
    ({"method":"MiniCPM-V","model":"MiniCPM-2.4B","notes":"Parameters 2.8B"}, "21.6 11.5 79.5 3.70 24.9"),
    ({"method":"MiniCPM-V-2","model":"MiniCPM-2.4B","notes":"Parameters 2.8B"}, "14.5 7.8 86.3 4.09 18.2"),
    ({"method":"Mini-Gemini-2B","model":"Gemma-2B","notes":"Parameters 2B"}, "29.7 21.1 85.6 2.83 18.8"),
    ({"method":"Bunny-2B","model":"Qwen-1.5-1.8","notes":"Parameters 2.2B"}, "50.2 23.4 85.8 2.72 19.3"),
    ({"method":"LLaVA-FA-2B","model":"Qwen-2.5-7B","notes":"Parameters 2.2B"}, "11.2 7.7 87.5 2.79 17.5"),
])

coverage("Table 2 includes both model blocks for hallucination evaluation. Table 1 task headers were absent from the extracted header row. Latency and ablations are excluded.")
