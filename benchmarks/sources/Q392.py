# Q392 | Accuracy is Not All You Need

table(
    8, "Table 2",
    [
        {"method": "16bit"},
        {"method": "BnB W8A8"},
        {"method": "GPTQ W8A16"},
        {"method": "SQ W8A8"},
        {"method": "GPTQ W4A16"},
        {"method": "AWQ W4A16"},
        {"method": "BnB W4A4"},
    ],
    [
        ({"model": "Llama-2 7b chat"}, "6.375 6.375 6.384 6.377 6.018 6.015 6.317"),
        ({"model": "Llama-2 13b chat"}, "6.515 6.540 6.515 6.862 6.459 6.443 6.806"),
        ({"model": "Llama-2 70b chat"}, "7.431 7.059 7.225 7.003 6.801 6.937 7.018"),
        ({"model": "Yi-6b chat"}, "6.187 5.937 6.087 - 5.751 6.096 5.840"),
        ({"model": "Yi-34b chat"}, "7.387 7.220 7.337 - 7.156 7.053 7.185"),
    ],
    benchmark="MT-Bench",
    metric="Average of turn-1 and turn-2 scores",
    direction="higher",
    evaluator="GPT4",
)

coverage("Extracted Table 2 (p. 8). NA entries for Yi chat models are left blank. Noise experiments and qualitative evaluations are not transcribed. Other tables, figures and appendix results remain outside this extraction.")
