# Q214  Float8@2bits: Entropy Coding Enables Data-Free Model Compression

table(7, "Table 3", [
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-1 7B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-1 13B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-1 30B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-2 7B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-2 13B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-2 70B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-3.1 8B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"LLaMA-3.1 70B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-1 7B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-1 13B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-1 30B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-2 7B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-2 13B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-2 70B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-3.1 8B"},
    {"benchmark":"LM Eval eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"LLaMA-3.1 70B"},
], [
    ({"method":"Base","effective_bits":"16"}, "7.08 6.61 5.98 6.98 6.47 5.52 8.43 5.82 63.5 66.6 65.3 64.9 67.9 72.3 68.9 73.8"),
    ({"method":"HQQ","effective_bits":"3","group_size":"64"}, "8.49 7.27 6.55 9.11 7.29 6.02 12.14 629.09 59.3 64.3 61.2 58.9 64.8 70.4 61.7 39.0"),
    ({"method":"HQQ","effective_bits":"3","group_size":"128"}, "9.36 7.60 6.75 10.17 7.69 6.48 14.46 620.89 58.4 64.1 61.5 56.8 63.4 69.5 58.2 34.1"),
    ({"method":"EntQuant","effective_bits":"3"}, "7.52 6.86 6.18 7.55 6.76 5.74 9.74 6.76 62.4 65.7 64.4 63.6 66.7 71.1 66.0 72.6"),
    ({"method":"HQQ","effective_bits":"2","group_size":"16"}, "63.73 17.57 14.97 111.20 21.79 32.24 142.94 7.7e3 35.0 52.9 40.4 33.3 37.6 51.3 33.6 30.0"),
    ({"method":"HQQ","effective_bits":"2","group_size":"32"}, "1.4e3 186.58 60.96 1.2e3 214.22 323.93 1.9e3 3.0e4 30.6 32.9 34.0 29.9 30.3 31.9 29.9 29.9"),
    ({"method":"HQQ","effective_bits":"2","group_size":"64"}, "4.9e3 2.5e3 480.61 6.0e3 2.7e3 2.8e3 1.8e4 1.3e4 29.9 29.7 31.7 30.3 30.8 30.4 30.7 29.9"),
    ({"method":"EntQuant","effective_bits":"2.1"}, "9.90 8.16 7.25 10.59 7.95 6.47 17.56 9.92 37.5 56.3 60.4 57.5 63.1 67.9 52.6 68.6"),
    ({"method":"EntQuant","effective_bits":"1.7"}, "17.76 11.19 9.40 27.92 11.14 8.43 135.24 7.9e3 41.1 34.1 54.0 43.7 50.3 60.2 36.8 35.5"),
],
    calibration="Data-free",
    evaluator="LM Eval")

table(7, "Table 4(b)", [
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"LM Eval","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"Base","effective_bits":"16"}, "5.52 3.32 72.8"),
    ({"method":"EntQuant","effective_bits":"3","notes":"Relative change in LM Eval (-1.6%)"}, "5.74 3.62 71.7"),
    ({"method":"GPTQ","effective_bits":"3","group_size":"128","notes":"Relative change in LM Eval (-1.9%)"}, "5.85 3.85 71.5"),
    ({"method":"OmniQuant","effective_bits":"3","group_size":"128","notes":"Relative change in LM Eval (-2.4%)"}, "5.85 3.78 71.1"),
    ({"method":"QuIP#","effective_bits":"3","notes":"Relative change in LM Eval (-0.9%)"}, "5.67 3.56 72.1"),
    ({"method":"EfficientQAT","effective_bits":"3","group_size":"128","notes":"Relative change in LM Eval (-1.5%)"}, "5.71 3.61 71.8"),
    ({"method":"EntQuant","effective_bits":"2.1","notes":"Relative change in LM Eval (-5.8%)"}, "6.47 4.52 68.6"),
    ({"method":"GPTQ","effective_bits":"2","group_size":"128","notes":"Relative change in LM Eval (-52.8%)"}, "– – 34.4"),
    ({"method":"OmniQuant","effective_bits":"2","group_size":"128","notes":"Relative change in LM Eval (-24.6%)"}, "8.52 6.55 54.9"),
    ({"method":"QuIP#","effective_bits":"2","notes":"Relative change in LM Eval (-2.6%)"}, "6.12 4.16 70.9"),
    ({"method":"EfficientQAT","effective_bits":"2","group_size":"128","notes":"Relative change in LM Eval (-5.3%)"}, "6.48 4.61 68.9"),
],
    model="LLaMA-2 70B")

coverage("Table 3 and the quality panel of Table 4(b) are included. Runtime estimates, memory breakdowns, the activation comparison and appendix are omitted.")
