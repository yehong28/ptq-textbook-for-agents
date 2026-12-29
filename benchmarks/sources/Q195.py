# Q195  WinQ: Accelerating Quantization-Aware Training of Language Models Around Saddle Points

table(7, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"LLaMA-1B","method":"FP Model"}, "9.6 58.5"),
    ({"model":"LLaMA-3B","method":"FP Model"}, "7.7 65.2"),
])

table(7, "Table 1", [
    {"weight_bits":"1","activation_bits":"16","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"1","activation_bits":"16","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"weight_bits":"1.58","activation_bits":"16","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"1.58","activation_bits":"16","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"weight_bits":"2","activation_bits":"16","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"2","activation_bits":"16","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"weight_bits":"3","activation_bits":"16","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"3","activation_bits":"16","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"weight_bits":"4","activation_bits":"16","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"weight_bits":"4","activation_bits":"16","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"RTN (PTQ)"}, "4.2e8 33.7 1.8e6 36.2 1.5e6 38.5 30.9 38.8 13.9 52.4"),
    ({"method":"GPTQ (PTQ)"}, "3.3e8 32.7 4.6e4 32.8 3.3e2 36.8 68.6 41.1 13.4 52.8"),
    ({"method":"AWQ (PTQ)"}, "- - - - 2.0e5 36.4 1.5e2 42.0 12.2 56.4"),
    ({"method":"SpinQuant (PTQ)"}, "2.4e8 33.7 2.2e3 32.6 46.7 38.3 12.6 51.9 10.3 56.5"),
    ({"method":"ParetoQ"}, "16.9 51.9 14.0 54.7 12.5 56.7 10.9 57.2 10.3 58.7"),
    ({"method":"WINQ"}, "15.3 52.6 12.9 55.6 11.9 56.6 10.9 57.8 10.2 58.6"),
],
    model="LLaMA-1B")

table(7, "Table 1", [
    {"model":"LLaMA-1B","weight_bits":"1","activation_bits":"8","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-1B","weight_bits":"1","activation_bits":"8","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-1B","weight_bits":"1.58","activation_bits":"8","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-1B","weight_bits":"1.58","activation_bits":"8","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-1B","weight_bits":"2","activation_bits":"8","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-1B","weight_bits":"2","activation_bits":"8","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3B","weight_bits":"1","activation_bits":"8","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3B","weight_bits":"1","activation_bits":"8","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3B","weight_bits":"1.58","activation_bits":"8","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3B","weight_bits":"1.58","activation_bits":"8","benchmark":"Eight QA datasets","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"RTN (PTQ)"}, "4.7e8 33.7 1.8e6 36.2 1.5e6 36.1 7.3e7 33.7 7.9e5 33.2"),
    ({"method":"GPTQ (PTQ)"}, "3.8e8 31.7 7.5e4 32.7 3.8e4 32.7 5.9e7 32.8 2.7e5 33.1"),
    ({"method":"SpinQuant (PTQ)"}, "3.4e8 32.8 5.8e3 32.7 3.8e2 34.9 4.5e7 32.8 3.1e3 33.3"),
    ({"method":"ParetoQ"}, "23.3 48.2 18.2 51.9 16.9 52.2 15.7 54.0 13.1 55.9"),
    ({"method":"WINQ"}, "21.9 49.0 16.9 52.5 16.3 53.0 14.8 55.2 12.2 58.6"),
])

coverage("Table 1 includes all precision panels, deduplicating repeated floating-point reference scores. Other experiments and the appendix are omitted.")
