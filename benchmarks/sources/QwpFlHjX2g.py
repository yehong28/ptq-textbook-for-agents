# QwpFlHjX2g  000

table(6, "Table 1", [
    {"model":"Qwen3-8B","benchmark":"C4","metric":"Perplexity increase over BF16","direction":"lower","split":"validation"},
    {"model":"Qwen3-8B","benchmark":"WikiText-2","metric":"Perplexity increase over BF16","direction":"lower"},
    {"model":"Qwen3-8B","benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Mistral-7B","benchmark":"C4","metric":"Perplexity increase over BF16","direction":"lower","split":"validation"},
    {"model":"Mistral-7B","benchmark":"WikiText-2","metric":"Perplexity increase over BF16","direction":"lower"},
    {"model":"Mistral-7B","benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama-3.1-8B","benchmark":"C4","metric":"Perplexity increase over BF16","direction":"lower","split":"validation"},
    {"model":"Llama-3.1-8B","benchmark":"WikiText-2","metric":"Perplexity increase over BF16","direction":"lower"},
    {"model":"Llama-3.1-8B","benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"PACE"}, "0.067 0.041 73.2 0.030 0.018 71.6 0.147 0.095 72.5"),
    ({"method":"SFMP"}, "0.050 0.045 73.2 0.032 0.011 71.5 0.157 0.086 72.7"),
    ({"method":"KronQ"}, "0.069 0.052 73.1 0.031 0.027 71.4 0.159 0.105 72.4"),
    ({"method":"AutoRound"}, "0.147 0.092 72.4 0.115 0.061 71.4 0.500 0.302 71.8"),
    ({"method":"OWQ"}, "0.095 0.077 72.9 0.333 0.215 70.9 0.387 0.426 71.9"),
    ({"method":"SliM-LLM"}, "0.139 0.106 72.1 0.062 0.047 71.5 0.237 0.159 72.0"),
    ({"method":"AutoScheme"}, "0.281 0.190 73.1 0.089 0.052 71.2 0.373 0.221 72.0"),
    ({"method":"MixLLM"}, "0.437 0.263 72.9 0.090 0.055 71.5 0.400 0.260 72.4"),
    ({"method":"MixQuant"}, "0.245 0.185 72.2 0.132 0.060 71.6 0.590 0.349 72.4"),
    ({"method":"AMQ"}, "0.245 0.185 72.2 0.131 0.062 71.5 0.597 0.376 72.5"),
],
    mixed_precision="W4/W8, average W6",
    calibration="C4")

table(9, "Table 2", [
    {"metric":"Time","direction":"lower","unit":"s"},
    {"metric":"Peak GPU memory","direction":"lower","unit":"GB"},
], [
    ({"benchmark":"Model load"}, "4.5±0.7 14.6±0.8"),
    ({"benchmark":"Saliency (32 seq.)"}, "6.4±0.4 53.9±0.8"),
    ({"benchmark":"Candidate scoring"}, "47.2±1.0 40.9±0.8"),
    ({"benchmark":"Exact allocation"}, "0.9±0.9 40.5±0.8"),
    ({"benchmark":"Dense QDQ export"}, "68.5±1.7 40.9±0.7"),
],
    method="PACE",
    model="Six main experiments",
    hardware="A100 80GB",
    notes="Mean ± standard deviation across the six main experiments.")

coverage("Tables 1 and 2 report perplexity changes, zero-shot means and stage costs. W2/W4 experiments are shown as plots and are excluded.")
