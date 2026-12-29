# Q348 | Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time

table(
    9, "Table 3",
    [
        {"protocol": "[256 - 512]"},
        {"protocol": "[512- 1024]"},
        {"protocol": "[1024- 2048]"},
    ],
    [
        ({"method": "OPT-13B"}, "8.7968 9.1017 9.3005"),
        ({"method": "OPT-13B + Local Window"}, "81.8297 29.3823 15.5883"),
        ({"method": "OPT-13B + SCISSORHANDS"}, "8.7972 9.1011 9.3009"),
    ],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    model="OPT-13B",
)

table(
    9, "Table 4",
    [
        {"method": "Original"},
        {"method": "SCISSORHANDS"},
        {"method": "SCISSORHANDS+ 4-bit"},
    ],
    [
        ({"model": "OPT-6B"}, "0.702 0.706 0.704"),
        ({"model": "OPT-13B"}, "0.720 0.720 0.720"),
    ],
    benchmark="Hellaswag",
    metric="Accuracy",
    direction="higher",
)

coverage("Extracted Table 3 (p. 9), Table 4 (p. 9). Captures sequence length and four-bit comparisons. Memory estimates and curves are omitted. Other tables, figures and appendix results remain outside this extraction.")
