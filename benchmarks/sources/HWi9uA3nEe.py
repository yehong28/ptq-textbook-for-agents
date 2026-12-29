# HWi9uA3nEe  Under review as a conference paper at ICLR 2027

table(9, "Table 1", [
    {"model":"Qwen2.5-0.5B"},
    {"model":"Qwen2.5-3B"},
    {"model":"Qwen2.5-7B"},
    {"model":"Qwen2.5-14B"},
    {"model":"Qwen2.5-32B"},
    {"model":"Gemma 2B"},
    {"model":"Mistral 7B"},
    {"model":"Llama 8B"},
], [
    ({"method":"DbyD (Had.+35W)","format":"5 bits"}, "17.87 11.32 10.51 9.06 8.79 11.79 7.54 8.63"),
    ({"method":"AnyBCQ","format":"5 bits"}, "24.70 14.96 - 11.96 11.63 25.66 17.48 10.24"),
    ({"method":"AnyPrecLLM","format":"5 bits"}, "22.44 13.77 12.93 11.01 10.70 13.67 8.52 9.68"),
    ({"method":"MatGPTQ","format":"5 bits"}, "23.25 13.62 – 11.07 10.59 22.62 9.18 9.71"),
    ({"method":"DbyD (Had.+35W)","format":"4 bits"}, "19.99 11.93 10.93 9.40 8.98 13.23 7.71 9.38"),
    ({"method":"AnyBCQ","format":"4 bits"}, "25.89 15.36 - 12.15 11.78 25.85 14.28 10.81"),
    ({"method":"AnyPrecLLM","format":"4 bits"}, "24.15 14.26 13.33 11.28 10.89 14.40 8.67 10.28"),
    ({"method":"MatGPTQ","format":"4 bits"}, "26.72 14.22 – 11.47 10.81 23.25 9.95 10.60"),
    ({"method":"DbyD (Had.+35W)","format":"3 bits"}, "27.67 13.96 12.27 10.38 9.49 17.07 8.32 11.53"),
    ({"method":"AnyBCQ","format":"3 bits"}, "30.62 16.86 - 12.98 12.30 27.79 10.49 13.34"),
    ({"method":"AnyPrecLLM","format":"3 bits"}, "34.78 16.71 15.52 12.44 11.64 17.58 9.39 13.14"),
    ({"method":"MatGPTQ","format":"3 bits"}, "80.06 134.12 – 13.23 11.90 52.50 11.95 14.93"),
],
    benchmark="C4",
    metric="Perplexity",
    direction="lower")

coverage("Table 1 includes the 5-, 4- and 3-bit panels. Numerical failures (nan) and nonconvergence (–) are absent scores. Kernel speedups and supplementary evaluations are omitted.")
