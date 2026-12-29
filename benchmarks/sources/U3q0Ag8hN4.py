# ICLR | U3q0Ag8hN4

table(
    8, "Table 3",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "WikiText2","metric": "KL divergence","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "KL divergence","direction": "lower"},
    ],
    [
        ({"method": "fp16","format": "Body 2 bits, head 16 bits"}, "26.81 0.497 38.54 0.511"),
        ({"method": "WS","format": "Body 2 bits, head 2 bits"}, "31.53 0.671 47.14 0.732"),
        ({"method": "SW (ours)","format": "Body 2 bits, head 2 bits"}, "27.80 0.536 42.39 0.607"),
        ({"method": "WS","format": "Body 2 bits, head 3 bits"}, "27.60 0.533 40.75 0.570"),
        ({"method": "SW (ours)","format": "Body 2 bits, head 3 bits"}, "27.03 0.506 39.49 0.536"),
        ({"method": "WS","format": "Body 2 bits, head 4 bits"}, "27.16 0.510 39.03 0.524"),
        ({"method": "SW (ours)","format": "Body 2 bits, head 4 bits"}, "26.89 0.501 38.99 0.521"),
        ({"method": "fp16","format": "Body 4 bits, head 16 bits"}, "16.53 0.028 24.54 0.028"),
        ({"method": "WS","format": "Body 4 bits, head 2 bits"}, "18.14 0.138 28.11 0.178"),
        ({"method": "SW (ours)","format": "Body 4 bits, head 2 bits"}, "17.01 0.056 26.60 0.106"),
        ({"method": "WS","format": "Body 4 bits, head 3 bits"}, "16.83 0.052 25.26 0.063"),
        ({"method": "SW (ours)","format": "Body 4 bits, head 3 bits"}, "16.64 0.034 25.12 0.052"),
        ({"method": "WS","format": "Body 4 bits, head 4 bits"}, "16.65 0.036 24.70 0.037"),
        ({"method": "SW (ours)","format": "Body 4 bits, head 4 bits"}, "16.58 0.030 24.77 0.035"),
    ],
    model="Llama-3.2-1B-Instruct",
)

coverage("Extracted Table 3 (p. 8). WS denotes WaterSIC without fine-tuning. Relative changes, sizes and the head-only and downstream evaluations are omitted. Other tables, figures and appendix results remain outside this extraction.")
