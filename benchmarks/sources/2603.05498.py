# arXiv | 2603.05498

table(
    8, "Table 3",
    [
        {"metric": "Perplexity","direction": "lower"},
        {"metric": "Sink ratio","unit": "%"},
        {"metric": "Spike magnitude"},
    ],
    [
        ({"method": "BASE LEARNING RATE","protocol": "7.5 × 10−5"}, "11.8 18.6% 1447"),
        ({"method": "BASE LEARNING RATE","protocol": "1.5 × 10−4"}, "10.7 31.8% 2251"),
        ({"method": "BASE LEARNING RATE","protocol": "3.0 × 10−4"}, "10.1 46.0% 3818"),
        ({"method": "BASE LEARNING RATE","protocol": "6.0 × 10−4"}, "10.0 51.5% 3773"),
        ({"method": "BASE LEARNING RATE","protocol": "1.2 × 10−3"}, "10.2 39.2% 2723"),
        ({"method": "MINIMAL LEARNING RATE","protocol": "3 × 10−5"}, "10.1 46.0% 3818"),
        ({"method": "MINIMAL LEARNING RATE","protocol": "3 × 10−4"}, "10.7 56.8% 2870"),
        ({"method": "WEIGHT DECAY","protocol": "0.0"}, "10.4 33.8% 12275"),
        ({"method": "WEIGHT DECAY","protocol": "0.1"}, "10.1 46.0% 3818"),
        ({"method": "ADAMW β2","protocol": "0.9"}, "10.1 49.0% 2832"),
        ({"method": "ADAMW β2","protocol": "0.95"}, "10.1 46.0% 3818"),
        ({"method": "ADAMW β2","protocol": "0.999"}, "10.7 20.9% 1855"),
        ({"method": "TRAINING TOKENS","protocol": "100B"}, "10.1 46.0% 3818"),
        ({"method": "TRAINING TOKENS","protocol": "200B"}, "9.5 63.3% 1848"),
    ],
    model="Llama-style 7B",
    benchmark="C4",
    training="DCLM",
)

table(
    8, "Table 4",
    [
        {"metric": "Perplexity","direction": "lower"},
        {"metric": "Sink ratio","unit": "%"},
        {"metric": "Spike magnitude"},
    ],
    [
        ({"method": "FEED-FORWARD BLOCK","protocol": "GELU"}, "10.1 69.3% 3369"),
        ({"method": "FEED-FORWARD BLOCK","protocol": "LINEAR"}, "12.5 58.9% 688"),
        ({"method": "FEED-FORWARD BLOCK","protocol": "ATTENTION"}, "10.8 73.9% 637"),
        ({"method": "FEED-FORWARD BLOCK","protocol": "SWIGLU"}, "10.1 46.0% 3818"),
    ],
    model="Llama-style 7B",
    benchmark="C4",
    training="DCLM",
)

table(
    9, "Table 5",
    [
        {"metric": "Perplexity","direction": "lower"},
        {"metric": "Sink ratio","unit": "%"},
        {"metric": "Spike magnitude"},
    ],
    [
        ({"method": "NORMALIZATION","protocol": "SANDWICH"}, "9.8 44.7% 520"),
        ({"method": "NORMALIZATION","protocol": "SANDWICH (QK)"}, "10.0 42.0% 92"),
        ({"method": "NORMALIZATION","protocol": "DYNAMICTANH"}, "10.0 61.0% 153"),
        ({"method": "NORMALIZATION","protocol": "PRE-NORM"}, "10.1 46.0% 3818"),
    ],
    model="Llama-style 7B",
    benchmark="C4",
    training="DCLM",
)

table(
    10, "Table 6",
    [
        {"metric": "Perplexity","direction": "lower"},
        {"metric": "Sink ratio","unit": "%"},
        {"metric": "Spike magnitude"},
    ],
    [
        ({"method": "NUMBER OF HEADS","protocol": "8"}, "10.4 37.1% 1253"),
        ({"method": "NUMBER OF HEADS","protocol": "16"}, "10.3 41.7% 1936"),
        ({"method": "NUMBER OF HEADS","protocol": "32"}, "10.1 46.0% 3818"),
        ({"method": "HEAD DIMENSION","protocol": "8"}, "11.3 4.1% 291"),
        ({"method": "HEAD DIMENSION","protocol": "16"}, "10.8 9.8% 315"),
        ({"method": "HEAD DIMENSION","protocol": "32"}, "10.5 27.9% 829"),
        ({"method": "HEAD DIMENSION","protocol": "64"}, "10.3 37.7% 2112"),
        ({"method": "HEAD DIMENSION","protocol": "128"}, "10.1 46.0% 3818"),
        ({"method": "HEAD DIM / NUMBER OF HEADS","protocol": "8/512"}, "10.7 11.0% 1205"),
        ({"method": "HEAD DIM / NUMBER OF HEADS","protocol": "16/256"}, "10.4 30.8% 1750"),
        ({"method": "HEAD DIM / NUMBER OF HEADS","protocol": "32/128"}, "10.3 41.1% 1916"),
        ({"method": "HEAD DIM / NUMBER OF HEADS","protocol": "64/64"}, "10.2 44.1% 2523"),
        ({"method": "HEAD DIM / NUMBER OF HEADS","protocol": "128/32"}, "10.1 46.0% 3818"),
        ({"method": "HEAD DIM / NUMBER OF HEADS","protocol": "256/16"}, "10.1 52.1% 3429"),
    ],
    model="Llama-style 7B",
    benchmark="C4",
    training="DCLM",
)

table(
    10, "Table 7",
    [
        {"metric": "Perplexity","direction": "lower"},
        {"metric": "Sink ratio","unit": "%"},
        {"metric": "Spike magnitude"},
    ],
    [
        ({"method": "CONDITIONAL GATING","protocol": "CHANNEL"}, "10.0 4.5% 202"),
        ({"method": "CONDITIONAL GATING","protocol": "HEAD"}, "10.1 6.4% 186"),
        ({"method": "CONDITIONAL GATING","protocol": "SINGLE"}, "10.2 31.2% 316"),
        ({"method": "UNCONDITIONAL GATING","protocol": "CHANNEL"}, "10.1 42.2% 1922"),
        ({"method": "UNCONDITIONAL GATING","protocol": "HEAD"}, "10.1 41.3% 1884"),
        ({"method": "UNCONDITIONAL GATING","protocol": "SINGLE"}, "10.2 44.3% 1797"),
        ({"method": "CONDITIONAL ON STATIC SIGNAL","protocol": "POSITIONAL"}, "10.1 41.1% 1755"),
        ({"method": "CONDITIONAL ON STATIC SIGNAL","protocol": "TOKEN EMBEDDING"}, "10.0 31.1% 1966"),
    ],
    model="Llama-style 7B",
    benchmark="C4",
    training="DCLM",
)

table(
    10, "Table 8",
    [
        {"metric": "Perplexity","direction": "lower"},
        {"metric": "Sink ratio","unit": "%"},
        {"metric": "Spike magnitude"},
    ],
    [
        ({"method": "CONTEXT LENGTH (MIN/MAX)","protocol": "1/256"}, "12.4 42.1% 5411"),
        ({"method": "CONTEXT LENGTH (MIN/MAX)","protocol": "1/1024"}, "10.6 46.3% 4442"),
        ({"method": "CONTEXT LENGTH (MIN/MAX)","protocol": "1/4096"}, "10.1 46.0% 3818"),
        ({"method": "CONTEXT LENGTH (MIN/MAX)","protocol": "1024/4096"}, "10.1 13.0% 38470"),
        ({"method": "CONTEXT LENGTH (MIN/MAX)","protocol": "1024/5120"}, "10.1 8.0% 42365"),
        ({"method": "CONTEXT LENGTH (MIN/MAX)","protocol": "2048/4096"}, "10.6 1.2% 7193"),
        ({"method": "CONTEXT LENGTH (MIN/MAX)","protocol": "2048/6144"}, "10.0 5.8% 30634"),
    ],
    model="Llama-style 7B",
    benchmark="C4",
    training="DCLM",
)

coverage("Extracted Table 3 (p. 8), Table 4 (p. 8), Table 5 (p. 9), Table 6 (p. 10), Table 7 (p. 10), Table 8 (p. 10). The paper studies optimization and architecture. Pages 8–10 report C4 perplexity, sink ratio and maximum activation magnitude for each intervention. Block indices and token counts are outside this extraction. Other tables, figures and appendix results remain outside this extraction.")
