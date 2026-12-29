# ICLR | gRbFEs5deR

table(
    6, "Table 1",
    [
        {"benchmark": "ARC-Challenge","metric": "Answer-length-normalized accuracy","direction": "higher"},
        {"benchmark": "ARC-Easy","metric": "Answer-length-normalized accuracy","direction": "higher"},
        {"benchmark": "HellaSwag","metric": "Answer-length-normalized accuracy","direction": "higher"},
        {"benchmark": "Lambada","metric": "Answer-length-normalized accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Answer-length-normalized accuracy","direction": "higher"},
        {"benchmark": "WinoGrad","metric": "Answer-length-normalized accuracy","direction": "higher"},
        {"benchmark": "Avg.","metric": "Answer-length-normalized accuracy","direction": "higher"},
        {"benchmark": "Lambada","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wikitext","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Avg.","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "GPT++"}, "36.86 66.20 53.96 45.24 72.03 56.67 55.16 14.67 20.65 17.66"),
        ({"method": "nGPT"}, "34.90 63.72 52.74 43.47 71.00 55.56 53.57 16.43 20.64 18.54"),
        ({"method": "noLN-FWN"}, "36.69 65.95 54.50 44.79 72.47 56.20 55.10 14.86 19.99 17.42"),
        ({"method": "noNorm"}, "36.60 65.99 54.25 45.16 71.60 58.17 55.30 14.79 20.23 17.51"),
    ],
    model="600M",
    training="100B tokens",
    evaluator="lm-eval-harness",
)

coverage("Extracted Table 1 (p. 6). The two average columns refer to distinct metric families. Block-diffusion and loss ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
