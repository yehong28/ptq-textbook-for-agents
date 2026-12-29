# ICLR | XFg3wEzJXQ

table(
    8, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","protocol": "8×"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","protocol": "8×"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","protocol": "13.3×"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","protocol": "13.3×"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","protocol": "40×"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","protocol": "40×"},
    ],
    [
        ({"method": "ASQ (JP, QSO and SW)"}, "9.9 15.5 15.1 20.8 36.2 37.8"),
    ],
    model="Qwen3-8B-Base",
    format="4-bit",
)

coverage("Extracted Table 1 (p. 8). Only the fully enabled row is captured. The remaining checkmarks are separated from their scores in the text, precluding reliable component assignments. Other tables, figures and appendix results remain outside this extraction.")
