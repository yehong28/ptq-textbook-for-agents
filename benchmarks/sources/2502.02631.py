# arXiv | 2502.02631

table(
    9, "Table 1",
    [
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "HellaS","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WinoG","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "FP","effective_bits": "16"}, "81.0 57.7 81.0 79.5 73.9 74.6 6.15"),
        ({"method": "RTN","effective_bits": "2","group_size": "channel"}, "27.2 25.1 49.7 26.1 50.5 35.7 1.2e6"),
        ({"method": "GPTQ","effective_bits": "2","group_size": "channel"}, "27.4 24.6 51.0 25.9 50.6 35.9 1.6e2"),
        ({"method": "OmniQ","effective_bits": "2","group_size": "channel"}, "27.3 22.8 49.5 25.3 49.4 34.8 -"),
        ({"method": "SpinQuant","effective_bits": "2","group_size": "channel"}, "32.4 21.8 53.4 31.9 50.9 38.1 31.2"),
        ({"method": "AWQ","effective_bits": "2","group_size": "channel"}, "26.0 27.1 51.4 26.1 49.8 36.1 -"),
        ({"method": "QuIP","effective_bits": "2","group_size": "channel"}, "- - - - - - 85.1"),
        ({"method": "AQLM","effective_bits": "2.27","group_size": "1x16"}, "75.5 51.8 78.8 75.3 69.8 70.2 -"),
        ({"method": "DB-LLM","effective_bits": "2.12","group_size": "128"}, "- - - - - - 13.6"),
        ({"method": "PB-LLM","effective_bits": "2.12","group_size": "128"}, "- - - - - - 24.7"),
        ({"method": "LLM-QAT","effective_bits": "2","group_size": "channel"}, "54.8 35.9 68.0 58.0 54.7 54.3 29.5"),
        ({"method": "EfficientQAT","effective_bits": "2.12","group_size": "128"}, "69.3 46.8 76.4 69.0 66.3 65.5 9.6"),
        ({"method": "ParetoQ","effective_bits": "2","group_size": "channel"}, "78.5 54.5 79.2 73.8 70.0 71.2 8.0"),
        ({"method": "PB-LLM","effective_bits": "1.7","group_size": "128"}, "- - - - - - 41.8"),
        ({"method": "1-bit era","effective_bits": "1.58","group_size": "channel"}, "72.8 45.4 81.0 70.6 58 65.6 11.7"),
        ({"method": "TernaryLLM","effective_bits": "1.58","group_size": "channel"}, "- - - - - - 11.2"),
        ({"method": "ParetoQ","effective_bits": "1.58","group_size": "channel"}, "76.3 51.4 77.7 71.9 67.7 69.0 8.6"),
        ({"method": "BiLLM","effective_bits": "1.06","group_size": "128"}, "33.2 25.6 54.6 32.7 50.5 39.3 38.5"),
        ({"method": "ARB-LLM","effective_bits": "1.06","group_size": "channel"}, "- - - - - - 27.4"),
        ({"method": "ParetoQ","effective_bits": "1","group_size": "channel"}, "75.5 51.9 76.6 69.4 65.6 67.8 9.5"),
    ],
    model="LLaMA-3 8B",
)

coverage("Extracted Table 1 (p. 9). The #Bits column includes fractional precision and group overhead. Dashes denote unreported results. DB-LLM, PB-LLM, QuIP, TernaryLLM and ARB-LLM are comparisons quoted by the authors. Other tables, figures and appendix results remain outside this extraction.")
