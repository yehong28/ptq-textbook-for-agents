# ICLR | gpqH98THyv

table(
    9, "Table 2",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Non-reas.","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Reas.","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Six-benchmark mean","metric": "Accuracy relative to BF16","unit": "%","direction": "higher"},
    ],
    [
        ({"model": "Qwen3.5 4B","method": "BF16","effective_bits": "16.00"}, "9.59 13.74 63.8 81.4 100"),
        ({"model": "Qwen3.5 4B","method": "Q3 K M","effective_bits": "4.36"}, "9.90 14.37 62.0 77.9 96.1"),
        ({"model": "Qwen3.5 4B","method": "Ours","effective_bits": "4.37","protocol": "Within Q3 K M storage and decode budgets"}, "10.28 14.59 63.6 77.7 96.5"),
        ({"model": "Qwen3.5 4B","method": "Q4 K M","effective_bits": "5.21"}, "9.77 13.91 63.1 79.4 97.8"),
        ({"model": "Qwen3.5 4B","method": "Ours","effective_bits": "5.22","protocol": "Within Q4 K M storage and decode budgets"}, "9.76 13.98 63.0 81.0 99.3"),
        ({"model": "Llama 3.1 8B","method": "BF16","effective_bits": "16.00"}, "7.22 11.39 67.5 60.1 100"),
        ({"model": "Llama 3.1 8B","method": "Q3 K M","effective_bits": "4.00"}, "7.69 12.28 66.3 56.9 95.8"),
        ({"model": "Llama 3.1 8B","method": "Ours","effective_bits": "4.00","protocol": "Within Q3 K M storage and decode budgets"}, "8.01 12.78 65.7 55.8 94.2"),
        ({"model": "Llama 3.1 8B","method": "Q4 K M","effective_bits": "4.90"}, "7.37 11.69 66.8 59.7 99.2"),
        ({"model": "Llama 3.1 8B","method": "Ours","effective_bits": "4.90","protocol": "Within Q4 K M storage and decode budgets"}, "7.35 11.68 67.4 59.4 99.1"),
        ({"model": "Qwen3.5 35B A3B","method": "BF16","effective_bits": "16.00"}, "6.59 10.68 72.4 89.5 100"),
        ({"model": "Qwen3.5 35B A3B","method": "Q3 K M","effective_bits": "3.74"}, "6.74 10.92 71.2 89.1 99.2"),
        ({"model": "Qwen3.5 35B A3B","method": "Ours","effective_bits": "3.74","protocol": "Within Q3 K M storage and decode budgets"}, "6.77 11.05 71.1 88.5 98.7"),
        ({"model": "Qwen3.5 35B A3B","method": "Q4 K M","effective_bits": "5.08"}, "6.60 10.71 71.9 89.4 99.7"),
        ({"model": "Qwen3.5 35B A3B","method": "Ours","effective_bits": "5.08","protocol": "Within Q4 K M storage and decode budgets"}, "6.59 10.71 72.0 90.1 100.3"),
    ],
    notes="Accuracy aggregates use GSM8K flexible extract as described in the caption.",
)

coverage("Extracted Table 2 (p. 9). Perplexity and reported accuracy aggregates are paired with bits per weight. Deployment timing and memory costs are omitted. Other tables, figures and appendix results remain outside this extraction.")
