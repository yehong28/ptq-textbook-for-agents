# arXiv | 2508.04257

table(
    9, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA2-7B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA2-13B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA3-8B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA3.1-8B-Instruct"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA2-7B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA2-13B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA3-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA3.1-8B-Instruct"},
    ],
    [
        ({"method": "16-bit","kv_bits": "16"}, "5.12 4.57 5.75 6.75 6.63 6.05 7.37 8.03"),
        ({"method": "KVQuant","effective_bits": "2-2.02"}, "7.46 16.26 7.31 9.75 9.46 26.29 8.53 10.43"),
        ({"method": "KVQuant + KVSink-5","effective_bits": "2-2.02"}, "6.52 5.10 6.77 8.83 7.93 6.47 7.74 9.57"),
        ({"method": "KVQuant-0.1%","effective_bits": "2.04-2.06"}, "5.73 5.00 6.84 8.80 7.11 6.39 8.06 9.25"),
        ({"method": "KVQuant-0.1% + KVSink-5","effective_bits": "2.04-2.06"}, "5.60 4.85 6.56 8.25 7.10 6.28 7.87 8.80"),
        ({"method": "KVQuant-0.5%","effective_bits": "2.16-2.19"}, "5.62 4.86 6.51 7.91 7.11 6.24 7.87 8.71"),
        ({"method": "KVQuant-0.5% + KVSink-5","effective_bits": "2.16-2.19"}, "5.54 4.76 6.34 7.69 6.95 6.22 7.81 8.65"),
        ({"method": "KVQuant-1%","effective_bits": "2.32-2.35"}, "5.53 4.80 6.37 7.58 6.94 6.23 7.82 8.53"),
        ({"method": "KVQuant-1% + KVSink-5","effective_bits": "2.32-2.35"}, "5.44 4.71 6.22 7.47 6.81 6.19 7.78 8.50"),
    ],

)

coverage("Extracted Table 2 (p. 9). KV average bit ranges apply to the base method and its five-sink-token variant. The scaled quantization error diagnostics in Table 1 and token-count curves are omitted. Other tables, figures and appendix results remain outside this extraction.")
