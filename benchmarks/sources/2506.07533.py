# arXiv | 2506.07533

table(
    6, "Table 1",
    [
        {"model": "LLama-7B"},
        {"model": "LLama-13B"},
        {"model": "LLama2-7B"},
        {"model": "LLama2-13B"},
        {"model": "Mistral-7B"},
    ],
    [
        ({"method": "FP16","effective_bits": "16"}, "5.68 5.09 5.11 4.57 5.07"),
        ({"method": "INT4","effective_bits": "4.00"}, "7.40 6.82 7.31 6.59 5.91"),
        ({"method": "INT4-gs128","effective_bits": "4.16","group_size": "128"}, "7.16 6.67 6.87 6.20 5.76"),
        ({"method": "NF4","effective_bits": "4.00"}, "7.27 6.74 7.09 6.45 5.85"),
        ({"method": "NF4-gs128","effective_bits": "4.16","group_size": "128"}, "7.16 6.66 6.86 6.20 5.77"),
        ({"method": "KVQuant-4b","effective_bits": "4.00"}, "7.13 6.65 6.70 6.11 5.75"),
        ({"method": "KVQuant-4b-1%","effective_bits": "4.32"}, "7.09 6.62 6.65 6.06 5.72"),
        ({"method": "CQ-2c8b","effective_bits": "4.00"}, "7.11 6.64 6.67 6.09 5.74"),
        ({"method": "Atom-4b-gs128","effective_bits": "4.00","group_size": "128"}, "6.16 5.46 5.98 5.26 5.67"),
        ({"method": "QoQ-4b","effective_bits": "4.00"}, "5.93 5.28 5.88 5.32 5.62"),
        ({"method": "QoQ-4b-gs128","effective_bits": "4.00","group_size": "128"}, "5.89 5.25 5.89 5.24 5.66"),
        ({"method": "AWQ","effective_bits": "4.00"}, "6.33 5.59 6.51 5.43 6.24"),
        ({"method": "AWQ-gs128","effective_bits": "4.00","group_size": "128"}, "5.93 5.36 5.92 5.27 5.66"),
        ({"method": "MiKV","effective_bits": "5.50"}, "6.25 5.58 5.89 5.33 5.78"),
        ({"method": "MoQAE-λ0.5","effective_bits": "4.13"}, "5.76 5.15 5.22 4.65 5.14"),
        ({"method": "INT2","effective_bits": "2.00"}, "10892 100870 4708 4220 477"),
        ({"method": "INT2-gs128","effective_bits": "2.14","group_size": "128"}, "43.49 56.25 113.49 97.04 50.73"),
        ({"method": "NF2","effective_bits": "2.00"}, "2850.1 4680.3 13081.2 4175.6 1102.3"),
        ({"method": "NF2-gs128","effective_bits": "2.14","group_size": "128"}, "248.32 118.18 420.05 499.82 191.73"),
        ({"method": "KVQuant-2b","effective_bits": "2.00"}, "10.28 9.05 15.16 43.77 8.40"),
        ({"method": "KVQuant-2b-1%","effective_bits": "2.32"}, "7.38 6.83 7.06 6.38 6.08"),
        ({"method": "CQ-4c8b","effective_bits": "2.00"}, "7.52 6.96 7.23 6.52 6.17"),
        ({"method": "Atom-2b-gs128","effective_bits": "2.00","group_size": "128"}, "37.37 41.77 - - -"),
        ({"method": "MoQAE-λ0.3","effective_bits": "3.50"}, "8.17 6.44 6.26 7.03 6.03"),
    ],
    benchmark="Wikitext2",
    metric="Perplexity",
    direction="lower",
    protocol="KV cache quantization",
)

coverage("Extracted Table 1 (p. 6). AvB denotes the average bit-width. The authors attribute most comparisons to CQ. The LongBench panel lacks an unambiguous model label, and latency and router ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
