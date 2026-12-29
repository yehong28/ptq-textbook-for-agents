# arXiv | 2506.12044

table(
    7, "Table 4",
    [
        {"benchmark": "Dlarge","metric": "Perplexity","direction": "lower","protocol": "3-bit"},
        {"benchmark": "Dlarge","metric": "Perplexity","direction": "lower","protocol": "Patch hdown"},
        {"benchmark": "Dlarge","metric": "Perplexity","direction": "lower","protocol": "Patch hgate"},
        {"benchmark": "Dlarge","metric": "Perplexity","direction": "lower","protocol": "Patch hup"},
        {"benchmark": "Dlarge","metric": "Perplexity","direction": "lower","protocol": "Patch hattn"},
    ],
    [
        ({"method": "Full precision","weight_bits": "16","model": "Qwen2.5-7B","protocol": "16-bit"}, "9.42 - - - -"),
        ({"method": "AWQ3","weight_bits": "3","model": "Qwen2.5-7B"}, "12.26 9.73 10.20 12.64 11.12"),
        ({"method": "NF3","weight_bits": "3","model": "Qwen2.5-7B"}, "12.53 9.66 10.61 12.97 11.35"),
        ({"method": "Full precision","weight_bits": "16","model": "Llama3-8B","protocol": "16-bit"}, "5.62 - - - -"),
        ({"method": "AWQ3","weight_bits": "3","model": "Llama3-8B"}, "10.68 5.95 6.42 9.97 9.27"),
        ({"method": "NF3","weight_bits": "3","model": "Llama3-8B"}, "11.02 5.92 6.43 10.48 9.49"),
        ({"method": "Full precision","weight_bits": "16","model": "Mistral-12B","protocol": "16-bit"}, "5.60 - - - -"),
        ({"method": "AWQ3","weight_bits": "3","model": "Mistral-12B"}, "8.67 6.05 6.13 12.49 7.61"),
        ({"method": "NF3","weight_bits": "3","model": "Mistral-12B"}, "10.14 5.92 7.12 13.75 8.71"),
        ({"method": "Full precision","weight_bits": "16","model": "Llama3-70B","protocol": "16-bit"}, "2.66 - - - -"),
        ({"method": "AWQ3","weight_bits": "3","model": "Llama3-70B"}, "5.25 2.73 2.94 3.24 4.73"),
    ],

)

coverage("Extracted Table 4 (p. 7). The table reports Dlarge perplexity for each model before and after replacing activations with those from the 16-bit model. The shared 16-bit reference appears once. Parenthetical changes and intermediate diagnostics are excluded. Other tables, figures and appendix results remain outside this extraction.")
