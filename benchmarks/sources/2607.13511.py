# ExTernD
table(4,"Table 1",[dict(protocol=p) for p in ["µ=2","µ=2.5","µ=2.5 + 10 sweeps"]],[
    (dict(split="up proj L30 (12288×1536)"), "96.18 98.32 98.75"),
    (dict(split="down proj L23 (1536×12288)"), "95.81 98.10 98.59"),
    (dict(split="down proj L10 (1536×6144)"), "97.52 99.00 99.19"),
    (dict(split="q proj L7 (2048×1536)"), "99.49 99.85 99.87"),
    (dict(split="k proj L6 (256×1536)"), "97.02 98.73 99.00"),
],model="Gemma-4-E2B",method="ExTernD",benchmark="Matrix decomposition",metric="Energy preserved",unit="%",direction="higher",notes="τ = 0.7")
table(5,"Table 3",[dict(metric="perplexity"),dict(metric="∆ vs bf16",unit="%")],[
    (dict(method="bf16",effective_bits="16"), "9.782 n/a"),
    (dict(method="Q5 K M (tuned mix)",effective_bits="∼5.7"), "9.882 +1.0"),
    (dict(method="Q4 K M (tuned mix)",effective_bits="∼4.9"), "9.930 +1.5"),
    (dict(method="Q5 K pure + imatrix",effective_bits="5.51"), "9.948 +1.7"),
    (dict(method="Q4 K pure + imatrix",effective_bits="4.51"), "10.015 +2.4"),
    (dict(method="ternary decomposition, µ=3",effective_bits="∼5.7"), "10.099 +3.2"),
],model="Qwen3.5-4B", benchmark="WikiText-2",hardware="AMD MI50 32 GB",evaluator="llama-perplexity",protocol="580 chunks, same imatrix for calibrated rows",direction="lower")
table(7,"Table 5",[dict(method="PTQTP", protocol="K=4"),dict(method="ExTernD",protocol="τ=1.0"),
                     dict(method="ExTernD",protocol="τ=0.7")],[
    (dict(split="‘L30.up proj‘"), "99.85 99.85 99.81"),
    (dict(split="‘L4.up proj‘"), "99.85 99.84 99.80"),
    (dict(split="‘L10.down proj‘"), "99.85 99.86 99.82"),
    (dict(split="‘L23.down proj‘"), "99.85 99.85 99.81"),
    (dict(split="‘L7.v proj‘"), "99.85 99.85 99.81"),
    (dict(split="‘L31.o proj‘"), "99.83 99.83 99.78"),
    (dict(split="Mean Energy"), "99.85 99.84 99.80"),
],model="Qwen3.5-4B",benchmark="Matrix decomposition",metric="Weighted energy preserved",effective_bits="6.68",unit="%",direction="higher")
coverage("Tables 1, 3 and 5. Table 3 is the full-model evaluation. Matrix energy is a separate diagnostic. Other matrix studies excluded.")
