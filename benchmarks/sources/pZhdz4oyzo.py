cols=[dict(c,model="LLaMA-"+size) for size in ["7B","13B","30B","65B"] for c in [
    dict(benchmark="C4",metric="perplexity"),dict(benchmark="generation",metric="latency",unit="s",hardware="A6000",protocol="Generate 128 tokens"),
    dict(benchmark="generation",metric="peak memory",unit="GB",hardware="A6000",protocol="Generate 128 tokens")]]
a,b=['9.55 1.4 2.9 8.22 2.1 5.3 7.31 4.0 12.3 6.70 6.7 24.0', '7.75 1.5 2.9 7.08 2.4 5.4 6.37 4.0 12.5 5.99 7.6 24.5']
c,d=['7.89 13.7 3.0 7.12 24.2 5.6 6.47 61.9 12.9 6.01 117.8 25.1', '7.56 1.7 3.1 6.92 2.5 5.8 6.23 4.4 14.7 5.84 8.8 28.0']
table(9,"Table 3",cols,[(dict(method="Baseline",format="FP16",weight_bits="16"),"7.08 3.2 12.7 6.61 5.6 24.6 5.98 OOM OOM 5.62 OOM OOM"),
    (dict(method="GPTQ",weight_bits="3",effective_bits="3",notes="Ungrouped"),a),
    (dict(method="SqueezeLLM",weight_bits="3",effective_bits="3.02"),b),
    (dict(method="GPTQ",weight_bits="3",group_size="128",effective_bits="3.25",notes="Activation ordering"),c),
    (dict(method="SqueezeLLM",weight_bits="3",effective_bits="3.24",mixed_precision="0.45% sparse"),d)],direction="lower")
coverage("Table 3 on p. 9. Larger quality comparisons in Tables 1–2 and inline results not yet covered for this reporting version.")
