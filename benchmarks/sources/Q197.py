# Q197  WaterSIC: Information-Theoretically (Near) Optimal Linear Layer Quantization

table(9, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","protocol":"CTX=2048"},
], [
    ({"method":"Unquantized","notes":"Table caption"}, "9.76"),
    ({"method":"WaterSIC","effective_bits":"1.00"}, "82.44"),
    ({"method":"WaterSIC-FT","effective_bits":"1.00"}, "30.47"),
    ({"method":"WaterSIC-FT","effective_bits":"1.50"}, "18.50"),
    ({"method":"WaterSIC","effective_bits":"1.50"}, "30.73"),
    ({"method":"Huffman-GPTQ","effective_bits":"1.52"}, "1000+"),
    ({"method":"Huffman-GPTQ","effective_bits":"1.94"}, "86.80"),
    ({"method":"WaterSIC-FT","effective_bits":"2.00"}, "13.59"),
    ({"method":"WaterSIC","effective_bits":"2.00"}, "16.19"),
    ({"method":"QTIP","effective_bits":"2.02"}, "18.67"),
    ({"method":"WaterSIC-FT","effective_bits":"2.50"}, "11.33"),
    ({"method":"WaterSIC","effective_bits":"2.50"}, "11.83"),
    ({"method":"Huffman-GPTQ","effective_bits":"2.54"}, "17.74"),
    ({"method":"Huffman-GPTQ","effective_bits":"2.97"}, "13.99"),
    ({"method":"WaterSIC-FT","effective_bits":"3.00"}, "10.45"),
    ({"method":"WaterSIC","effective_bits":"3.00"}, "10.57"),
    ({"method":"QTIP","effective_bits":"3.02"}, "11.17"),
    ({"method":"NestQuant (W-only)","effective_bits":"3.18"}, "10.85"),
    ({"method":"WaterSIC-FT","effective_bits":"3.18"}, "10.27"),
    ({"method":"WaterSIC","effective_bits":"3.18"}, "10.35"),
    ({"method":"AWQ (g128)","effective_bits":"3.25"}, "16.74"),
    ({"method":"Huffman-GPTQ","effective_bits":"3.45"}, "11.65"),
    ({"method":"WaterSIC-FT","effective_bits":"3.50"}, "10.08"),
    ({"method":"WaterSIC","effective_bits":"3.50"}, "10.11"),
    ({"method":"NestQuant (W-only)","effective_bits":"3.50"}, "10.38"),
    ({"method":"NestQuant (W-only)","effective_bits":"3.76"}, "10.18"),
    ({"method":"WaterSIC-FT","effective_bits":"3.76"}, "9.98"),
    ({"method":"WaterSIC","effective_bits":"3.76"}, "9.99"),
    ({"method":"NestQuant (W-only)","effective_bits":"3.99"}, "10.06"),
    ({"method":"WaterSIC-FT","effective_bits":"4.00"}, "9.91"),
    ({"method":"WaterSIC","effective_bits":"4.00"}, "9.92"),
    ({"method":"Huffman-GPTQ","effective_bits":"4.01"}, "10.66"),
    ({"method":"QTIP","effective_bits":"4.02"}, "10.12"),
    ({"method":"AWQ (g128)","effective_bits":"4.25"}, "10.84"),
],
    model="Llama3.2-1B")

table(9, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","protocol":"CTX=2048"},
], [
    ({"method":"Unquantized","notes":"Table caption"}, "9.73"),
],
    model="Qwen3-8B")

table(9, "Table 2", [
    {"effective_bits":"2.125"},
    {"effective_bits":"2.625"},
    {"effective_bits":"3.125"},
    {"effective_bits":"3.625"},
    {"effective_bits":"4.125"},
], [
    ({"method":"Huffman-GPTQ"}, "13.97 – 10.34 – 9.81"),
    ({"method":"GPTQ"}, "57.51 – 12.77 – 10.10"),
    ({"method":"Huffman-RTN"}, "593.05 – 10.75 – 9.90"),
    ({"method":"RTN"}, "2×10¹⁰ – 16.30 – 10.30"),
    ({"method":"WaterSIC"}, "11.37 10.44 10.03 9.87 9.79"),
    ({"method":"WaterSIC-FT"}, "10.18 9.85 9.73 9.70 9.67"),
],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    protocol="CTX=2048",
    model="Qwen3-8B",
    notes="RTN uses scientific notation in the first column.")

coverage("Tables 1 and 2 include caption references and all tabulated average bitwidths. Figure points and appendices are excluded.")
