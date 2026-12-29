# Q1u25ahSuy  Published as a conference paper at ICLR 2024

table(8, "Table 1", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PTB","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"Uncompressed","model":"Falcon 7B","effective_bits":"16.00"}, "6.59 9.50 9.90"),
    ({"method":"SpQR","model":"Falcon 7B","effective_bits":"4.44"}, "6.64 9.58 9.97"),
    ({"method":"RTN","model":"Falcon 7B","effective_bits":"4","weight_bits":"4"}, "8.73 12.56 13.76"),
    ({"method":"GPTQ","model":"Falcon 7B","effective_bits":"4","weight_bits":"4"}, "6.91 9.93 10.33"),
    ({"method":"SpQR","model":"Falcon 7B","effective_bits":"3.92","weight_bits":"3"}, "6.74 9.70 19.114"),
    ({"method":"Uncompressed","model":"Falcon 40B","effective_bits":"16.00"}, "5.23 7.76 7.83"),
    ({"method":"SpQR","model":"Falcon 40B","effective_bits":"4.46"}, "5.26 7.79 7.86"),
    ({"method":"RTN","model":"Falcon 40B","effective_bits":"4","weight_bits":"4"}, "6.52 9.76 10.63"),
    ({"method":"GPTQ","model":"Falcon 40B","effective_bits":"4","weight_bits":"4"}, "5.36 7.95 8.01"),
    ({"method":"SpQR","model":"Falcon 40B","effective_bits":"3.90","weight_bits":"3"}, "5.29 7.85 7.91"),
    ({"method":"Uncompressed","model":"LLaMA 7B","effective_bits":"16.00"}, "5.68 7.08 8.80"),
    ({"method":"SpQR","model":"LLaMA 7B","effective_bits":"4.63"}, "5.73 7.13 8.88"),
    ({"method":"RTN","model":"LLaMA 7B","effective_bits":"4","weight_bits":"4"}, "6.43 7.93 10.30"),
    ({"method":"GPTQ","model":"LLaMA 7B","effective_bits":"4","weight_bits":"4"}, "6.13 7.43 9.27"),
    ({"method":"SpQR","model":"LLaMA 7B","effective_bits":"3.94","weight_bits":"3"}, "5.87 7.28 9.07"),
    ({"method":"Uncompressed","model":"LLaMA 30B","effective_bits":"16.00"}, "4.10 5.98 7.30"),
    ({"method":"SpQR","model":"LLaMA 30B","effective_bits":"4.69"}, "4.14 6.01 7.33"),
    ({"method":"RTN","model":"LLaMA 30B","effective_bits":"4","weight_bits":"4"}, "4.57 6.34 7.75"),
    ({"method":"GPTQ","model":"LLaMA 30B","effective_bits":"4","weight_bits":"4"}, "4.48 6.20 7.54"),
    ({"method":"SpQR","model":"LLaMA 30B","effective_bits":"3.89","weight_bits":"3"}, "4.25 6.08 7.38"),
    ({"method":"Uncompressed","model":"LLaMA 65B","effective_bits":"16.00"}, "3.53 5.62 6.91"),
    ({"method":"SpQR","model":"LLaMA 65B","effective_bits":"4.71"}, "3.57 5.64 6.93"),
    ({"method":"RTN","model":"LLaMA 65B","effective_bits":"4","weight_bits":"4"}, "3.87 5.85 7.17"),
    ({"method":"GPTQ","model":"LLaMA 65B","effective_bits":"4","weight_bits":"4"}, "3.83 5.80 7.07"),
    ({"method":"SpQR","model":"LLaMA 65B","effective_bits":"3.90","weight_bits":"3"}, "3.68 5.70 6.99"),
    ({"method":"Uncompressed","effective_bits":"16.00","model":"Falcon 180B"}, "3.30 6.37 6.65"),
    ({"method":"GPTQ","effective_bits":"4","model":"Falcon 180B"}, "3.66 6.83 6.58"),
    ({"method":"SpQR","effective_bits":"3.83","model":"Falcon 180B"}, "3.43 6.41 6.71"),
])

table(9, "Table 2", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PTB","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"Uncompressed","effective_bits":"16"}, "3.53 5.62 6.91"),
    ({"method":"GPTQ (4 bit)","effective_bits":"4"}, "3.83 5.80 7.07"),
    ({"method":"3-bit statistics","effective_bits":"3.63","group_size":"16"}, "3.74 5.73 7.02"),
    ({"method":"16-bit statistics","effective_bits":"3.67","group_size":"48"}, "3.84 5.83 7.12"),
    ({"method":"Round zero","effective_bits":"3.63"}, "3.75 5.76 7.01"),
    ({"method":"w/o act order","effective_bits":"3.63"}, "3.74 5.76 7.05"),
],
    model="LLaMA-65B")

coverage("Tables 1 and 2 include perplexity and average bits with all reported baselines. The Falcon 7B SpQR PTB cell follows the text extraction literally (19.114). Inference throughput, plots and appendix models are excluded.")
