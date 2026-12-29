# Q170  Dissecting Quantization Error: A Concentration-Alignment Perspective

table(8, "Table 1", [
    {"model":"Llama 2 7B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 2 7B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama 3 8B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3 8B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Llama 3.2 1B it","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Llama 3.2 1B it","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Ministral 8B it","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Ministral 8B it","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen 3 8B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen 3 8B","benchmark":"Six commonsense reasoning tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP"}, "5.47 69.46 6.14 73.43 13.16 59.95 6.97 74.36 9.73 70.18"),
    ({"format":"RTN","method":"None","training":"No","weight_bits":"4","activation_bits":"4"}, "1621.86±0.00 31.51±0.00 321.22±0.00 35.31±0.00 412.51±0.00 32.18±0.00 63.59±0.00 38.81±0.00 23254.67±0.00 29.79±0.00"),
    ({"format":"RTN","method":"SmoothQuant","training":"No","weight_bits":"4","activation_bits":"4"}, "322.44±38.39 34.49±0.89 233.61±6.24 35.19±0.35 304.22±11.86 32.87±0.22 51.35±1.38 41.58±0.68 5047.04±1171.81 30.22±0.29"),
    ({"format":"RTN","method":"QuaRot","training":"No","weight_bits":"4","activation_bits":"4"}, "9.31±0.00 57.54±0.00 10.99±0.00 60.55±0.00 29.89±0.00 47.35±0.00 9.12±0.00 68.10±0.00 13.69±0.00 59.82±0.00"),
    ({"format":"RTN","method":"CAT (block)","training":"No","weight_bits":"4","activation_bits":"4"}, "6.11±0.02 66.22±0.58 8.29±0.78 67.77±0.33 18.25±0.21 52.89±0.21 8.07±0.04 71.20±0.35 10.82±0.08 66.64±0.32"),
    ({"format":"RTN","method":"SpinQuant","training":"Yes","weight_bits":"4","activation_bits":"4"}, "6.96±0.03 63.64±0.15 8.87±0.08 66.33±0.59 20.16±0.06 51.45±0.27 8.72±0.04 70.30±0.58 10.14±0.03 65.26±0.55"),
    ({"format":"RTN","method":"FlatQuant","training":"Yes","weight_bits":"4","activation_bits":"4"}, "6.05±0.01 66.67±0.17 7.61±0.01 68.34±0.09 17.63±0.22 54.14±0.24 7.95±0.03 71.86±0.32 10.69±0.04 66.25±0.37"),
    ({"format":"RTN","method":"CAT (block)","training":"Yes","weight_bits":"4","activation_bits":"4"}, "5.95±0.01 67.34±0.35 7.33±0.01 69.66±0.25 16.66±0.20 54.74±0.51 7.88±0.08 71.99±0.17 10.50±0.02 66.93±0.41"),
    ({"format":"GPTQ","method":"None","training":"No","weight_bits":"4","activation_bits":"4"}, "1838.11±145.28 31.88±0.39 149.03±10.56 36.77±0.35 1514.48±202.46 32.66±0.54 30.62±0.17 45.93±0.62 19214.68±857.18 29.93±0.35"),
    ({"format":"GPTQ","method":"SmoothQuant","training":"No","weight_bits":"4","activation_bits":"4"}, "40.06±2.30 44.62±1.66 109.26±2.90 39.11±1.53 760.78±178.60 32.89±0.63 24.02±0.22 50.68±0.45 3306.28±340.65 30.00±0.25"),
    ({"format":"GPTQ","method":"QuaRot","training":"No","weight_bits":"4","activation_bits":"4"}, "6.22±0.02 66.06±0.27 8.21±0.02 67.15±0.19 19.97±0.19 50.93±0.30 8.18±0.03 71.19±0.47 11.50±0.07 64.61±0.53"),
    ({"format":"GPTQ","method":"CAT (block)","training":"No","weight_bits":"4","activation_bits":"4"}, "6.01±0.02 67.25±0.14 7.60±0.04 68.32±0.49 17.89±0.15 54.15±0.53 7.94±0.02 71.74±0.11 10.58±0.14 67.14±0.68"),
    ({"format":"GPTQ","method":"SpinQuant","training":"Yes","weight_bits":"4","activation_bits":"4"}, "6.26±0.03 66.12±0.38 7.88±0.05 68.75±0.41 18.16±0.11 53.80±0.16 8.28±0.01 71.39±0.15 9.94±0.06 65.59±0.42"),
    ({"format":"GPTQ","method":"FlatQuant","training":"Yes","weight_bits":"4","activation_bits":"4"}, "5.94±0.00 67.58±0.26 7.25±0.02 69.97±0.23 16.34±0.23 55.35±0.36 7.72±0.02 72.31±0.36 10.39±0.04 67.88±0.19"),
    ({"format":"GPTQ","method":"CAT (block)","training":"Yes","weight_bits":"4","activation_bits":"4"}, "5.97±0.02 67.17±0.09 7.25±0.01 70.38±0.43 16.33±0.07 55.39±0.17 7.80±0.05 72.26±0.16 10.44±0.04 67.83±0.42"),
],
    notes="Average and standard deviation over four seeds where shown. Format identifies weight quantization and method identifies the transform.")

coverage("Table 1 includes both rounders, all training flags and the FP reference. SQNR figures and appendix tables are omitted.")
