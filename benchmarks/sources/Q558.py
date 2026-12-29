# Q558 | GroupReduce: Block-Wise Low-Rank Approximation for Neural Language Model Shrinking

table(
    8, "Table 3",
    [
        {"metric": "Embedding memory compression","unit": "×","direction": "higher"},
        {"training": "before retrain"},
        {"training": "after retrain"},
    ],
    [
        ({"method": "Original","model": "PTB-Small","benchmark": "PTB"}, "1 112.28 -"),
        ({"method": "Low-rank","model": "PTB-Small","benchmark": "PTB"}, "2 117.11 113.83"),
        ({"method": "Pruning","model": "PTB-Small","benchmark": "PTB"}, "2 115.9 113.78"),
        ({"method": "GroupReduce","model": "PTB-Small","benchmark": "PTB"}, "4 115.38 113.81"),
        ({"method": "Original","model": "PTB-Large","benchmark": "PTB"}, "1 78.32 -"),
        ({"method": "Low-rank","model": "PTB-Large","benchmark": "PTB"}, "5 84.63 80.04"),
        ({"method": "Pruning","model": "PTB-Large","benchmark": "PTB"}, "3.3 84.23 78.38"),
        ({"method": "GroupReduce","model": "PTB-Large","benchmark": "PTB"}, "8 84.79 79.83"),
        ({"method": "Original","model": "OBW-bigLSTM","benchmark": "OBW"}, "1 31.04 -"),
        ({"method": "Low-rank","model": "OBW-bigLSTM","benchmark": "OBW"}, "2 39.41 38.03"),
        ({"method": "Pruning","model": "OBW-bigLSTM","benchmark": "OBW"}, "1.14 128.31 84.11"),
        ({"method": "GroupReduce","model": "OBW-bigLSTM","benchmark": "OBW"}, "6.6 32.47 32.50"),
    ],
    metric="Perplexity",
    direction="lower",
    protocol="Input embedding and softmax layers",
)

table(
    8, "Table 3",
    [
        {"metric": "Embedding memory compression","unit": "×","direction": "higher"},
        {"training": "before retrain"},
        {"training": "after retrain"},
    ],
    [
        ({"method": "Original","model": "NMT: DE-EN","benchmark": "IWSLT 2014 German-to-English"}, "1 30.33 -"),
        ({"method": "Low-rank","model": "NMT: DE-EN","benchmark": "IWSLT 2014 German-to-English"}, "3.3 29.65 29.96"),
        ({"method": "Pruning","model": "NMT: DE-EN","benchmark": "IWSLT 2014 German-to-English"}, "3.3 25.96 29.34"),
        ({"method": "GroupReduce","model": "NMT: DE-EN","benchmark": "IWSLT 2014 German-to-English"}, "8 29.31 29.96"),
    ],
    metric="BLEU",
    direction="higher",
    protocol="Input embedding and softmax layers",
)

table(
    9, "Table 4",
    [
        {"metric": "Embedding memory compression","unit": "×","direction": "higher"},
        {"training": "before retrain"},
        {"training": "after retrain"},
    ],
    [
        ({"method": "Original","model": "PTB-Small","benchmark": "PTB"}, "1 112.28 -"),
        ({"method": "Quantization","model": "PTB-Small","benchmark": "PTB"}, "6.4 115.81 114.14"),
        ({"method": "Quantized GroupReduce","model": "PTB-Small","benchmark": "PTB"}, "16 116.54 114.39"),
        ({"method": "Original","model": "PTB-Large","benchmark": "PTB"}, "1 78.32 -"),
        ({"method": "Quantization","model": "PTB-Large","benchmark": "PTB"}, "6.4 81.69 79.22"),
        ({"method": "Quantized GroupReduce","model": "PTB-Large","benchmark": "PTB"}, "20 81.53 78.61"),
        ({"method": "Original","model": "OBW-bigLSTM","benchmark": "OBW"}, "1 31.04 -"),
        ({"method": "Quantization","model": "OBW-bigLSTM","benchmark": "OBW"}, "6.4 32.63 33.86"),
        ({"method": "Quantized GroupReduce","model": "OBW-bigLSTM","benchmark": "OBW"}, "26 34.43 33.60"),
    ],
    metric="Perplexity",
    direction="lower",
    protocol="Input embedding and softmax layers",
)

table(
    9, "Table 4",
    [
        {"metric": "Embedding memory compression","unit": "×","direction": "higher"},
        {"training": "before retrain"},
        {"training": "after retrain"},
    ],
    [
        ({"method": "Original","model": "NMT: DE-EN","benchmark": "IWSLT 2014 German-to-English"}, "1 30.33 -"),
        ({"method": "Quantization","model": "NMT: DE-EN","benchmark": "IWSLT 2014 German-to-English"}, "6.4 27.41 30.19"),
        ({"method": "Quantized GroupReduce","model": "NMT: DE-EN","benchmark": "IWSLT 2014 German-to-English"}, "32 29.33 29.65"),
    ],
    metric="BLEU",
    direction="higher",
    protocol="Input embedding and softmax layers",
)

table(
    9, "Table 5",
    [
        {"method": "Original"},
        {"method": "Quantized GroupReduce (after approximation)"},
    ],
    [
        ({"model": "NMT: DE-EN","metric": "BLEU","direction": "higher","benchmark": "IWSLT 2014 German-to-English","notes": "Compression of input layer, softmax layer, LSTM cell and overall model are respectively 24x (45.9%) 24x(31.8%) 4x(22.3%) 11.3x. Section 4.4 uses SVD and 16-bit quantization for LSTM cells."}, "30.33 29.68"),
        ({"model": "OBW-bigLSTM","benchmark": "OBW","metric": "Perplexity","direction": "lower","notes": "Compression of input layer, softmax layer, LSTM cell and overall model are respectively 26x (45.6%) 26x(45.6%) 2x(8.8%) 12.8x. Section 4.4 uses 16-bit quantization for LSTM cells."}, "31.04 33.61"),
    ],

)

coverage("Extracted Table 3 (p. 8), Table 4 (p. 9), Table 5 (p. 9). Sections 4.2–4.4 compare embedding compression before and after retraining, then full-model compression. Section 4.3 mentions four or eight bits without allocating them to individual rows. Other tables, figures and appendix results remain outside this extraction.")
