# arXiv | 2412.03599

table(
    8, "Table 2",
    [
        {"benchmark": "IMDB","metric": "Accuracy Drop","direction": "lower"},
        {"benchmark": "IMDB","metric": "Compression ratio","direction": "higher","unit": "×"},
        {"benchmark": "WikiText","metric": "Perplexity Drop"},
        {"benchmark": "WikiText","metric": "Compression ratio","direction": "higher","unit": "×"},
    ],
    [
        ({"method": "CMPQ","model": "BERT base model"}, "0.03 2.18 5 3.019"),
        ({"method": "PMPQ","model": "BERT base model"}, "0.03 4 4 3.21"),
        ({"method": "TDMPQ","model": "BERT base model"}, "0.12 3.2 8 3.644"),
        ({"method": "FP16","model": "BERT base model"}, "0.9 3.2 12 2"),
        ({"method": "CMPQ","model": "BERT large model"}, "0.0036 3.2 2 3.055"),
        ({"method": "PMPQ","model": "BERT large model"}, "0.1 2.9 7 3.45"),
        ({"method": "TDMPQ","model": "BERT large model"}, "0.0084 2.45 6 3.7"),
        ({"method": "FP16","model": "BERT large model"}, "0.38 2 12 2"),
        ({"method": "CMPQ","model": "BERT multilingual base model"}, "0.01 3.1 10 3.33"),
        ({"method": "PMPQ","model": "BERT multilingual base model"}, "0.00136 2.29 5 2.17"),
        ({"method": "TDMPQ","model": "BERT multilingual base model"}, "0.0172 2.67 7 3.85"),
        ({"method": "FP16","model": "BERT multilingual base model"}, "0.345 2 12 2"),
        ({"method": "CMPQ","model": "OPT-125M"}, "0.002 3.05 6 2.91"),
        ({"method": "PMPQ","model": "OPT-125M"}, "0.00184 3.59 6 3.89"),
        ({"method": "TDMPQ","model": "OPT-125M"}, "0.00184 3.15 3 2.86"),
        ({"method": "FP16","model": "OPT-125M"}, "0.4 2.5 12 2"),
        ({"method": "CMPQ","model": "OPT–350M"}, "0.004 2.81 7 4.33"),
        ({"method": "PMPQ","model": "OPT–350M"}, "0.002 2.60 6 3.85"),
        ({"method": "TDMPQ","model": "OPT–350M"}, "0.002 3.25 8 3.14"),
        ({"method": "FP16","model": "OPT–350M"}, "0.3 2.5 10 2"),
        ({"method": "CMPQ","model": "OPT-1.3B"}, "0.02 2.57 7 4.33"),
        ({"method": "PMPQ","model": "OPT-1.3B"}, "0.01681 2.60 8 3.85"),
        ({"method": "TDMPQ","model": "OPT-1.3B"}, "0.017 4.53 9 3.14"),
        ({"method": "FP16","model": "OPT-1.3B"}, "0.4 2.35 12 2"),
        ({"method": "CMPQ","model": "OPT-2.7B"}, "0.0176 2.4 6 4.25"),
        ({"method": "PMPQ","model": "OPT-2.7B"}, "0.014 2.43 5 3.88"),
        ({"method": "TDMPQ","model": "OPT-2.7B"}, "0.015 4.55 4 3.34"),
        ({"method": "FP16","model": "OPT-2.7B"}, "0.3 2.5 10 2"),
    ],

)

coverage("Extracted Table 2 (p. 8). Changes and compression ratios are reported separately. The OPT–350M CMPQ IMDB ratio is printed as 2.81 without the x suffix. The layer-statistics table is excluded. Other tables, figures and appendix results remain outside this extraction.")
