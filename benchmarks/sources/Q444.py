# Q444 | Efficient and Generalizable Mixed-Precision Quantization via Topological Entropy

table(
    9, "Table 1",
    [
        {"metric": "Top-1","direction": "higher"},
        {"metric": "Top-5","direction": "higher"},
    ],
    [
        ({"method": "Full-precision","protocol": "Params. 13.4, BOPs 337.9"}, "71.9 90.3"),
        ({"method": "RQ","protocol": "Params. 2.7, BOPs 11.9"}, "68 -"),
        ({"method": "GMPQ†","protocol": "Params. 1.4, BOPs 10.4"}, "71.5 90.1"),
        ({"method": "R-GMPQ†","protocol": "Params. 2.2, BOPs 9.9"}, "71.7 90.2"),
        ({"method": "GMPQ-TE","protocol": "Params. 1.4, BOPs 10.1"}, "71.8 90.2"),
        ({"method": "HAQ","protocol": "Params. 1.4, BOPs 8.3"}, "69.5 88.8"),
        ({"method": "DJPQ","protocol": "Params. 1.9, BOPs 7.9"}, "69.3 -"),
        ({"method": "GMPQ","protocol": "Params. 1.2, BOPs 7.4"}, "70.4 89.4"),
        ({"method": "R-GMPQ","protocol": "Params. 1.1, BOPs 7.2"}, "70.9 89.7"),
        ({"method": "GMPQ-TE","protocol": "Params. 1.1, BOPs 7.3"}, "71.2 89.9"),
        ({"method": "HMQ","protocol": "Params. 1.7, BOPs 5.2"}, "70.9 -"),
        ({"method": "DQ","protocol": "Params. 1.7, BOPs 4.9"}, "69.7 -"),
        ({"method": "EMQ","protocol": "Params. 1.5"}, "70.75 -"),
        ({"method": "GMPQ†","protocol": "Params. 1, BOPs 4.8"}, "69.5 89.1"),
        ({"method": "R-GMPQ†","protocol": "Params. 1.3, BOPs 4.7"}, "69.7 89.5"),
        ({"method": "OMPQ∗","protocol": "Params. 1.5, BOPs 12.3"}, "70.39 89.9"),
        ({"method": "GMPQ-TE","protocol": "Params. 1.3, BOPs 4.5"}, "69.8 89.7"),
    ],
    benchmark="ImageNet",
    model="MobileNet-V2",
    training="PTQ",
)

table(
    10, "Table 2",
    [
        {"metric": "mAP","direction": "higher"},
    ],
    [
        ({"method": "Full-precision","protocol": "Params. 105.5, BOPs 27787.7"}, "72.4"),
        ({"method": "HAQ","protocol": "Params. 42.7, BOPs 847.2"}, "70.9"),
        ({"method": "HAQ-C","protocol": "Params. 42.9, BOPs 819.7"}, "67.6"),
        ({"method": "EdMIPS","protocol": "Params. 33.5, BOPs 958.2"}, "69.4"),
        ({"method": "GMPQ","protocol": "Params. 36.6, BOPs 796.2"}, "70.5"),
        ({"method": "R-GMPQ","protocol": "Params. 32.6, BOPs 761.3"}, "70.8"),
        ({"method": "GMPQ-TE","protocol": "Params. 32.6, BOPs 758.4"}, "71.1"),
        ({"method": "HAQ","protocol": "Params. 35.5, BOPs 430.15"}, "69.1"),
        ({"method": "HAQ-C","protocol": "Params. 36.3, BOPs 445.3"}, "66.4"),
        ({"method": "EdMIPS","protocol": "Params. 29.4, BOPs 454"}, "68.7"),
        ({"method": "GMPQ†","protocol": "Params. 24.7, BOPs 413.5"}, "69.2"),
        ({"method": "R-GMPQ†","protocol": "Params. 26.9, BOPs 406.8"}, "70.3"),
        ({"method": "GMPQ-TE","protocol": "Params. 24.7, BOPs 405.4"}, "70.6"),
    ],
    benchmark="PASCAL VOC",
    model="SSD & VGG-16",
    training="PTQ",
)

coverage("Extracted Table 1 (p. 9), Table 2 (p. 10). Image classification and detection quality only. Compression, search costs and FPGA results are omitted. Other tables, figures and appendix results remain outside this extraction.")
