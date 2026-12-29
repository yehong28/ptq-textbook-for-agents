# Q423  R-KV: Redundancy-aware KV Cache Compression for Reasoning Models

table(9, "Table 1", [
    {"metric":"Memory saving","direction":"higher","unit":"%"},
    {"metric":"Throughput","direction":"higher","unit":"tok/s"},
    {"metric":"Tokens generated"},
    {"metric":"Decoding time","direction":"lower","unit":"s"},
], [
    ({"method":"FullKV","protocol":"Generation length 8K, batch 1"}, ["–","75.44","8 094","107.30"]),
    ({"method":"FullKV","protocol":"Generation length 8K, batch 62 (max)"}, ["–","849.13","501 828","590.99"]),
    ({"method":"R-KV","protocol":"Generation length 8K, batch 1","format":"Fixed – 1024"}, ["87.50","80.46","8 094","100.60"]),
    ({"method":"R-KV","protocol":"Generation length 8K, batch 402 (max)","format":"Fixed – 1024"}, ["87.50","3 251.52","3 253 788","1 000.70"]),
    ({"method":"R-KV","protocol":"Generation length 8K, batch 287 (max)","format":"Fixed – 1536","notes":"The reported generated-token count of 6 546 972 also appears in the 16K block and does not reconcile with this row’s throughput and decoding time."}, ["81.25","2 525.75","6 546 972","919.72"]),
    ({"method":"R-KV","protocol":"Generation length 8K, batch 479 (max)","format":"Ratio – 10% – 819"}, ["90.00","3 809.15","3 877 026","1 017.82"]),
    ({"method":"R-KV","protocol":"Generation length 8K, batch 167 (max)","format":"Ratio – 34% – 2 785"}, ["66.00","1 608.01","1 351 698","840.61"]),
    ({"method":"R-KV","protocol":"Generation length 8K, batch 105 (max)","format":"Ratio – 54% – 4 423"}, ["46.00","1 257.83","849 870","675.66"]),
    ({"method":"FullKV","protocol":"Generation length 16K, batch 1"}, ["–","69.41","16 286","234.65"]),
    ({"method":"FullKV","protocol":"Generation length 16K, batch 30 (max)"}, ["–","347.03","488 580","1 407.89"]),
    ({"method":"R-KV","protocol":"Generation length 16K, batch 1","format":"Fixed – 1024"}, ["93.75","80.95","16 286","201.18"]),
    ({"method":"R-KV","protocol":"Generation length 16K, batch 402 (max)","format":"Fixed – 1024"}, ["93.75","3 188.82","6 546 972","2 053.10"]),
    ({"method":"R-KV","protocol":"Generation length 16K, batch 287 (max)","format":"Fixed – 1536"}, ["90.63","2 447.61","4 674 082","1 909.65"]),
    ({"method":"R-KV","protocol":"Generation length 16K, batch 271 (max)","format":"Ratio – 10% – 1 638"}, ["90.00","2 300.28","4 413 506","1 918.68"]),
    ({"method":"R-KV","protocol":"Generation length 16K, batch 82 (max)","format":"Ratio – 34% – 5 570"}, ["66.00","797.43","1 335 452","1 674.70"]),
    ({"method":"R-KV","protocol":"Generation length 16K, batch 46 (max)","format":"Ratio – 54% – 8 847"}, ["46.00","584.77","749 156","1 281.12"]),
],
    model="Llama3-8B",
    benchmark="KV cache generation efficiency",
    notes="Spaces in the table separate thousands. Maximum batch sizes are marked explicitly.")

coverage("Table 1 includes both generation lengths, single-request and maximum batches, and all fixed and ratio budgets. The numerical token-count discrepancy is retained. Reasoning accuracy curves are excluded and the detailed accuracy tables follow the references.")
