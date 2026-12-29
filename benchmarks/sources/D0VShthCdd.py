# D0VShthCdd  Under review as a conference paper at ICLR 2027

table(9, "Table 1", [
    {"metric":"Tokens","direction":"lower","unit":"B"},
    {"metric":"Minimum validation loss","direction":"lower"},
    {"metric":"Communication cost","direction":"lower","unit":"GiB"},
    {"metric":"Wall-clock time","direction":"lower","unit":"h"},
], [
    ({"method":"EF21-Muon","protocol":"Fixed tokens (5B)"}, "5.00 3.278 886.7 17"),
    ({"method":"AdaSC-Muon","protocol":"Fixed tokens (5B)"}, "5.00 3.274 668.3 8"),
    ({"method":"AdaSC-Muon (diagonal)","protocol":"Fixed tokens (5B)"}, "5.00 3.332 462.7 8"),
    ({"method":"EF21-Muon","protocol":"Fixed communication cost (886.7 GiB per worker)"}, "5.00 3.278 886.7 17"),
    ({"method":"AdaSC-Muon","protocol":"Fixed communication cost (886.7 GiB per worker)"}, "6.63 3.248 886.7 11"),
    ({"method":"AdaSC-Muon (diagonal)","protocol":"Fixed communication cost (886.7 GiB per worker)"}, "9.58 3.265 886.7 15"),
],
    model="NanoGPT-124M",
    benchmark="FineWeb10B")

table(9, "Table 2", [
    {"metric":"Tokens","direction":"lower","unit":"B"},
    {"metric":"Minimum validation loss","direction":"lower"},
    {"metric":"Communication cost","direction":"lower","unit":"GiB"},
    {"metric":"Wall-clock time","direction":"lower","unit":"h"},
], [
    ({"method":"EF21-Muon","protocol":"Fixed wall-clock time (8 hours)"}, "2.28 3.376 403.5 8"),
    ({"method":"AdaSC-Muon","protocol":"Fixed wall-clock time (8 hours)"}, "5.00 3.274 668.3 8"),
    ({"method":"AdaSC-Muon (diagonal)","protocol":"Fixed wall-clock time (8 hours)"}, "5.03 3.330 465.1 8"),
    ({"method":"EF21-Muon","protocol":"Fixed wall-clock time (17 hours)"}, "5.00 3.278 886.7 17"),
    ({"method":"AdaSC-Muon","protocol":"Fixed wall-clock time (17 hours)"}, "11.00 3.203 1469.9 17"),
    ({"method":"AdaSC-Muon (diagonal)","protocol":"Fixed wall-clock time (17 hours)"}, "11.07 3.246 1024.1 17"),
    ({"method":"EF21-Muon","protocol":"Fixed validation loss (3.350)"}, "3.64 3.350 644.9 13"),
    ({"method":"AdaSC-Muon","protocol":"Fixed validation loss (3.350)"}, "3.53 3.350 472.2 6"),
    ({"method":"AdaSC-Muon (diagonal)","protocol":"Fixed validation loss (3.350)"}, "4.59 3.350 424.4 7"),
],
    model="NanoGPT-124M",
    benchmark="FineWeb10B")

coverage("Tables 1 and 2 report validation loss, training tokens, communication cost and time for each budget. Step counts and plotted trajectories are excluded.")
