# ICLR | twWzyI8ALZ

table(
    8, "Table 3",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "IS","direction": "higher"},
    ],
    [
        ({"method": "STE Euclid","protocol": "D/G=256/1, M=1024","notes": "Original publication values. Reproduction was unsuccessful."}, "7.94 -"),
        ({"method": "STE Euclid","protocol": "D/G=256/1, M=16384","notes": "Original publication values. Reproduction was unsuccessful."}, "4.98 -"),
        ({"method": "STE Euclid","protocol": "D/G=256/8, M=1024","notes": "Evaluated in this work."}, "398.52 1.00"),
        ({"method": "RE Euclid","protocol": "D/G=256/1, M=1024","notes": "Original publication values. Reproduction was unsuccessful."}, "4.6 146.5"),
        ({"method": "RE Euclid","protocol": "D/G=256/8, M=1024","notes": "Evaluated in this work."}, "506.60 1.00"),
        ({"method": "SimVQ","protocol": "D/G=32/1, M=1024","notes": "Evaluated in this work."}, "436.34 1.00"),
        ({"method": "SimVQ","protocol": "D/G=128/1, M=262144","notes": "Evaluated in this work."}, "389.26 1.00"),
        ({"method": "SimVQ","protocol": "D/G=256/8, M=1024","notes": "Evaluated in this work."}, "410.60 1.00"),
        ({"method": "Hard-Gumbel PPL","protocol": "D/G=32/1, M=1024","notes": "Evaluated in this work."}, "15.84 78.59"),
        ({"method": "Hard-Gumbel PPL","protocol": "D/G=256/8, M=1024","notes": "Evaluated in this work."}, "2.17 193.53"),
        ({"method": "Softmax KNN-CE (K/4 = 1)","protocol": "D/G=32/1, M=1024","notes": "Evaluated in this work."}, "13.46 88.59"),
        ({"method": "Softmax KNN-CE (K/4 = 1)","protocol": "D/G=256/8, M=1024","notes": "Evaluated in this work."}, "1.57 194.51"),
    ],
    benchmark="ImageNet",
    split="validation",
    model="VQGAN",
)

coverage("Extracted Table 3 (p. 8). VQGAN reconstruction scores. Codebook utilization ranges and discrete-autoencoder results are excluded. Other tables, figures and appendix results remain outside this extraction.")
