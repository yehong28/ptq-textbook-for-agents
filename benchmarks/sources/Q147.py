# ELMO : Efficiency via Low-precision and Peak Memory Optimization in Large Output Spaces
cols=[dict(metric=m,direction=d,unit=u) for m,d,u in [("P@1","higher",None),("P@3","higher",None),("P@5","higher",None),
    ("Peak training memory","lower","GiB"),("Epoch time","lower","mm:ss")]]
table(8,"Table 2",[dict(c,benchmark=b) for b in ["Wiki-500K","AmazonTitles-670K"] for c in cols],[
    (dict(method="LIGHTXML",model="BERT-Base"), "76.19 57.22 44.12 15.72 147:27 41.7 37.3 34.2 13.99 19:02"),
    (dict(method="CASCADEXML",model="BERT-Base"), "77.0 58.3 45.1 18.8 50:00 42.1 37.5 34.1 22.3 11:32"),
    (dict(method="LIGHTXML-3",model="BERT-Base"), "77.78 58.85 45.57 15.72 3×147:27 43.1 38.7 35.5 13.99 3×19:02"),
    (dict(method="CASCADEXML-3",model="BERT-Base"), "78.39 59.86 46.49 18.8 3×50:00 43.5 39.0 35.6 22.3 3×11:32"),
    (dict(method="RENEE",model="BERT-Base"), "78.69 60.03 46.46 12.69 18:37 43.78 39.17 35.91 12.46 2:04"),
    (dict(method="ELMO (BF16)",model="BERT-Base"), "78.61 60.04 46.59 7.21 17:01 44.3 39.7 36.4 5.12 1:47"),
    (dict(method="ELMO (FP8)",model="BERT-Base"), "78.39 59.64 46.12 5.01 11:28 44.39 39.75 36.43 3.37 1:18"),
])
table(8,"Table 2",[dict(c,benchmark=b) for b in ["Amazon-670K","Amazon-3M"] for c in cols],[
    (dict(method="LIGHTXML",model="BERT-Base"), "47.3 42.2 38.5 11.5 53:30 - - - OOM -"),
    (dict(method="CASCADEXML",model="BERT-Base"), "48.5 43.7 40.0 18.3 16:46 51.3 49.0 46.9 87.0 90:00"),
    (dict(method="LIGHTXML-3",model="BERT-Base"), "49.1 44.17 40.25 11.5 3×53:30 - - - OOM -"),
    (dict(method="CASCADEXML-3",model="BERT-Base"), "50.22 45.20 41.45 18.3 3×16:46 53.10 50.64 48.49 87.0 3×90:00"),
    (dict(method="RENEE",model="BERT-Base"), "50.6 45.16 41.13 11.91 7:14 52.6 49.7 47.43 39.7 29:58"),
    (dict(method="ELMO (BF16)",model="BERT-Base"), "50.7 45.27 41.29 5.29 6:00 53.4 50.9 48.8 10.39 25:15"),
    (dict(method="ELMO (FP8)",model="BERT-Base"), "50.34 44.91 40.97 3.3 4:05 52.73 50.38 48.27 6.6 18:02"),
])
table(8,"Table 2",[dict(c,benchmark=b) for b in ["LF-WikiSeeAlso-320K","LF-AmazonTitles-1.3M"] for c in cols],[
    (dict(method="LIGHTXML",model="Distil-BERT"), "34.5 22.31 16.83 24.46 61:09 - - - OOM -"),
    (dict(method="NGAME",model="Distil-BERT"), "45.72 29.61 22.06 16.63 57:19 54.99 48.09 43.11 11.03 40:09"),
    (dict(method="DEXML",model="Distil-BERT"), "46.78 30.32 22.59 38.6 242:51 58.4 - 45.46 75.53 1054:21"),
    (dict(method="RENEE",model="Distil-BERT"), "47.86 31.91 24.05 13.89 10:50 56.04 49.91 45.32 19.9 9:12"),
    (dict(method="ELMO (BF16)",model="Distil-BERT"), "47.84 31.99 24.12 6.57 10:08 56.14 49.86 45.25 6.61 9:10"),
    (dict(method="ELMO (FP8)",model="Distil-BERT"), "47.88 31.92 24.09 5.2 6:22 54.97 48.41 43.82 4.31 17:44"),
])
table(8,"Table 3",cols[:4],[
    (dict(method="FLOAT32"), "43.60 32.13 26.02 58.44"),
    (dict(method="RENEE"), "17.65 11.78 9.23 105.64"),
    (dict(method="ELMO(BF16)"), "45.4 33.58 27.18 18.8"),
    (dict(method="ELMO(FP8)"), "43.4 31.59 25.38 9.02"),
],benchmark="LF-Paper2Keywords-8.6M",model=None,notes="Encoder unspecified in Table 3.")
table(9,"Table 4",cols[:3]+[dict(cols[3],unit="GB"),cols[4]],[
    (dict(benchmark="LF-AmazonTitles-1.3M",format="BF16 encoder / Float8 classifier"), "55.08 48.47 43.87 5.50 17:26"),
    (dict(benchmark="LF-AmazonTitles-1.3M",format="FP8 encoder / Float8 classifier"), "54.97 48.41 43.82 4.63 17:44"),
    (dict(benchmark="Amazon-3M",format="BF16 encoder / Float8 classifier"), "52.60 50.23 48.11 8.51 15:56"),
    (dict(benchmark="Amazon-3M",format="FP8 encoder / Float8 classifier"), "52.73 50.38 48.27 7.16 18:02"),
],method="ELMO",model=None,notes="Table 4 specifies precision of the encoder and classifier without naming the encoder model.")
coverage("All three dataset pairs in Table 2 and Tables 3–4. Ensemble time products kept as printed. Dataset statistics excluded.")
