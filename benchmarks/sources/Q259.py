def metrics(datasets,ks):
    cols=[]
    for b in datasets:
        cols.append(dict(benchmark=b,metric="MSE",direction="lower",unit="10^4" if b in ["BigANN1M","FB-ssnpp1M"] else None))
        cols.extend(dict(benchmark=b,metric="R@"+k,direction="higher",unit="%") for k in ks)
    return cols
benchmarks=["Deep1M","BigANN1M","FB-ssnpp1M","Contriever1M"]
table(7,"Table 2",metrics(benchmarks,["1","10","100"]),
    [(dict(method=m,protocol=("8" if i<6 else "16")+" bytes"),v) for i,(m,v) in enumerate([('OPQ', '0.25 15.2 51.2 87.8 2.97 21.4 63.9 95.3 9.51 2.5 5.0 11.3 1.87 8.5 24.4 50.6'),
 ('RQ', '0.19 22.3 64.7 95.5 2.49 27.8 75.2 98.1 9.18 2.7 5.9 14.4 1.81 9.8 27.4 53.1'),
 ('LSQ', '0.17 24.6 68.7 96.8 1.89 30.9 78.5 98.8 8.82 3.4 8.0 18.0 1.64 13.3 35.1 62.9'),
 ('UNQ', '0.14 29.2 77.5 98.8 1.12 39.7 88.3 99.6 — — — — — — — —'),
 ('QINCo', '0.12 36.3 84.6 99.4 1.12 45.1 91.0 99.7 8.67 3.6 8.9 20.7 1.42 20.4 47.1 74.5'),
 ('RQ-MoE', '0.12 36.5 85.0 99.5 1.10 46.2 91.7 99.7 8.64 3.6 9.0 20.9 1.38 21.6 48.9 76.2'),
 ('OPQ', '0.14 34.9 82.2 98.9 1.79 41.5 89.6 99.8 7.25 5.1 12.3 27.3 1.71 18.0 40.8 98.9'),
 ('RQ', '0.10 43.0 90.6 99.9 1.30 49.2 95.1 100.0 6.99 5.4 13.0 29.7 1.65 19.9 43.6 68.4'),
 ('LSQ', '0.09 42.0 89.5 99.9 0.98 51.0 95.4 100.0 6.56 6.3 16.0 34.7 1.32 25.7 54.6 79.8'),
 ('UNQ', '0.06 51.5 95.8 100.0 0.47 64.3 98.8 100.0 — — — — — — — —'),
 ('QINCo', '0.05 59.6 98.1 100.0 0.33 71.6 99.5 100.0 6.58 6.4 16.8 35.6 1.10 31.0 61.7 85.4'),
 ('RQ-MoE', '0.05 60.2 98.6 100.0 0.30 72.3 99.6 100.0 6.53 6.5 17.0 36.1 1.08 31.4 62.5 87.2')])],
    model=None,training="10M samples",notes="Dimensions 96, 128, 256, 768 in dataset order. RQ-MoE uses N=1 and L=16 except L=12 on Contriever.")
table(8,"Table 3",metrics(benchmarks[:3],["1"]),
    [(dict(method=m if m=="RQ-MoE" else "RQ-MoE "+m,training=("500K" if i<3 else "10M")+" samples"),v) for i,(m,v) in enumerate([('RQ-MoE', '0.14 31.6 1.29 42.3 8.85 3.4'),
 ('w/o NRL', '0.15 29.2 1.54 34.7 9.03 2.9'),
 ('w/o E', '0.15 29.6 1.39 39.0 9.01 2.9'),
 ('RQ-MoE', '0.12 36.5 1.10 46.2 8.64 3.6'),
 ('w/o NRL', '0.14 30.7 1.26 43.4 8.86 3.4'),
 ('w/o E', '0.14 31.5 1.17 44.2 8.78 3.5')])],model=None)
table(8,"Table 4",[dict(metric="encoding latency"),dict(metric="decoding latency")],
    [(dict(method=m,protocol="M=8, K=256, D=128, H=256, "+config),v) for m,config,v in [
    ("UNQ","H'=1024, b=256","2.3 1.5"),("QINCo","L=4","91.8 3.3"),("RQ-MoE","N=1, L=4","96.2 1.1"),
    ("RQ-MoE","N=2, L=2","75.4 0.7"),("RQ-MoE","N=4, L=1","67.9 0.5")]],
    hardware="NVIDIA A800",model=None,benchmark="vector compression",unit="µs/vector",direction="lower")
coverage("Tables 2–4. Vector retrieval, reconstruction and latency metrics. Diagnostic gradients, additional plots and prose pending.")
