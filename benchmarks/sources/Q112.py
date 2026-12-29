# Compute or Load KV Cache? Why Not Both?
baselines=["I/O-only","compute-only"]
table(6,"Table 3",[dict(protocol=f"{bw} Gbps",metric="Speedup over "+base) for bw in [7,25,32,56,100] for base in baselines],[
    (dict(hardware="2xA100, 12.5% utilization"), "1.87 2.18 1.25 5.06 1.18 6.12 1.09 9.54 1.04 15.27"),
    (dict(hardware="2xA100, 50% utilization"), "4.57 1.29 2.07 2.03 1.80 2.24 1.46 3.06 1.30 4.62"),
    (dict(hardware="2xA100, 87.5% utilization"), "7.22 1.15 2.75 1.53 2.36 1.67 1.83 2.17 1.50 3.02"),
    (dict(hardware="2xA100, 100% utilization"), "8.10 1.10 3.03 1.43 2.63 1.59 1.97 2.00 1.54 2.64"),
    (dict(hardware="A100, 12.5% utilization"), "1.57 2.85 1.14 7.22 1.10 8.95 1.03 14.06 1.02 23.59"),
    (dict(hardware="A100, 50% utilization"), "3.35 1.46 1.68 2.55 1.55 3.01 1.30 4.26 1.17 6.48"),
    (dict(hardware="A100, 87.5% utilization"), "5.05 1.26 2.18 1.88 1.90 2.10 1.56 2.91 1.30 4.07"),
    (dict(hardware="A100, 100% utilization"), "5.62 1.21 2.41 1.81 2.00 1.91 1.69 2.71 1.30 3.52"),
    (dict(hardware="H100, 12.5% utilization"), "1.74 2.40 1.21 5.80 1.13 6.90 1.08 11.08 1.05 18.24"),
    (dict(hardware="H100, 50% utilization"), "4.13 1.38 1.94 2.25 1.72 2.55 1.45 3.62 1.27 5.34"),
    (dict(hardware="H100, 87.5% utilization"), "6.23 1.17 2.53 1.66 2.23 1.86 1.74 2.44 1.50 3.54"),
    (dict(hardware="H100, 100% utilization"), "7.13 1.17 2.74 1.56 2.40 1.75 1.84 2.25 1.49 3.08"),
],method="Cake",model="LongAlpaca-13B",benchmark="KV cache loading, 16K sequence",direction="higher",unit="×",notes="Chunk size 512.")
table(8,"Table 6",[dict(model=m,metric="Speedup over "+base) for m in ["LongAlpaca-7B","LongAlpaca-13B","Llama3.1-8B","Llama3.1-70B"] for base in baselines],[
    (dict(protocol="12.5% utilization, 7Gbps"), "1.92 2.15 1.87 2.18 1.20 5.56 0.99 12.92"),
    (dict(protocol="12.5% utilization, 32Gbps"), "1.20 5.98 1.18 6.12 0.98 19.47 0.80 44.26"),
    (dict(protocol="50% utilization, 7Gbps"), "4.79 1.30 4.57 1.29 1.88 2.13 1.25 3.99"),
    (dict(protocol="50% utilization, 32Gbps"), "1.85 2.22 1.80 2.24 1.13 5.42 0.91 12.24"),
    (dict(protocol="100% utilization, 7Gbps"), "8.55 1.10 8.10 1.10 2.81 1.52 1.66 2.64"),
    (dict(protocol="100% utilization, 32Gbps"), "2.79 1.60 2.63 1.59 1.37 3.18 1.02 6.86"),
],method="Cake",hardware="2xA100",benchmark="KV cache loading, 16K sequence",direction="higher",unit="×",notes="Chunk size 512.")
table(8,"Table 7",[dict(kv_bits=b,metric="Speedup over "+base) for b in ["16","8","3"] for base in baselines],[
    (dict(protocol="7Gbps"), "8.10 1.10 4.63 1.22 2.39 1.63"),
    (dict(protocol="25Gbps"), "3.03 1.43 2.07 1.87 1.41 3.09"),
    (dict(protocol="32Gbps"), "2.63 1.59 1.85 2.12 1.37 3.73"),
    (dict(protocol="56Gbps"), "1.97 2.00 1.49 2.85 1.26 5.38"),
],method="Cake",hardware="2xA100, 100% utilization",model="Long-Alpaca-13B",benchmark="KV cache loading, 16K sequence",direction="higher",unit="×",notes="Chunk size 512.")
coverage("Tables 3, 6 and 7 including bit-specific KV compression speedups. Omits chunk size and sequence length sweeps.")
