# ICLR | O0eayhNGip

table(
    7, "Table 2",
    [
        {"model": "Square weight matrix n=1536"},
        {"model": "Square weight matrix n=2048"},
        {"model": "Square weight matrix n=3072"},
        {"model": "Square weight matrix n=4096"},
        {"model": "Square weight matrix n=6144"},
        {"model": "Square weight matrix n=8192"},
        {"model": "Square weight matrix n=12288"},
        {"model": "Square weight matrix n=16384"},
    ],
    [
        ({"method": "GPTQ"}, "4 6 17 38 137 293 1089 2285"),
        ({"method": "GPTQ-recursive"}, "5 5 7 12 29 59 183 408"),
        ({"method": "FastKron-antidiagonal (ess. YAQA)","notes": "n=16384 exceeds 2 × 10^5 ms. The inequality cell is omitted."}, "76 165 595 1644 7579 23084 113952 -"),
        ({"method": "FastKron-recursive"}, "1260 2237 5046 8960 20217 35906 81118 144204"),
        ({"method": "FastKron"}, "12 19 33 58 127 250 731 1546"),
    ],
    benchmark="Core quantization algorithm",
    metric="Runtime",
    unit="ms",
    hardware="NVIDIA A40",
    direction="lower",
    protocol="Excluding inversion and Cholesky factorization",
)

coverage("Extracted Table 2 (p. 7). This benchmark uses square matrices. Theoretical complexity tables are omitted. Other tables, figures and appendix results remain outside this extraction.")
