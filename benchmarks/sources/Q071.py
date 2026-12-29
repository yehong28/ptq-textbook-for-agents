# Residual Quantization with Implicit Neural Codebooks
table(5,"Table 1",[dict(benchmark=b,metric="R@1",unit="%") for b in ["BigANN1M","Deep1M","Contriever1M","FB-ssnpp1M"]],[
    (dict(method="OPQ",model="OPQ",protocol="8 bytes per vector"), "21.9 15.9 8.0 2.5"),
    (dict(method="RQ",model="RQ",protocol="8 bytes per vector"), "27.9 21.4 10.2 2.7"),
    (dict(method="LSQ",model="LSQ",protocol="8 bytes per vector"), "31.9 24.6 13.1 3.3"),
    (dict(method="UNQ",model="UNQ",protocol="8 bytes per vector"), "34.6 26.7 — —"),
    (dict(method="QINCO",model="QINCO",protocol="8 bytes per vector"), "45.2 36.3 20.7 3.6"),
    (dict(method="OPQ",model="OPQ",protocol="16 bytes per vector"), "40.5 34.9 18.3 5.0"),
    (dict(method="RQ",model="RQ",protocol="16 bytes per vector"), "49.0 43.0 20.2 5.4"),
    (dict(method="LSQ",model="LSQ",protocol="16 bytes per vector"), "51.1 42.3 25.6 6.2"),
    (dict(method="UNQ",model="UNQ",protocol="16 bytes per vector"), "59.3 47.9 — —"),
    (dict(method="QINCO",model="QINCO",protocol="16 bytes per vector"), "71.9 59.8 31.1 6.4"),
],direction="higher",notes="QINCO uses L=16 except for Contriever1M (L=12).")
coverage("Nearest-neighbor recall in Table 1. Omits MSE with ambiguous scale placement, additional ranks and complexity comparisons.")
