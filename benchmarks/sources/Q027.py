# Quantization Algorithms for Random Fourier Features
table(8,"Table 1",[{}],[
    (dict(model="KSVM",benchmark="BASEHOCK",method="LM-RFF",protocol="Feature bits 2"), "8"),
    (dict(model="KSVM",benchmark="BASEHOCK",method="StocQ",protocol="Feature bits 4"), "5"),
    (dict(model="KSVM",benchmark="PCMAC",method="LM-RFF",protocol="Feature bits 3"), "21"),
    (dict(model="KSVM",benchmark="PCMAC",method="StocQ",protocol="Feature bits 4"), "8"),
    (dict(model="KLR",benchmark="Webspam",method="LM-RFF",protocol="Feature bits 1"), "21"),
    (dict(model="KLR",benchmark="Webspam",method="StocQ",protocol="Feature bits 2"), "11"),
    (dict(model="KLR",benchmark="CoverType",method="LM-RFF",protocol="Feature bits 1"), "53"),
    (dict(model="KLR",benchmark="CoverType",method="StocQ",protocol="Feature bits 4"), "7"),
    (dict(model="KRR",benchmark="Sim",method="LM-RFF",protocol="Feature bits 4"), "4"),
    (dict(model="KRR",benchmark="Sim",method="StocQ",protocol="Feature bits 4"), "2"),
],metric="Compression ratio vs full-precision RFF at matched performance",unit="×",direction="higher")
coverage("Table 1 random Fourier feature compression. Test accuracy curves omitted.")
