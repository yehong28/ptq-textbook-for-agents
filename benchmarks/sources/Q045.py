# Low-Precision Stochastic Gradient Langevin Dynamics
table(8,"Table 1",[dict(model="ResNet-18",benchmark="CIFAR-10"),dict(model="ResNet-18",benchmark="CIFAR-100"),dict(model="LSTM",benchmark="IMDB")],[
    (dict(method="SGLDFP",format="32-BIT FLOATING POINT"),["4.65 ±0.06","22.58 ±0.18","13.43 ±0.21"]),
    (dict(method="SGDFP",format="32-BIT FLOATING POINT"),["4.71 ±0.02","22.64 ±0.13","13.88 ±0.29"]),
    (dict(method="CSGLDFP",format="32-BIT FLOATING POINT"),["4.54 ±0.05","21.63 ±0.04","13.25 ±0.18"]),
    (dict(method="NA¨IVE SGLDLP-L",format="8-BIT FIXED POINT"),["7.82 ±0.13","27.25 ±0.13","16.63 ±0.28"]),
    (dict(method="VC SGLDLP-L",format="8-BIT FIXED POINT"),["7.13 ±0.01","26.62 ±0.16","15.38 ±0.27"]),
    (dict(method="SGDLP-L",format="8-BIT FIXED POINT"),["8.53 ±0.08","28.86 ± 0.10","19.28 ±0.63"]),
    (dict(method="SGLDLP-F",format="8-BIT FIXED POINT"),["5.12 ±0.06","23.30 ±0.09","15.40 ±0.36"]),
    (dict(method="SGDLP-F",format="8-BIT FIXED POINT"),["5.20 ±0.14","23.84 ±0.12","15.74 ±0.79"]),
    (dict(method="NA¨IVE SGLDLP-L",format="8-BIT BLOCK FLOATING POINT"),["5.85 ±0.04","26.38 ±0.13","14.64 ±0.08"]),
    (dict(method="VC SGLDLP-L",format="8-BIT BLOCK FLOATING POINT"),["5.51 ±0.01","25.22 ±0.18","13.99 ±0.24"]),
    (dict(method="SGDLP-L",format="8-BIT BLOCK FLOATING POINT"),["5.86 ±0.18","26.19 ±0.11","16.06 ±1.81"]),
    (dict(method="SGLDLP-F",format="8-BIT BLOCK FLOATING POINT"),["4.58 ±0.07","22.59 ±0.18","14.05 ±0.33"]),
    (dict(method="SGDLP-F",format="8-BIT BLOCK FLOATING POINT"),["4.75 ±0.05","22.9 ±0.13","14.28 ±0.17"]),
    (dict(method="VC CSGLDLP-L",format="8-BIT BLOCK FLOATING POINT"),["4.97 ±0.10","22.61 ±0.12","13.09 ±0.27"]),
    (dict(method="CSGLD-F",format="8-BIT BLOCK FLOATING POINT"),["4.32 ±0.07","21.50 ±0.14","13.13 ±0.37"]),
],metric="Test error",direction="lower",unit="%")
table(8,"Table 2",[dict(benchmark="CIFAR-10"),dict(benchmark="CIFAR-100")],[
    (dict(method="SGLD",format="32-BIT FLOATING POINT"), "1.11 3.92"),
    (dict(method="SGD",format="32-BIT FLOATING POINT"), "2.53 4.97"),
    (dict(method="CSGLDFP",format="32-BIT FLOATING POINT"), "0.66 1.38"),
    (dict(method="VC SGLDLP-L",format="8-BIT FIXED POINT"), "0.6 3.19"),
    (dict(method="SGDLP-L",format="8-BIT FIXED POINT"), "3.4 10.38"),
    (dict(method="SGLDLP-F",format="8-BIT FIXED POINT"), "1.12 4.42"),
    (dict(method="SGDLP-F",format="8-BIT FIXED POINT"), "3.05 6.80"),
    (dict(method="VC SGLDLP-L",format="8-BIT BLOCK FLOATING POINT"), "0.6 5.82"),
    (dict(method="SGDLP-L",format="8-BIT BLOCK FLOATING POINT"), "4.23 12.97"),
    (dict(method="SGLDLP-F",format="8-BIT BLOCK FLOATING POINT"), "1.19 3.78"),
    (dict(method="SGDLP-F",format="8-BIT BLOCK FLOATING POINT"), "2.76 5.2"),
    (dict(method="VC CSGLDLP-L",format="8-BIT BLOCK FLOATING POINT"), "0.51 1.39"),
    (dict(method="CSGLD-F",format="8-BIT BLOCK FLOATING POINT"), "0.56 1.33"),
],model="ResNet-18",metric="ECE",direction="lower",unit="%")
table(9,"Table 3",[dict(metric="Top-1 test error"),dict(metric="Top-5 test error")],[
    (dict(method="SGLD",format="32-BIT FLOATING POINT"), "30.39 10.76"),
    (dict(method="SGD",format="32-BIT FLOATING POINT"), "30.56 10.97"),
    (dict(method="SGLDLP-F",format="8-BIT BLOCK FLOATING POINT"), "31.47 11.77"),
    (dict(method="SGDLP-F",format="8-BIT BLOCK FLOATING POINT"), "32.23 12.09"),
],model="ResNet-18",benchmark="ImageNet",direction="lower",unit="%")
coverage("Tables 1–3, including test errors with uncertainties and calibration errors. No plot digitization.")
