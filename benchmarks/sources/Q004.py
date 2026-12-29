# SWALP : Stochastic Weight Averaging in Low Precision Training
table(7,"Table 1",[dict(method="SGD",format="Float"),dict(method="SWA",format="Float")]+
      [dict(method=m,format=f) for f in ["8-bit big-block","8-bit small-block"] for m in ["SGDLP","SWALP"]],[
    (dict(model="VGG16",benchmark="CIFAR-10"), ["6.81 ±0.09","6.51 ±0.14","8.23 ±0.08","7.36 ±0.05","7.61 ±0.15","6.70 ±0.12"]),
    (dict(model="PreResNet-164",benchmark="CIFAR-10"), ["4.63 ±0.18","4.03 ±0.10","6.51 ±0.08","5.61 ±0.17","5.83 ±0.05","5.01 ±0.14"]),
    (dict(model="VGG16",benchmark="CIFAR-100"), ["27.23 ±0.17","25.93 ±0.21","30.56 ±0.67","28.66 ±0.17","29.59 ±0.32","26.65 ±0.29"]),
    (dict(model="PreResNet-164",benchmark="CIFAR-100"), ["22.20 ±0.57","19.95 ±0.19","25.84 ±0.52","24.92 ±0.60","23.97 ±0.08","21.76 ±0.28"]),
],metric="Test error",unit="%",direction="lower")
table(8,"Table 2",[dict(benchmark="ImageNet")],[
    (dict(method="SGD",training="90 epochs"), "30.49"),
    (dict(method="SWA",training="90+10 epochs"), "29.74"),
    (dict(method="SDGLP",training="90 epochs"), "36.56"),
    (dict(method="SWALP",training="90+10 epochs"), "34.89"),
    (dict(method="SWALP",training="90+30 epochs"), "34.34"),
    (dict(method="SWALP †",training="90+30 epochs"), "34.18"),
],model="ResNet-18",metric="Top-1 error",unit="%",direction="lower",notes="Dagger indicates averaging 50 times per epoch.")
coverage("Both main test-error tables. Excludes convergence plots.")
