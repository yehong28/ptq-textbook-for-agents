# BiBench: Benchmarking and Analyzing Network Binarization
methods=[dict(method=m) for m in "BNN XNOR DoReFa Bi-Real XNOR++ ReActNet ReCU FDA".split()]
table(6,"Table 2",methods,[
    (dict(benchmark="CIFAR10",metric="Learning task"), "94.54 94.73 95.03 95.61 94.52 95.92 96.72 94.66"),
    (dict(benchmark="ImageNet",metric="Learning task"), "75.81 77.24 76.61 78.38 75.01 78.64 77.98 78.15"),
    (dict(benchmark="VOC07",metric="Learning task"), "76.97 74.61 76.35 80.07 74.41 81.38 81.65 79.02"),
    (dict(benchmark="COCO17",metric="Learning task"), "77.94 75.37 78.31 81.62 79.41 83.82 85.66 82.35"),
    (dict(benchmark="ModelNet40",metric="Learning task"), "54.19 93.86 93.74 93.23 85.20 92.41 95.07 94.38"),
    (dict(benchmark="ShapeNet",metric="Learning task"), "48.96 73.62 70.79 68.13 41.16 68.51 40.65 71.16"),
    (dict(benchmark="GLUE",metric="Learning task"), "49.75 59.63 66.60 69.42 49.33 67.64 50.66 70.61"),
    (dict(benchmark="SpeechCom.",metric="Learning task"), "75.03 76.93 76.64 82.42 68.65 81.86 76.98 77.90"),
    (dict(benchmark="OMtask",metric="Learning task"), "70.82 78.97 79.82 81.63 72.89 81.81 77.96 81.49"),
    (dict(benchmark="CNNs",metric="Neural architecture"), "72.90 83.74 83.86 85.02 78.95 86.20 83.50 86.34"),
    (dict(benchmark="Transformers",metric="Neural architecture"), "49.75 59.63 66.60 69.42 49.33 67.64 50.66 70.61"),
    (dict(benchmark="MLPs",metric="Neural architecture"), "64.61 85.40 85.19 87.83 76.92 87.13 86.02 86.14"),
    (dict(benchmark="OMarch",metric="Neural architecture"), "63.15 77.16 79.01 81.16 69.72 80.82 75.14 81.36"),
    (dict(benchmark="CIFAR10-C",metric="Corruption robustness"), "95.26 100.97 81.43 96.56 92.69 94.01 103.29 98.35"),
    (dict(benchmark="OMcorr",metric="Corruption robustness"), "95.26 100.97 81.43 96.56 92.69 94.01 103.29 98.35"),
],model="BiBench aggregate",direction="higher",unit="%",notes="Normalized comparison to full precision. OM rows are overall metrics.")
table(7,"Table 3",methods,[
    (dict(metric="Training consumption Sensitivity",unit="%"), "27.28 175.53 113.40 144.59 28.66 146.06 53.33 36.62"),
    (dict(metric="Training consumption Time Cost",unit="%"), "82.19 71.43 76.92 45.80 68.18 45.45 58.25 20.62"),
    (dict(metric="Training consumption OMtrain",unit="%"), "61.23 134.00 96.89 107.25 52.30 108.16 55.84 29.72"),
    (dict(metric="Theoretical complexity Speedup",unit="×"), "12.60 12.26 12.37 12.37 12.26 12.26 12.37 12.37"),
    (dict(metric="Theoretical complexity Compression",unit="×"), "13.27 13.20 13.20 13.20 13.16 13.20 13.20 13.20"),
    (dict(metric="Theoretical complexity OMcomp",unit="×"), "12.94 12.74 12.79 12.79 12.71 12.74 12.79 12.79"),
    (dict(metric="Hardware deployment Speedup",unit="×"), "5.45 False 5.45 5.45 False 4.89 5.45 5.45"),
    (dict(metric="Hardware deployment Compression",unit="×"), "15.62 False 15.62 15.62 False 15.52 15.62 15.62"),
    (dict(metric="Hardware deployment OMinfer",unit="×"), "11.70 False 11.70 11.70 False 11.51 11.70 11.70"),
],model="BiBench aggregate",benchmark="BiBench",notes="False indicates unsupported hardware deployment.")
coverage("Accuracy and efficiency aggregates in Tables 2 and 3. Omits library compatibility and individual case examples.")
