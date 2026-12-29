top=dict(metric="top-1 accuracy",unit="%",direction="higher")
def name(t):
    return "DGMS" if t=="Ours" else t
table(6,"Table 1",[dict(metric="nonzero parameters",unit="M",direction="lower"),top],
    [(dict(model=m,method=name(t),weight_bits=b.removeprefix("FP"),notes="Task-objective optimization only flag "+flag),size+" "+v)
     for m,t,flag,b,size,v in [('ResNet-20', 'Our FP32', 'N/A', 'FP32', '0.27', '93.00%'),
 ('ResNet-20', 'LQNets', '×', '3', '0.27', '92.00%'),
 ('ResNet-20', 'Ours', '✓', '3', '0.20', '92.84%'),
 ('ResNet-20', 'LQNets', '×', '2', '0.27', '91.80%'),
 ('ResNet-20', 'Ours', '✓', '2', '0.15', '92.13%'),
 ('ResNet-32', 'Our FP32', 'N/A', 'FP32', '0.46', '94.27%'),
 ('ResNet-32', 'TTQ', '✓', '2', '0.46', '92.37%'),
 ('ResNet-32', 'Ours', '✓', '2', '0.27', '92.97%'),
 ('ResNet-56', 'Our FP32', 'N/A', 'FP32', '0.85', '94.61%'),
 ('ResNet-56', 'TTQ', '✓', '2', '0.85', '93.56%'),
 ('ResNet-56', 'Ours', '✓', '2', '0.44', '93.72%'),
 ('VGG-Small', 'Our FP32', 'N/A', 'FP32', '4.66', '94.53%'),
 ('VGG-Small', 'LQNets', '×', '3', '4.66', '93.80%'),
 ('VGG-Small', 'Ours', '✓', '3', '3.12', '94.46%'),
 ('VGG-Small', 'LQNets', '×', '2', '4.66', '93.80%'),
 ('VGG-Small', 'Ours', '✓', '2', '2.24', '94.36%')]],benchmark="CIFAR-10")
rows=[]
for m,t,flag,b,mixed,v,d in [('ResNet-18', 'Our FP32', '×', 'FP32', None, '69.76%', 'N/A'),
 ('ResNet-18', 'LQNets', '×', '4/32', None, '70.00%', '+0.40%'),
 ('ResNet-18', 'Ours', '×', '4/32', None, '70.25%', '+0.49%'),
 ('ResNet-18', 'LQNets', '×', '3/32', None, '69.30%', '-0.30%'),
 ('ResNet-18', 'Ours', '×', '3/32', None, '69.57%', '-0.19%'),
 ('ResNet-18', 'BB♭', '✓', '4/8', None, '69.60%', '-0.08%'),
 ('ResNet-18', 'UNIQ', '×', '4/8', None, '67.02%', '-2.58%'),
 ('ResNet-18', 'HAWQV3', '×', '4/8', None, '70.22%', '-1.25%'),
 ('ResNet-18', 'Ours', '×', '4/8', None, '70.12%', '+0.46%'),
 ('ResNet-18', 'AutoQ', '×', '4/4', None, '67.30%', '-2.60%'),
 ('ResNet-18', 'HAWQV3', '×', '4/4', None, '68.45%', '-3.02%'),
 ('ResNet-18', 'Ours', '×', '4/4', None, '68.95%', '-0.81%'),
 ('ResNet-50', 'Our FP32', '×', 'FP32', None, '76.15%', 'N/A'),
 ('ResNet-50', 'UNIQ', '×', '4/32', None, '75.09%', '-0.93%'),
 ('ResNet-50', 'HAQ', '×', '4/32', 'mixed ', '76.14%', '-0.01%'),
 ('ResNet-50', 'Ours', '×', '4/32', None, '76.28%', '+0.13%'),
 ('ResNet-50', 'CLIP-Q♮', '✓', '3/32', None, '73.70%', '+0.60%'),
 ('ResNet-50', 'HAQ', '×', '3/32', 'mixed ', '75.30%', '-0.85%'),
 ('ResNet-50', 'Ours', '×', '3/32', None, '75.91%', '-0.24%'),
 ('ResNet-50', 'HAQ', '×', '2/32', 'mixed ', '70.63%', '-5.52%'),
 ('ResNet-50', 'Ours', '×', '2/32', None, '72.88%', '-3.27%'),
 ('ResNet-50', 'UNIQ', '×', '4/8', None, '74.37%', '-1.65%'),
 ('ResNet-50', 'TQT', '×', '4/8', None, '74.40%', '-1.00%'),
 ('ResNet-50', 'HAWQV3', '×', '4/8', 'mixed ', '75.39%', '-2.33%'),
 ('ResNet-50', 'Ours', '×', '4/8', None, '76.22%', '+0.07%'),
 ('ResNet-50', 'AutoQ', '×', '4/4', None, '72.43%', '-2.37%'),
 ('ResNet-50', 'HAWQV3', '×', '4/4', None, '74.24%', '-3.48%'),
 ('ResNet-50', 'Ours', '×', '4/4', None, '75.05%', '-1.10%'),
 ('MnasNet-A1', 'Our FP32', '×', 'FP32', None, '73.51%', 'N/A'),
 ('MnasNet-A1', 'ANNC♯', '✓', '4/32', None, '71.80%', '-1.66%'),
 ('MnasNet-A1', 'Ours', '×', '4/32', None, '72.18%', '-1.33%'),
 ('MnasNet-A1', 'Ours', '×', '4/8', None, '72.09%', '-1.42%'),
 ('ProxylessNAS -Mobile', 'Our FP32', '×', 'FP32', None, '74.59%', 'N/A'),
 ('ProxylessNAS -Mobile', 'ANNC♯', '✓', '4/32', None, '72.46%', '-2.13%'),
 ('ProxylessNAS -Mobile', 'Ours', '×', '4/32', None, '73.85%', '-0.74%'),
 ('ProxylessNAS -Mobile', 'Ours', '×', '4/8', None, '73.24%', '-1.35%')]:
    w,a=b.split("/") if "/" in b else ("32","32")
    notes="Joint pruning and quantization" if flag=="✓" else None
    if t=="BB♭":notes="Joint pruning and quantization. Authors estimated this score from a figure in the cited paper."
    rows.append((dict(model=m.replace(" -","-"),method=name(t),weight_bits=w,activation_bits=a,
                      mixed_precision="mixed" if mixed else None,notes=notes),v+" "+d))
table(6,"Table 2",[top,dict(metric="reported accuracy change",unit="%",direction="higher")],rows,benchmark="ImageNet")
table(7,"Table 3",[dict(metric=t) for t in "mAP aero bike bird boat bottle bus car cat chair cow dog horse mbike person plant sheep sofa table train tv".split()],
    [(dict(model="SSDLite-MBV2" if i<2 else "SSDLite-MBV3",method="Full" if b=="32" else "DGMS",weight_bits=b),v)
     for i,(b,v) in enumerate([('32', '68.6 69.7 78.2 63.4 54.8 35.6 78.8 74.4 82.0 53.8 61.9 78.5 82.2 80.6 71.8 42.8 62.6 78.4 73.7 83.3 65.5'),
 ('4', '67.9 69.4 78.5 63.6 54.6 34.2 77.6 73.1 82.4 53.1 61.1 76.3 81.3 81.3 70.7 41.0 62.3 78.8 72.6 81.1 65.0'),
 ('32', '67.2 66.0 79.7 58.7 54.9 36.9 79.3 73.0 83.3 51.1 62.8 77.7 81.5 77.1 70.0 39.0 58.9 74.6 72.0 82.2 64.8'),
 ('4', '65.7 65.5 77.9 55.5 54.5 34.3 77.7 72.1 83.8 48.7 59.6 76.2 80.2 75.8 69.2 37.2 57.0 72.3 72.5 80.8 62.5')])],benchmark="PASCAL VOC",benchmark_version="2007",unit="%",direction="higher")
table(7,"Table 4",[dict(model=m,benchmark="PASCAL VOC2007" if i==4 else "ImageNet") for i,m in enumerate(
    ["ResNet-18","ResNet-50","MnasNet-A1","ProxylessNAS","SSDLite-MBV2"])],[
    (dict(method="Baseline",protocol="Primitive TVM, full precision"),"67.09 148.56 18.27 22.17 43.95"),
    (dict(method="DGMS",weight_bits="4",protocol="Q-SIMD"),"8.99 34.26 10.49 13.34 25.60"),
    (dict(method="DGMS",weight_bits="4",metric="speedup",direction="higher",unit="×"),"7.46× 4.34× 1.74× 1.66× 1.72×")],
    metric="runtime",unit="ms",direction="lower",hardware="Qualcomm 888 mobile CPU")
coverage("Tables 1–4 with ImageNet and CIFAR classification, per-class detection and deployment. Ablations and prose pending.")
