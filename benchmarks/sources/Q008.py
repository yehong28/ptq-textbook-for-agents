cols=[dict(model=m,benchmark=b) for m,b in [("LeNet","MNIST"),("ResNet-20","CIFAR10"),("SVHN-10","SVHN"),("VGG-11","CIFAR10")]]
for b,fmt,v,d in [("1","Binary","75.25 73.38 81.45 72.78","99.28 90.52 93.21 87.48"),("2","Ternary","90.91 85.24 89.56 81.98","99.76 92.40 95.32 93.96")]:
    table(4,"Table 1",cols,[(dict(method="DoReFa"),v)],weight_bits=b,format=fmt,metric="top-1 accuracy",unit="%",direction="higher")
    table(4,"Table 1",[dict(c,training=n+" stages") for c,n in zip(cols,"2423")],
        [(dict(method="DoReFa + DCQ"),d)],weight_bits=b,format=fmt,metric="top-1 accuracy",unit="%",direction="higher")
table(4,"Table 1",cols,[(dict(method="Baseline",weight_bits="32",format="FP"),"99.86 92.60 96.47 94.13")],metric="top-1 accuracy",unit="%",direction="higher")
table(4,"Table 2",[dict(model=m,metric=k) for m in ["AlexNet","ResNet-18","MobileNet-V2"] for k in ["top-1 accuracy","top-5 accuracy"]],
    [(dict(method="Full Precision",weight_bits="32",activation_bits="32"),"57.1 80.2 70.1 89.5 71.8 90.3")]+[
    (dict(method=m,weight_bits=b,activation_bits=b,training="3 stages" if "DCQ" in m else None),v) for b,g in [('4',
  [('PACT', '55.7 - 69.2 89.0 61.4 83.7'),
   ('LQ-Nets', '- - 69.3 88.8 - -'),
   ('DSQ', '- - 69.6 - 64.8 -'),
   ('DoReFa', '55.0 76.3 68.9 88.1 64.6 85.1'),
   ('DoReFa + DCQ', '56.2 79.2 69.9 89.2 66.2 87.3')]),
 ('3',
  [('PACT', '55.6 - 68.1 88.2 - -'),
   ('LQ-Nets', '- - 68.2 87.9 - -'),
   ('DSQ', '- - 68.7 - - -'),
   ('DoReFa', '54.1 75.1 67.9 87.5 60.1 83.0'),
   ('DoReFa + DCQ', '55.8 77.2 69.2 89.9 62.2 88.7')])] for m,v in g],benchmark="ImageNet",unit="%",direction="higher")
coverage("Tables 1–2, absolute scores. The printed improvement rows, later comparisons and text remain to check.")
