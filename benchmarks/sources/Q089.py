def methods(b):
    return [dict(method=m,protocol=adc,weight_bits=b,activation_bits=b) for m,adc in
            [("No ADC","No ADC")]+[(m,t+"-bit ADC") for t in ["7","8","9"] for m in ["QAT","RAOQ"]]]
full=dict(method="Full precision")
for m,d,f,eight,four in [('RESNET18', 'IMAGENET', '69.76', '70.66 60.12 70.28 66.03 70.46 66.65 70.60', '70.49 59.42 70.23 65.71 70.45 66.61 70.49'),
 ('RESNET50', 'IMAGENET', '76.23', '76.53 65.47 76.25 73.83 76.46 75.01 76.51', '76.31 65.25 76.15 72.05 76.27 74.16 76.32'),
 ('MOBILENETV2', 'IMAGENET', '71.81', '71.89 62.09 71.57 66.72 71.79 69.13 71.93', '70.47 61.51 70.22 66.67 70.46 68.55 70.45'),
 ('EFFICIENTNET-LITE0',
  'IMAGENET',
  '75.12',
  '74.31 61.27 73.58 68.11 74.08 68.85 74.21',
  '72.84 61.21 72.18 67.03 72.76 67.85 72.82'),
 ('YOLOV5S', 'COCO2017', '37.20', '36.60 1.30 34.73 8.02 35.82 24.03 36.41', '33.78 10.13 32.23 20.32 33.49 28.49 33.89')]:
    common=dict(model=m,benchmark=d,metric="mAP" if d=="COCO2017" else "accuracy",direction="higher",hardware="NVIDIA A100")
    table(7,"Table 1",[full]+methods("8")+methods("4"),[(dict(),f+" "+eight+" "+four)],**common)
rows=[(dict(model=m,benchmark="SQuAD",benchmark_version="1.1",metric="F1",direction="higher"),v) for m,v in [('BERT-BASE', '88.58 87.75 64.46 87.31 82.43 87.67 84.53 87.75'),
 ('BERT-LARGE', '91.00 89.57 64.02 88.89 79.52 89.28 84.10 89.52')]]
for m,a,b in [('OPT-125M', '20.21 23.60 441.64 26.15 69.78 24.71 35.38 23.82', '16.15 20.03 378.86 22.24 60.54 21.08 34.65 20.38'),
 ('OPT-350M', '17.80 19.17 621.12 22.07 384.95 19.88 27.15 19.45', '15.09 17.56 590.28 19.78 110.36 18.34 27.56 17.89'),
 ('OPT-1.3B', '14.02 14.24 557.36 15.82 465.75 14.42 30.14 14.30', '12.08 12.40 595.65 13.33 552.11 12.68 28.12 12.48'),
 ('BLOOM-560M', '22.38 23.87 464.31 26.53 77.64 24.94 32.55 24.16', '16.52 18.62 425.08 20.88 69.26 19.20 30.02 18.95'),
 ('BLOOM-1.1B', '18.69 19.21 510.63 22.05 48.86 20.06 28.12 19.84', '14.89 16.14 460.14 17.78 45.24 16.77 27.98 16.45'),
 ('BLOOM-1.7B', '15.44 16.75 852.65 18.26 387.98 17.06 26.76 16.88', '13.64 14.28 743.68 15.85 208.56 14.74 26.10 14.44')]:
    rows.extend((dict(model=m,benchmark=k,metric="perplexity",direction="lower"),v) for k,v in [("WikiText-2",a),("WikiText-103",b)])
table(7,"Table 2",[full]+methods("4"),rows,hardware="NVIDIA A100")
coverage("Tables 1–2. ADC width recorded separately from weight and activation precision. Other ablations and text pending.")
