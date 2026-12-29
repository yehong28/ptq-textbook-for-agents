def config(m,b):
    if m=="FP32":return dict(method=m,format=m,weight_bits="32",activation_bits="32")
    d=dict(method=m.rstrip("*†"),weight_bits=b,activation_bits=b,format="INT"+b)
    if b=="4":d.update(mixed_precision="First and last layers 8-bit. Per-channel weights.")
    if m.endswith("*"):d.update(notes="Implemented from the paper")
    if m.endswith("†"):d.update(notes="Numbers from the original paper, authors could not reproduce them")
    if "AdaQuant" in m:d.update(calibration="1000 training samples")
    return d
table(7,"Table 2",[dict(model=m) for m in ["RN-18","RN-34","RN-50","RN-101","RNext-50","Inc-V3"]],
    [(config(m,"4"),v) for m,v in [('ACIQ*', '64.5% 69.1% 68.1% 68.1% 68.6% 60.4% '),
 ('DFQ*', '57.1% 59.4% 64.5% 64.6% 65.5% 58.2% '),
 ('BRECQ†', '69.6% N/A 75.05% N/A N/A N/A '),
 ('AdaQuant', '67.4% 70.3% 73.7% 74.4% 74.0% 72.6% '),
 ('Sequential-AdaQuant', '69.4% 71.7% 75.1% 75.5% 75.6% 73.4% '),
 ('Block-Sequential-AdaQuant', '69.6% 73.2% 75.9% 76.4% 76.6% 74.5% '),
 ('FP32', '71.97% 73.3% 77.2% 77.3% 79.22% 77.4% ')]],metric="top-1 accuracy",benchmark="ImageNet",unit="%",direction="higher")
table(7,"Table 3",[dict(model="MobileNet V2",benchmark="ImageNet",metric="top-1 accuracy"),dict(model="BERT-Base",benchmark="SQuAD",benchmark_version="1.1",metric="F1")],
    [(config(m,"8"),v) for m,v in [("min-max","70.9% 87.83%"),("DFQ","71.2% N/A"),("ZeroQ","72.91% N/A"),("AdaQuant","73.03% 88.35%"),
        ("Seq-AdaQuant","72.94% 88.45%"),("Block Seq-AdaQuant","72.96% 88.7%"),("FP32","73.03% 88.81%")]],unit="%",direction="higher")
coverage("Tables 2–3 including unavailable comparisons. Other results, plots and prose remain to check.")
