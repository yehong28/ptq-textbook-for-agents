def cols(upper):
    return [dict(protocol="Critical category "+c,effective_bits=b) for b in ("4",upper) for c in ("Person","Animal","Indoor")]
cfg=dict(direction="higher",training="QAT, STE, 50 epochs, learning rate 1e-5",
    notes="Nominal bit budget. Mixed-precision ILP selects 3–8 bits per layer. Normalization and softmax remain full precision (p. 8).")
for model,(methods,block) in zip(["DETR-R50","DETR-R101","DAB DETR-R50","Deformable DETR-R50"],[(['Uniform', 'HAWQ-V2', 'Fisher-Overall', 'Fisher-Critical'],
  ['34.6 37.2 39.6 37.3 40.0 42.4',
   '35.31±0.05 37.90±0.16 40.20±0.18 37.29±0.04 40.20±0.06 42.60±0.06',
   '35.35±0.04 37.96±0.17 40.20±0.17 37.58±0.11 40.74±0.07 43.10±0.08',
   '35.56±0.08 38.10±0.09 40.33±0.04 37.73±0.02 40.86±0.06 43.26±0.07']),
 (['Fisher-Overall', 'Fisher-Critical'], ['36.36 39.30 41.70 39.1 42.0 44.4', '36.42 39.23 41.80 39.2 42.5 44.9']),
 (['Uniform', 'HAWQ-V2', 'Fisher-Overall', 'Fisher-Critical'],
  ['22.32±0.01 25.68±0.01 27.60±0.01 26.24±0.02 29.76±0.01 31.88±0.01',
   '8.26±0.00 11.66±0.00 12.80±0.00 19.10±0.00 19.90±0.00 21.60±0.00',
   '22.82±0.01 27.02±0.00 28.96±0.00 26.06±0.01 29.20±0.01 31.32±0.00',
   '23.18±0.00 27.86±0.22 27.98±0.00 26.38±0.00 29.28±0.00 31.88±0.20']),
 (['Uniform', 'Fisher-Overall', 'Fisher-Critical'],
  ['28.9 32.8 34.3 46.0 49.1 51.4', '42.7 46.2 48.4 46.3 49.5 51.8', '43.1 46.3 48.8 46.6 49.5 52.0'])]):
    table(8,"Table 3",cols("6"),[
        (dict(method=m,calibration="All training data for Fisher trace" if m.startswith("Fisher") else
              "1,000 sampled training images for Hessian" if m=="HAWQ-V2" else None),v)
        for m,v in zip(methods,block)
    ],benchmark="COCO detection",metric="Critical mAP",model=model,**cfg)
table(8,"Table 4",cols("5"),[(dict(method=m),v) for m,v in zip(["Uniform","Fisher-Overall","Fisher-Critical"],['8.5 8.9 11.4 12.4 13.7 16.0', '16.64 18.79 21.60 23.80 24.00 26.70', '16.68 19.05 21.69 23.85 24.15 26.87'])],
    benchmark="COCO panoptic",metric="Critical mAP box",model="Segm. DETR-R50",**cfg)
coverage("Tables 3–4, p. 8, critical-category results. Earlier category tables, QAT objective ablations and plots remain untranscribed.")
