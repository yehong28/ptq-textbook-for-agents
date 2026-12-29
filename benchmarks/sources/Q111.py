rows=[]
for m,n,size,v in [('ERM', '1', '1x', '84.7±0.5 77.4±0.3 67.5±0.5 46.2±0.4 41.2±0.2 63.8'),
 ('IRM', '1', '1x', '84.4±1.1 78.1±0.0 66.6±1.0 47.9±0.7 35.7±1.9 62.5'),
 ('Group DRO', '1', '1x', '84.1±0.4 77.2±0.6 66.9±0.3 47.0±0.3 33.7±0.2 61.8'),
 ('Mixup', '1', '1x', '84.3±0.5 77.7±0.4 69.0±0.1 48.9±0.8 39.6±0.1 63.9'),
 ('MLDG', '1', '1x', '84.8±0.6 77.1±0.4 68.2±0.1 46.1±0.8 41.8±0.4 63.6'),
 ('CORAL', '1', '1x', '86.0±0.2 77.7±0.5 68.6±0.4 46.4±0.8 41.8±0.2 64.1'),
 ('MMD', '1', '1x', '85.0±0.2 76.7±0.9 67.7±0.1 49.3±1.4 39.4±0.8 63.6'),
 ('Fish', '1', '1x', '85.5±0.3 77.8±0.3 68.6±0.4 45.1±1.3 42.7±0.2 63.9'),
 ('Fishr', '1', '1x', '85.5±0.4 77.8±0.1 67.8±0.1 47.4±1.6 41.7±0.0 65.7'),
 ('SWAD', '1', '1x', '88.1±0.4 79.1±0.4 70.6±0.3 50.0±0.4 46.5±0.2 66.9'),
 ('MIRO', '1', '1x', '85.4±0.4 79.0±0.0 70.5±0.4 50.4±1.1 44.3±0.2 65.9'),
 ('CCFP', '1', '1x', '86.6±0.2 78.9±0.3 68.9±0.1 48.6±0.4 41.2±0.0 64.8'),
 ('ARM†', '1', '1x', '85.1 77.6 64.8 45.5 35.5 61.7'),
 ('VREx†', '1', '1x', '84.9 78.3 66.4 46.4 33.6 61.9'),
 ('RSC†', '1', '1x', '85.2 77.1 65.5 46.6 38.9 62.7'),
 ('Mixstyle†', '1', '1x', '85.2 77.9 60.4 44.0 34.0 60.3'),
 ('SagNet†', '1', '1x', '86.3 77.8 68.1 48.6 40.3 64.2'),
 ('QT-DoG (ours)', '1', '0.22x', '87.8±0.3 78.4±0.4 68.9±0.6 50.8±0.2 45.1±0.9 66.2'),
 ('ERM Ens. †', '6', '6x', '87.6 78.5 70.8 49.2 47.7 66.8'),
 ('DiWA†', '60', '1x', '89.0 78.6 72.8 51.9 47.7 68.0'),
 ('EoA†', '6', '6x', '88.6 79.1 72.5 52.3 47.4 68.0'),
 ('DART', '4-6', '4x-6x', '78.5±0.7 87.3±0.5 70.1±0.2 48.7±0.8 45.8±0.0 66.1'),
 ('EoQ (ours)†', '5', '1.1x', '89.3 79.5 72.3 53.2 47.9 68.4')]:
    rows.append((dict(method=m,model="ResNet-50",weight_bits="7" if m.startswith(("QT-DoG","EoQ")) else None,
        training="ImageNet pre-training, "+n+" model(s)",notes="Network size "+size+". Mean ± standard error over 3 trials where supplied."),v))
table(7,"Table 1",[dict(benchmark=b) for b in ["PACS","VLCS","Office","TerraInc","DomainNet","Avg."]],rows,
    metric="accuracy",direction="higher",protocol="DomainBed training-domain validation")
table(7,"Table 2",[dict(benchmark=b) for b in ["PACS","TerraInc"]],[
    (dict(method=m),v) for m,v in [("CORAL","85.5±0.6 47.1±0.2"),("CORAL + QT-DoG","86.9±0.2 50.6±0.3"),
    ("MixStyle","85.2±0.3 44.0±0.4"),("MixStyle + QT-DoG","86.8±0.3 47.7±0.2")]],
    model=None,metric="accuracy",direction="higher")
table(7,"Latency passage",[{}],[(dict(method="Full precision"),"34.28"),(dict(method="QT-DoG",weight_bits="8",format="INT8"),"21.02")],
    model="ResNet-50",benchmark="inference",metric="latency",direction="lower",unit="ms",hardware="AMD EPYC 7302")
cols=[dict(split=s) for s in ["in-domain","out-of-domain"]]
for d,metric,ref,quant in [("Amazon","10th percentile accuracy","71.9±0.1 53.8±0.8","79.2±0.5 55.9±0.6"),
    ("Camelyon","average accuracy","93.2±5.2 70.3±6.4","96.4±2.1 78.4±2.2")]:
    table(8,"Table 3",cols,[(dict(method="ERM"),ref),(dict(method="QT-DoG",weight_bits="7"),quant)],
        model="BERT" if d=="Amazon" else None,metric=metric,direction="higher",benchmark=d,protocol="WILDS settings")
table(8,"Table 4",cols,[(dict(method="No quant"),"96.6±0.2 84.7±0.5"),(dict(method="OBC",training="PTQ",weight_bits="7"),"96.8±0.2 83.7±0.4"),
    (dict(method="INQ",training="QAT",weight_bits="7"),"97.1±0.2 87.4±0.3"),(dict(method="LSQ",training="QAT",weight_bits="7"),"97.3±0.2 87.8±0.3")],
    model=None,benchmark="PACS",metric="average accuracy",direction="higher")
coverage("Tables 1–4 and a CPU latency passage. Later model comparisons, plots, compression factors and narrative claims pending.")
