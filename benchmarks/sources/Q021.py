# ActNN: Reducing Training Memory Footprint via 2-Bit Activation Compressed Training
table(8,"Table 3",[dict(activation_bits=x) for x in ["32","4","3","2","1.5","1.25"]],[
    (dict(method="FP"), "77.1 N/A N/A N/A N/A N/A"),
    (dict(method="BLPA"), "N/A 76.6 Div. Div. N/A N/A"),
    (dict(method="ActNN (L2)"), "N/A - 77.4 0.1 N/A N/A"),
    (dict(method="ActNN (L2.5)"), "N/A - - 77.1 75.9 75.1"),
    (dict(method="ActNN (L3)"), "N/A - - 76.9 76.4 75.9"),
],model="ResNet-50",benchmark="ImageNet",metric="Validation accuracy",unit="%",direction="higher",
    notes="Saved activations during training. Div. denotes divergence.")
table(8,"Table 4",[dict(metric="Validation accuracy")],[
    (dict(method="FP",activation_bits="32"), "77.1"),
    (dict(method="AMP",activation_bits="16"), "77.3"),
    (dict(method="ActNN (L2) + AMP",activation_bits="4"), "77.1"),
    (dict(method="ActNN (L3) + AMP",activation_bits="2"), "76.9"),
],model="ResNet-50",benchmark="ImageNet",unit="%",direction="higher",notes="Average bits per saved activation.")
table(9,"Table 7",[{}],[
    (dict(model="HRNet",method="FP",benchmark="Cityscapes",metric="mIoU",activation_bits="32",training="Batch 8"), "80.65"),
    (dict(model="HRNet",method="ActNN (L3)",benchmark="Cityscapes",metric="mIoU",activation_bits="2",training="Batch 8"), "81.02"),
    (dict(model="HRNet",method="ActNN (L3)",benchmark="Cityscapes",metric="mIoU",activation_bits="2",training="Batch 160"), "80.31"),
    (dict(model="Dilation8",method="FP",benchmark="Cityscapes",metric="mIoU",activation_bits="32",training="Batch 8"), "73.61"),
    (dict(model="Dilation8",method="ActNN (L3)",benchmark="Cityscapes",metric="mIoU",activation_bits="2",training="Batch 8"), "72.92"),
    (dict(model="Dilation8",method="ActNN (L3)",benchmark="Cityscapes",metric="mIoU",activation_bits="2",training="Batch 160"), "75.85"),
    (dict(model="FPN",method="FP",benchmark="Cityscapes",metric="mIoU",activation_bits="32",training="Batch 8"), "74.52"),
    (dict(model="FPN",method="ActNN (L3)",benchmark="Cityscapes",metric="mIoU",activation_bits="2",training="Batch 8"), "74.18"),
    (dict(model="FPN",method="ActNN (L3)",benchmark="Cityscapes",metric="mIoU",activation_bits="2",training="Batch 160"), "75.98"),
    (dict(model="RetinaNet",method="FP",benchmark="COCO",metric="AP",activation_bits="32",training="Batch 16"), "36.5"),
    (dict(model="RetinaNet",method="ActNN (L3)",benchmark="COCO",metric="AP",activation_bits="2",training="Batch 16"), "36.2"),
    (dict(model="RetinaNet",method="ActNN (L3)",benchmark="COCO",metric="AP",activation_bits="2",training="Batch 80"), "36.0"),
],direction="higher",notes="Precision refers to saved activations.")
table(9,"Table 8",[{}],[
    (dict(model="MoCov2",method="FP",activation_bits="32",training="Batch 256 on 8 GPUs"), "67.69"),
    (dict(model="MoCov2",method="ActNN (L3)",activation_bits="2",training="Batch 512 on 2 GPUs"), "67.25"),
    (dict(model="BYOL",method="FP",activation_bits="32",training="Batch 256 on 8 GPUs"), "72.35"),
    (dict(model="BYOL",method="ActNN (L3)",activation_bits="2",training="Batch 1024 on 8 GPUs"), "72.65"),
],benchmark="ImageNet",metric="Validation accuracy",unit="%",direction="higher",notes="Self-supervised learning with compressed saved activations.")
coverage("Tables 3, 4, 7 and 8. Omits other systems and accuracy experiments.")
