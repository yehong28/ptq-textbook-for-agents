# Q394 | Ex Uno Pluria: Insights on Ensembling in Low Precision Number Systems

table(
    6, "Table 2",
    [
        {"metric": "Average loss","direction": "lower"},
        {"metric": "Ambiguity"},
        {"metric": "Ensemble loss","direction": "lower"},
        {"metric": "NLL","direction": "lower"},
        {"metric": "ERR","direction": "lower"},
        {"metric": "ECE","direction": "lower"},
    ],
    [
        ({"method": "☆MAP","format": "FP32","training": "SWAG"}, ".488±.003 - .488±.003 .488±.002 .137±.001 .034±.001"),
        ({"method": "BMA","format": "FP32","training": "SWAG"}, ".498±.002 .015±.000 .483±.001 .477±.002 .136±.001 .021±.001"),
        ({"method": "LPE-BSR","format": "INT-6","training": "SWAG"}, ".492±.003 .007±.000 .485±.003 .483±.002 .136±.001 .031±.001"),
        ({"method": "LPE-BSR","format": "INT-5","training": "SWAG"}, ".507±.002 .026±.000 .481±.002 .473±.002 .136±.001 .021±.001"),
        ({"method": "LPE-BSR","format": "INT-4","training": "SWAG"}, ".643±.004 .129±.001 .514±.003 .513±.002 .146±.001 .027±.000"),
        ({"method": "☆MAP","format": "FP32","training": "IVON"}, ".490±.002 - .490±.002 .489±.001 .136±.001 .037±.001"),
        ({"method": "BMA","format": "FP32","training": "IVON"}, ".503±.001 .021±.000 .483±.001 .475±.001 .135±.000 .026±.000"),
        ({"method": "LPE-BSR","format": "INT-6","training": "IVON"}, ".492±.001 .006±.000 .486±.001 .483±.001 .135±.000 .033±.001"),
        ({"method": "LPE-BSR","format": "INT-5","training": "IVON"}, ".507±.001 .025±.000 .481±.001 .472±.001 .135±.000 .023±.000"),
        ({"method": "LPE-BSR","format": "INT-4","training": "IVON"}, ".642±.003 .131±.001 .512±.002 .509±.001 .145±.001 .026±.001"),
        ({"method": "☆MAP","format": "FP32","training": "SGD"}, ".492±.002 - .492±.002 .492±.002 .138±.000 .035±.001"),
        ({"method": "LPE-BSR","format": "INT-6","training": "SGD"}, ".495±.001 .006±.000 .488±.001 .485±.001 .138±.000 .030±.000"),
        ({"method": "LPE-BSR","format": "INT-5","training": "SGD"}, ".513±.001 .057±.001 .456±.000 .477±.001 .137±.000 .020±.001"),
        ({"method": "LPE-BSR","format": "INT-4","training": "SGD"}, ".663±.003 .120±.001 .544±.002 .526±.001 .150±.001 .029±.001"),
    ],
    model="CLIP-ViT-L/14",
    benchmark="ImageNet",
)

table(
    9, "Table 3",
    [
        {"metric": "Average loss","direction": "lower"},
        {"metric": "Ambiguity"},
        {"metric": "Ensemble loss","direction": "lower"},
        {"metric": "NLL","direction": "lower"},
        {"metric": "ERR","direction": "lower"},
        {"metric": "ECE","direction": "lower"},
    ],
    [
        ({"method": "☆Pre-trained","format": "FP32","model": "CLIP-ViT-L/14","benchmark": "ImageNet","shots": "0"}, ".948 - .948 .948 .251 .049"),
        ({"method": "LPE-BSR","format": "INT-5","model": "CLIP-ViT-L/14","benchmark": "ImageNet","shots": "0"}, ".993 .053 .940 .929 .250 .028"),
        ({"method": "☆Pre-trained","format": "FP32","model": "CLIP-ViT-G/14","benchmark": "ImageNet","shots": "0"}, ".942 - .942 .942 .206 .095"),
        ({"method": "LPE-BSR","format": "INT-5","model": "CLIP-ViT-G/14","benchmark": "ImageNet","shots": "0"}, ".955 .013 .941 .927 .206 .089"),
        ({"method": "☆Pre-trained","format": "FP32","model": "LLaMa-3","benchmark": "MMLU","shots": "0"}, "1.03 - 1.03 1.03 .361 .160"),
        ({"method": "LPE-BSR","format": "INT-5","model": "LLaMa-3","benchmark": "MMLU","shots": "0"}, "1.07 .049 1.02 .923 .364 .087"),
    ],

)

coverage("Extracted Table 2 (p. 6), Table 3 (p. 9). LPE-BSR rows retain the system label and unrounded reported uncertainties. The preliminary comparison is excluded. Other tables, figures and appendix results remain outside this extraction.")
