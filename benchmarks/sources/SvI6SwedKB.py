# ICLR | SvI6SwedKB

table(
    6, "Table 1",
    [
        {"metric": "Top-1","direction": "higher"},
        {"metric": "FLOPs saved","direction": "higher"},
    ],
    [
        ({"method": "Baseline","model": "ViT-B/32"}, "57.38 -"),
        ({"method": "LRA-EE","model": "ViT-B/32","notes": "Exit set {4, 6, 8, 10, 11}"}, "60.65±0.03 11.1±0.3"),
        ({"method": "Baseline","model": "ViT-B/16"}, "30.06 -"),
        ({"method": "LRA-EE","model": "ViT-B/16","notes": "Exit set {4, 8, 9, 11}"}, "34.33±0.08 14.5±0.2"),
        ({"method": "Baseline","model": "EVA-CLIP"}, "57.41 -"),
        ({"method": "LRA-EE","model": "EVA-CLIP","notes": "Exit set {4, . . . , 11}"}, "60.57±0.04 13.4±0.1"),
        ({"method": "Baseline","model": "ViT-L/14"}, "59.59 -"),
        ({"method": "LRA-EE","model": "ViT-L/14","notes": "Exit set [8, 23] \\ {17, 19}"}, "60.25±0.05 7.9±0.0"),
    ],
    benchmark="ImageNet-1K",
    split="Evaluation",
    format="INT8",
    unit="%",
    protocol="Mean ± standard deviation over three gate seeds",
)

table(
    6, "Table 2",
    [
        {"metric": "FLOPs saved","direction": "higher"},
        {"metric": "Top-1","direction": "higher"},
    ],
    [
        ({"method": "Full-depth INT8 baseline"}, "0.00 57.38"),
        ({"method": "CLS-EE (Teerapittayanon et al., 2016)"}, "0.00 57.38"),
        ({"method": "PABEE (Zhou et al., 2020)"}, "3.64 60.48"),
        ({"method": "AdaViT (Meng et al., 2022)"}, "13.50 58.50"),
        ({"method": "LRA-EE (ours)"}, "11.1 60.65"),
    ],
    benchmark="ImageNet-1K",
    split="Evaluation",
    format="INT8",
    unit="%",
    model="ViT-B/32",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6). Table 2 reports point estimates against the same frozen model. Delta columns, gate ablations and quadrant decomposition are omitted. Other tables, figures and appendix results remain outside this extraction.")
