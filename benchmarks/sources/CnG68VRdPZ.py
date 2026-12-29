# CnG68VRdPZ  000

table(7, "Table 1", [
    {"metric":"AUC","direction":"higher"},
    {"metric":"EER","direction":"lower"},
    {"metric":"ACC","direction":"higher"},
    {"metric":"mAP","direction":"higher"},
    {"metric":"CF1","direction":"higher"},
    {"metric":"OF1","direction":"higher"},
    {"metric":"mIoU","direction":"higher"},
    {"metric":"mIoU50","direction":"higher"},
    {"metric":"mIoU75","direction":"higher"},
    {"metric":"Prec.","direction":"higher"},
    {"metric":"Recall","direction":"higher"},
    {"metric":"F1","direction":"higher"},
], [
    ({"model":"CLIP","method":"CLIP (Radford et al., 2021)"}, "83.22 24.61 76.40 66.00 59.52 62.31 49.51 50.03 38.79 58.12 22.11 32.03"),
    ({"model":"ViLT","method":"ViLT (Kim et al., 2021)"}, "85.16 22.88 78.38 72.37 66.14 66.00 59.32 65.18 48.10 66.48 49.88 57.00"),
    ({"model":"HAMMER","method":"HAMMER (Shao et al., 2023)"}, "93.19 14.10 86.39 86.22 79.37 80.37 76.45 83.75 76.06 75.01 68.02 71.35"),
    ({"model":"HAMMER++","method":"HAMMER++ (Shao et al., 2024)"}, "93.33 14.06 86.66 86.41 79.73 80.71 76.46 83.77 76.03 73.05 72.14 72.59"),
    ({"model":"ViKI","method":"ViKI (Li et al., 2024)"}, "93.51 13.87 86.67 86.58 81.07 80.10 76.51 83.95 75.77 77.79 66.06 72.44"),
    ({"model":"UFAFormer","method":"UFAFormer (Liu et al., 2025)"}, "93.81 13.60 86.80 87.85 80.31 81.48 78.33 85.39 79.20 73.35 70.73 72.02"),
    ({"model":"ASAP","method":"ASAP (Zhang et al., 2025)"}, "94.38 12.73 87.71 88.53 81.72 82.89 77.35 84.75 76.54 79.38 73.86 76.52"),
    ({"model":"SAFE-Align","method":"SAFE-Align (Ours)"}, "95.63 11.62 88.74 89.63 83.69 84.88 77.53 91.73 76.38 76.45 74.48 75.73"),
],
    benchmark="DGM4",
    notes="The method discretizes alignment scores. Weight precision is not varied.")

table(7, "Table 2", [
    {"metric":"AUC","direction":"higher"},
    {"metric":"EER","direction":"lower"},
    {"metric":"ACC","direction":"higher"},
    {"metric":"mAP","direction":"higher"},
    {"metric":"CF1","direction":"higher"},
    {"metric":"OF1","direction":"higher"},
    {"metric":"mIoU","direction":"higher"},
    {"metric":"mIoU50","direction":"higher"},
    {"metric":"mIoU75","direction":"higher"},
    {"metric":"Prec.","direction":"higher"},
    {"metric":"Recall","direction":"higher"},
    {"metric":"F1","direction":"higher"},
], [
    ({"method":"Full model"}, "95.63 11.62 88.74 89.63 83.69 84.88 77.53 91.73 76.38 76.45 74.48 75.73"),
    ({"method":"w/o global alignment"}, "94.25 12.07 87.81 88.69 82.64 83.63 76.52 90.11 74.57 75.46 74.46 74.96"),
    ({"method":"w/o evidence fusion"}, "93.96 12.67 87.59 87.53 82.50 83.38 76.50 89.99 73.03 75.63 74.47 75.05"),
    ({"method":"w/o fine-grained alignment"}, "94.96 11.92 87.75 88.73 82.77 83.97 76.99 90.21 74.58 75.84 74.47 75.15"),
    ({"method":"w/o expert locator"}, "94.88 12.11 87.66 88.17 82.38 83.78 75.81 89.59 73.56 75.62 74.45 75.03"),
],
    benchmark="DGM4",
    notes="The method discretizes alignment scores. Weight precision is not varied.",
    model="SAFE-Align")

coverage("DGM4 comparison and component ablation in Tables 1 and 2. The class-wise plot is excluded.")
