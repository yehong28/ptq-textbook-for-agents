# Q317  Entropy-Driven Mixed-Precision Quantization for Deep Network Design

table(8, "Table 3", [
    {"metric":"Model size","direction":"lower","unit":"MB"},
    {"metric":"BitOps","direction":"lower","unit":"G"},
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
], [
    ({"model":"MBV2 [28]","method":"MBV2 [28]","format":"8-bit","protocol":"Design cost -"}, "3.4 19.2 71.9"),
    ({"model":"MBV2 [28]","method":"MBV2 [28]","format":"4-bit","protocol":"Design cost -"}, "2.3 7.0 68.9"),
    ({"model":"MBV2+HAQ [34]","method":"MBV2+HAQ [34]","format":"mixed","protocol":"Design cost 96N"}, "- - 71.9"),
    ({"model":"DNAS [36]","method":"DNAS [36]","format":"mixed","protocol":"Design cost 300N"}, "- 57.3 74.0"),
    ({"model":"SPOS [11]","method":"SPOS [11]","format":"mixed","protocol":"Design cost 288+24N"}, "- 51.9 74.6"),
    ({"model":"APQ [35]","method":"APQ [35]","format":"mixed","protocol":"Design cost 2400+0.5N, 16.5 G BitOps"}, "- 16.5 74.1"),
    ({"model":"APQ [35]","method":"APQ [35]","format":"mixed","protocol":"Design cost 2400+0.5N, 23.6 G BitOps"}, "- 23.6 75.1"),
    ({"model":"Ours-19.2G","method":"Ours-19.2G","format":"mixed","protocol":"Design cost 0.5N"}, "3.2 18.8 74.8"),
    ({"model":"Ours-7.0G","method":"Ours-7.0G","format":"mixed","protocol":"Design cost 0.5N"}, "2.2 6.9 70.8"),
],
    benchmark="ImageNet")

coverage("Table 3 includes ImageNet accuracy, model size and BitOps. Search emissions, hardware studies and face detection results are omitted.")
