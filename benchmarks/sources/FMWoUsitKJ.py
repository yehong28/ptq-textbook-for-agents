# FMWoUsitKJ  Under review as a conference paper at ICLR 2027

table(8, "Table 2", [
    {"benchmark":"GenEval Two Obj."},
    {"benchmark":"GenEval Position"},
    {"benchmark":"GenEval Color Attr."},
    {"benchmark":"GenEval Overall"},
    {"benchmark":"DPG-Bench Global"},
    {"benchmark":"DPG-Bench Relation"},
    {"benchmark":"DPG-Bench Overall"},
], [
    ({"model":"Infinity-2B","method":"Original","protocol":"KV budget 100%"}, "0.77 0.26 0.54 0.670 84.50 92.13 82.41"),
    ({"model":"Infinity-2B","method":"+ HeatKV","protocol":"KV budget 4%"}, "0.78 0.27 0.54 0.673 84.19 92.21 82.34"),
    ({"model":"Infinity-2B","method":"+ HorizonKV","protocol":"KV budget 4%"}, "0.78 0.26 0.55 0.675 84.19 92.40 82.26"),
    ({"model":"Infinity-2B","method":"+ HeatKV","protocol":"KV budget 1%"}, "0.78 0.27 0.54 0.668 84.80 92.98 81.55"),
    ({"model":"Infinity-2B","method":"+ HorizonKV","protocol":"KV budget 1%"}, "0.79 0.26 0.53 0.668 83.28 92.40 82.30"),
    ({"model":"Infinity-8B","method":"Original","protocol":"KV budget 100%"}, "0.95 0.58 0.76 0.820 86.02 94.41 86.27"),
    ({"model":"Infinity-8B","method":"+ HeatKV","protocol":"KV budget 4%"}, "0.95 0.57 0.74 0.820 85.71 94.45 86.15"),
    ({"model":"Infinity-8B","method":"+ HorizonKV","protocol":"KV budget 4%"}, "0.96 0.57 0.75 0.821 86.02 94.56 86.22"),
    ({"model":"Infinity-8B","method":"+ HeatKV","protocol":"KV budget 1%"}, "0.97 0.58 0.73 0.822 85.71 94.37 85.96"),
    ({"model":"Infinity-8B","method":"+ HorizonKV","protocol":"KV budget 1%"}, "0.96 0.57 0.75 0.822 86.02 94.60 86.08"),
],
    metric="Score",
    direction="higher")

coverage("Table 2 covers both Infinity models and all reported KV budgets. The separate MS-COCO consistency panel and analytical plots are omitted.")
