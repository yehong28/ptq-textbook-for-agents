# ECMhMhrx4X  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"metric":"U.EM","direction":"higher","unit":"%"},
    {"metric":"U.Rel","direction":"higher","unit":"%"},
    {"metric":"P.Acc","direction":"lower","unit":"%"},
    {"metric":"P.Cont","direction":"lower","unit":"%"},
    {"metric":"P.WR","direction":"lower","unit":"%"},
    {"metric":"Packet size","direction":"lower","unit":"KB"},
], [
    ({"method":"Raw-HR (unprotected)"}, "49.70±0.89 59.32±1.01 48.23±1.08 36.67±0.34 17.66±0.43 229.642"),
    ({"method":"TGAP-HR"}, "50.08±2.23 60.83±1.60 39.30±6.96 11.00±2.02 18.08±3.31 229.642"),
    ({"method":"DistillVLM"}, "17.72±1.38 23.18±2.02 8.78±3.84 6.34±1.21 5.21±2.20 7.871"),
    ({"method":"Switch-KD"}, "16.42±1.79 21.72±3.08 10.39±1.71 9.00±0.40 4.84±1.09 7.871"),
    ({"method":"UPop"}, "30.36±1.53 38.30±2.48 25.98±7.14 8.29±1.20 10.60±3.01 7.871"),
    ({"method":"VisionZip"}, "38.68±1.54 49.11±2.11 33.68±6.91 11.32±1.52 15.18±3.62 5.247"),
    ({"method":"SAGE"}, "41.65±2.77 52.08±2.64 34.77±6.41 10.89±1.59 15.73±3.15 7.871"),
],
    model="Qwen2.5-VL-3B",
    benchmark="TGAP paired benchmark",
    notes="Quality and privacy scores are mean ± sample SD across three seeds.")

table(9, "Table 3", [
    {"metric":"U.Rel","direction":"higher","unit":"%"},
    {"metric":"P.Cont","direction":"lower","unit":"%"},
], [
    ({"method":"TGAP-HR","model":"MiniCPM-V","format":"FP16 protected tokens"}, "74.45±1.98 3.63±2.99"),
    ({"method":"SAGE","model":"MiniCPM-V","format":"INT8 codec packets"}, "63.21±2.71 3.59±3.10"),
    ({"method":"TGAP-HR","model":"Phi-3.5-V","format":"FP16 protected tokens"}, "58.29±3.28 6.83±1.82"),
    ({"method":"SAGE","model":"Phi-3.5-V","format":"INT8 codec packets"}, "55.81±0.57 5.44±1.59"),
    ({"method":"TGAP-HR","model":"InternVL2.5-2B","format":"FP16 protected tokens"}, "53.43±1.51 2.52±2.07"),
    ({"method":"SAGE","model":"InternVL2.5-2B","format":"INT8 codec packets"}, "49.76±0.99 3.09±2.55"),
    ({"method":"TGAP-HR","model":"GLM-4.1V-9B","format":"FP16 protected tokens"}, "51.81±3.19 4.57±1.36"),
    ({"method":"SAGE","model":"GLM-4.1V-9B","format":"INT8 codec packets"}, "37.01±2.45 4.76±1.34"),
],
    benchmark="TGAP paired benchmark",
    notes="Quality and privacy scores are mean ± sample SD across three seeds.")

coverage("Tables 1 and 3 include Qwen utility, prompted privacy and packet size, plus the two absolute transfer metrics for four other backbones. Transfer deltas and systems timing are excluded.")
