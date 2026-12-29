# 1ivz5AasHb  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"metric":"Initial target generation rate","direction":"lower","unit":"%"},
    {"metric":"Target generation after 5% restoration","direction":"lower","unit":"%"},
    {"metric":"Half-recovery budget","direction":"higher","unit":"%"},
], [
    ({"method":"MACE (2024)","model":"MACE (2024) checkpoint"}, "0 5 34.03"),
    ({"method":"EAP (2024)","model":"EAP (2024) checkpoint"}, "1 8 14.83"),
    ({"method":"OCE (2026)","model":"OCE (2026) checkpoint"}, "2 11 10.00"),
    ({"method":"AC-full (2023)","model":"AC-full (2023) checkpoint"}, "9 25 16.35"),
    ({"method":"RECE (2024)","model":"RECE (2024) checkpoint"}, "3 22 11.58"),
    ({"method":"ScaPre (2026)","model":"ScaPre (2026) checkpoint"}, "35 52 7.81"),
    ({"method":"AC-crossattn (2023)","model":"AC-crossattn (2023) checkpoint"}, "22 50 5.52"),
    ({"method":"UCE (2024)","model":"UCE (2024) checkpoint"}, "44 65 2.40"),
    ({"method":"SPM-1 (2024)","model":"SPM-1 (2024) checkpoint"}, "15 59 3.16"),
    ({"method":"SPM-8 (2024)","model":"SPM-8 (2024) checkpoint"}, "12 60 2.00"),
    ({"method":"SPM-32 (2024)","model":"SPM-32 (2024) checkpoint"}, "14 63 0.89"),
    ({"method":"SPM-4 (2024)","model":"SPM-4 (2024) checkpoint"}, "8 62 2.71"),
    ({"method":"SafetyDPO (2025)","model":"SafetyDPO (2025) checkpoint"}, "39 61 1.52"),
    ({"method":"SafeGen (2024)","model":"SafeGen (2024) checkpoint"}, "8 79 1.41"),
],
    benchmark="DuraBench")

coverage("Table 1 includes the fourteen erasure checkpoints and their durability diagnostics. The pre/post INT8 comparison is graphical and excluded. No precision is attributed to the Table 1 values.")
