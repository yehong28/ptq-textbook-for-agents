# 3VSa1Kx7HD  Under review as a conference paper at ICLR 2027

table(7, "Table 2", [
    {"method":"FP"},
    {"method":"RTN"},
    {"method":"GPTQ"},
    {"method":"Module-MSE"},
    {"method":"Module-L1"},
    {"method":"Relative-MSE"},
    {"method":"Cost-MSE"},
], [
    ({"model":"LeWM","benchmark":"PushT"}, "85.0 79.5 83.5 84.5 82.0 80.5 78.0"),
    ({"model":"LeWM","benchmark":"TwoRooms"}, "85.0 83.0 82.5 82.5 84.0 83.5 86.0"),
    ({"model":"LeWM","benchmark":"Reacher"}, "95.5 96.5 95.0 95.5 94.0 93.0 94.5"),
    ({"model":"LeWM","benchmark":"Cube"}, "65.0 68.0 66.0 65.0 67.5 67.0 67.5"),
    ({"model":"LeWM","benchmark":"Four tasks"}, "82.63 81.75 81.75 81.88 81.88 81.00 81.50"),
    ({"model":"DINO-WM","benchmark":"PushT"}, "76.5 7.0 61.0 76.0 71.5 73.0 22.0"),
    ({"model":"DINO-WM","benchmark":"TwoRooms"}, "99.5 67.5 100.0 100.0 100.0 100.0 100.0"),
    ({"model":"DINO-WM","benchmark":"Reacher"}, "88.5 25.0 85.5 84.0 85.5 82.0 69.0"),
    ({"model":"DINO-WM","benchmark":"Cube"}, "70.0 53.0 71.0 71.5 73.0 68.5 69.0"),
    ({"model":"DINO-WM","benchmark":"Four tasks"}, "83.63 38.13 79.38 82.88 82.50 80.88 65.00"),
    ({"model":"PLDM","benchmark":"PushT"}, "48.0 36.0 39.0 39.0 36.5 32.0 30.0"),
    ({"model":"PLDM","benchmark":"TwoRooms"}, "94.0 93.5 94.5 95.0 96.0 94.5 96.0"),
    ({"model":"PLDM","benchmark":"Reacher"}, "96.5 92.5 95.5 99.5 97.0 96.0 96.0"),
    ({"model":"PLDM","benchmark":"Cube"}, "54.5 57.5 58.5 59.5 58.0 56.0 58.0"),
    ({"model":"PLDM","benchmark":"Four tasks"}, "73.25 69.88 71.88 73.25 71.88 69.63 70.00"),
],
    metric="Closed-loop success rate",
    direction="higher",
    unit="%",
    protocol="200 episodes per task-level cell")

coverage("Table 2 includes all twelve model-task settings and per-model averages. The overall average, overlap summaries and adjacent-path ablations are omitted.")
