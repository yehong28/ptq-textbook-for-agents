# ICLR | bXrCVJ6zzg

table(
    6, "Table 1",
    [
        {"metric": "CRPS sum","direction": "lower","benchmark": "Electricity"},
        {"metric": "NRMSE sum","direction": "lower","benchmark": "Electricity"},
        {"metric": "CRPS sum","direction": "lower","benchmark": "Solar"},
        {"metric": "NRMSE sum","direction": "lower","benchmark": "Solar"},
        {"metric": "CRPS sum","direction": "lower","benchmark": "Traffic"},
        {"metric": "NRMSE sum","direction": "lower","benchmark": "Traffic"},
        {"metric": "CRPS sum","direction": "lower","benchmark": "Taxi"},
        {"metric": "NRMSE sum","direction": "lower","benchmark": "Taxi"},
        {"metric": "CRPS sum","direction": "lower","benchmark": "Wikipedia"},
        {"metric": "NRMSE sum","direction": "lower","benchmark": "Wikipedia"},
    ],
    [
        ({"model": "TimeGrad (2021)","method": "TimeGrad (2021)","protocol": "48 Steps"}, "0.031 0.044 0.324 0.736 0.043 0.072 0.252 0.334 0.082 0.105"),
        ({"model": "CSDI (2021)","method": "CSDI (2021)","protocol": "48 Steps"}, "0.029 0.050 0.328 0.742 - - - - - -"),
        ({"model": "TSDiff (2023)","method": "TSDiff (2023)","protocol": "48 Steps"}, "0.036 0.057 0.324 0.731 0.057 0.070 0.243 0.330 0.079 0.091"),
        ({"model": "MG-TSD (2024)","method": "MG-TSD (2024)","protocol": "48 Steps"}, "0.024 0.038 0.328 0.737 0.042 0.067 0.217 0.327 0.071 0.096"),
        ({"model": "FlowTime (2025)","method": "FlowTime (2025)","protocol": "48 Steps"}, "0.033 0.052 0.321 0.729 0.054 0.077 0.419 0.514 0.091 0.115"),
        ({"model": "DyDiff (2025)","method": "DyDiff (2025)","protocol": "48 Steps"}, "0.027 0.043 0.323 0.724 0.043 0.064 0.196 0.313 0.070 0.097"),
        ({"model": "NsDiff (2025)","method": "NsDiff (2025)","protocol": "48 Steps"}, "0.025 0.040 0.311 0.703 0.040 0.061 0.182 0.299 0.074 0.094"),
        ({"model": "TSFlow (2025)","method": "TSFlow (2025)","protocol": "48 Steps"}, "0.015 0.036 0.289 0.681 0.038 0.064 0.184 0.294 0.065 0.107"),
        ({"model": "ProtoFlow-G","method": "ProtoFlow-G","protocol": "48 Steps"}, "0.014 0.031 0.301 0.689 0.035 0.057 0.153 0.279 0.067 0.118"),
        ({"model": "ProtoFlow (ours)","method": "ProtoFlow (ours)","protocol": "48 Steps"}, "0.013 0.028 0.275 0.626 0.041 0.066 0.150 0.272 0.063 0.091"),
        ({"model": "TimeGrad (2021)","method": "TimeGrad (2021)","protocol": "96 Steps"}, "0.039 0.047 0.347 0.749 0.046 0.079 0.369 0.454 0.109 0.138"),
        ({"model": "CSDI (2021)","method": "CSDI (2021)","protocol": "96 Steps"}, "0.047 0.044 0.330 0.753 - - - - - -"),
        ({"model": "TSDiff (2023)","method": "TSDiff (2023)","protocol": "96 Steps"}, "0.039 0.048 0.336 0.748 0.063 0.076 0.338 0.419 0.113 0.135"),
        ({"model": "MG-TSD (2024)","method": "MG-TSD (2024)","protocol": "96 Steps"}, "0.043 0.044 0.349 0.762 0.047 0.072 0.274 0.364 0.094 0.126"),
        ({"model": "FlowTime (2025)","method": "FlowTime (2025)","protocol": "96 Steps"}, "0.048 0.059 0.328 0.751 0.069 0.083 0.474 0.576 0.135 0.163"),
        ({"model": "DyDiff (2025)","method": "DyDiff (2025)","protocol": "96 Steps"}, "0.036 0.052 0.334 0.745 0.056 0.079 0.247 0.324 0.101 0.109"),
        ({"model": "NsDiff (2025)","method": "NsDiff (2025)","protocol": "96 Steps"}, "0.033 0.047 0.309 0.714 0.047 0.069 0.236 0.312 0.099 0.107"),
        ({"model": "TSFlow (2025)","method": "TSFlow (2025)","protocol": "96 Steps"}, "0.025 0.044 0.299 0.703 0.044 0.068 0.212 0.346 0.103 0.136"),
        ({"model": "ProtoFlow-G","method": "ProtoFlow-G","protocol": "96 Steps"}, "0.019 0.037 0.305 0.717 0.036 0.058 0.159 0.287 0.096 0.114"),
        ({"model": "ProtoFlow (ours)","method": "ProtoFlow (ours)","protocol": "96 Steps"}, "0.015 0.022 0.284 0.638 0.034 0.054 0.157 0.281 0.092 0.101"),
    ],
    notes="Dashes mark out-of-memory failures.",
)

coverage("Extracted Table 1 (p. 6). Forecast comparisons across five datasets and two horizons. Additional ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
