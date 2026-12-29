# ICLR | qSAFcuWbeQ

table(
    5, "Table 1",
    [
        {"metric": "D64/base"},
        {"metric": "D128/base"},
    ],
    [
        ({"method": "TRACEKV","checkpoint": "Affine K4V2","model": "Qwen3-4B and DeepSeek-R1-Distill-Llama-8B","protocol": "Length 1024, build/select H32/H32","notes": "Observed max 1.000@64, functional guard 6/8 cells."}, "0.748 -"),
        ({"method": "TRACEKV","checkpoint": "Affine K4V2","model": "Qwen3-4B and DeepSeek-R1-Distill-Llama-8B","protocol": "Length 2048, build/select H32/H32","notes": "Observed max 0.853@64, functional guard 8/8 cells."}, "0.738 -"),
        ({"method": "TRACEKV","checkpoint": "Affine K4V2","model": "Qwen3-4B and DeepSeek-R1-Distill-Llama-8B","protocol": "Length 4096, build/select H32/H32","notes": "Observed max 0.842@64, functional guard 7/8 cells."}, "0.581 -"),
        ({"method": "TRACEKV","checkpoint": "Affine K4V2","model": "Qwen3-4B and DeepSeek-R1-Distill-Llama-8B","protocol": "Length 8192, build/select H32/H32","notes": "Observed max 1.032@64, functional guard 7/8 cells."}, "0.666 -"),
        ({"method": "TRACEKV","checkpoint": "Affine (14B)","model": "DeepSeek-R1-Distill-Qwen-14B","protocol": "Length 1024, build/select H32/H32","notes": "Observed max 1.068@64, functional guard 4/4 cells."}, "0.950 -"),
        ({"method": "TRACEKV","checkpoint": "KVarN K4V2","model": "Qwen3-4B and DeepSeek-R1-Distill-Llama-8B","protocol": "Length 1024, build/select H32/H32","notes": "Observed max 0.887@64, functional guard 7/8 cells."}, "0.614 -"),
        ({"method": "TRACEKV","checkpoint": "KVarN (14B)","model": "DeepSeek-R1-Distill-Qwen-14B","protocol": "Length 1024, build/select H32/H32","notes": "Observed max 1.242@64, functional guard 4/4 cells."}, "0.832 -"),
        ({"method": "TRACEKV","checkpoint": "PatternKV K4V2","model": "Qwen3-4B and DeepSeek-R1-Distill-Llama-8B","protocol": "Length 1024, build/select H64/H64","notes": "Observed max 0.855@128, functional guard 8/8 cells."}, "0.515 0.729"),
        ({"method": "TRACEKV","checkpoint": "OSCAR codec INT2","model": "Qwen3-4B-Thinking-2507","protocol": "Length 1024, build/select H64/H64","notes": "Observed max 1.000@128, functional guard 3/4 cells."}, "0.938 0.962"),
    ],
    benchmark="Frozen trajectory distortion tests",
    direction="lower",
    unit="Geometric mean ratio to independent matched base",
)

coverage("Extracted Table 1 (p. 5). Four- and eight-cell aggregates stay separate. D128 includes the construction window. Free-running task outcomes appear in prose and figures. Other tables, figures and appendix results remain outside this extraction.")
