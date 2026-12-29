# 2609.09721  EFQ-Softmax: Exp-Free Quantization for Softmax

table(8, "Table I", [
    {"benchmark":"BoolQ"},
    {"benchmark":"OpenBookQA"},
    {"benchmark":"RTE"},
    {"benchmark":"WinoGrande"},
    {"benchmark":"MMLU"},
], [
    ({"method":"FP16"}, ".8657 .3120 .7834 .6772 .7300"),
    ({"method":"MXFP4"}, ".8667 .3080 .7726 .6827 .7264"),
    ({"method":"MXFP4-scale6"}, ".8648 .3080 .7798 .6835 .7255"),
    ({"method":"EFQ-LUT"}, ".8664 .3180 .7762 .6851 .7248"),
    ({"method":"EFQ-MMLU"}, ".8703 .3160 .7690 .6748 .7223"),
    ({"method":"EFQ-Mean"}, ".8667 .3220 .7762 .6906 .7119"),
],
    model="Qwen3-8B",
    shots="0",
    protocol="Batch 8",
    metric="Accuracy",
    direction="higher")

table(8, "Table II", [
    {"benchmark":"ARC-Easy"},
    {"benchmark":"ARC-Challenge"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","direction":"higher"},
], [
    ({"method":"FP16"}, ".8350 .5589 .6803"),
    ({"method":"MXFP4"}, ".8207 .5469 .6749"),
    ({"method":"MXFP4-scale6"}, ".8194 .5435 .6749"),
    ({"method":"EFQ-LUT"}, ".8325 .5461 .6784"),
    ({"method":"EFQ-MMLU"}, ".8283 .5469 .6754"),
    ({"method":"EFQ-Mean"}, ".8287 .5452 .6773"),
],
    model="Qwen3-8B",
    shots="0",
    protocol="Batch 8",
    metric="Accuracy",
    direction="higher")

table(9, "Table III", [
    {"protocol":"Batch 16"},
    {"protocol":"Batch 24"},
], [
    ({"method":"FP16"}, ".6805 .6809"),
    ({"method":"MXFP4"}, ".6731 .6735"),
    ({"method":"MXFP4-scale6"}, ".6736 .6736"),
    ({"method":"EFQ-LUT"}, ".6781 .6757"),
    ({"method":"EFQ-MMLU"}, ".6740 .6764"),
    ({"method":"EFQ-Mean"}, ".6733 .6785"),
],
    model="Qwen3-8B",
    shots="0",
    benchmark="Seven tasks",
    metric="Average accuracy",
    direction="higher")

table(9, "Table IV", [
    {"method":"MXFP4"},
    {"method":"EFQ-Softmax-Balance"},
], [
    ({"benchmark":"AI2D"}, ".83646 .83323"),
    ({"benchmark":"OK-VQA"}, ".49370 .49184"),
    ({"benchmark":"TextVQA"}, ".79722 .79792"),
],
    model="Qwen3-VL-8B-Instruct",
    metric="Exact match",
    direction="higher")

table(9, "Table V", [
    {"method":"MXFP4"},
    {"method":"EFQ-Softmax-Balance"},
], [
    ({"benchmark":"RefCOCO","split":"testA"}, ".85418 .89722"),
    ({"benchmark":"RefCOCO","split":"testB"}, ".83094 .84862"),
    ({"benchmark":"RefCOCO","split":"val"}, ".85178 .88617"),
    ({"benchmark":"RefCOCO+","split":"testA"}, ".84608 .88051"),
    ({"benchmark":"RefCOCO+","split":"testB"}, ".74805 .75083"),
    ({"benchmark":"RefCOCO+","split":"val"}, ".78502 .81367"),
    ({"benchmark":"Nine VQA and grounding tasks","metric":"Average score"}, ".78260 .80000"),
],
    model="Qwen3-VL-8B-Instruct",
    metric="Accuracy@0.5",
    direction="higher")

table(9, "Table VI", [
    {"metric":"IoU","direction":"higher"},
], [
    ({"benchmark":"RefCOCO","split":"testA"}, "0.8257"),
    ({"benchmark":"RefCOCO","split":"testB"}, "0.7778"),
    ({"benchmark":"RefCOCO","split":"val"}, "0.8152"),
    ({"benchmark":"RefCOCO+","split":"testA"}, "0.8058"),
    ({"benchmark":"RefCOCO+","split":"testB"}, "0.7006"),
    ({"benchmark":"RefCOCO+","split":"val"}, "0.7527"),
],
    model="Qwen3-VL-8B-Instruct",
    method="EFQ-Softmax-Balance")

table(10, "Table VII", [
    {"method":"Baseline (FP16)"},
    {"method":"MXFP4 scale4"},
    {"method":"EFQ-Softmax"},
], [
    ({"metric":"subject consistency","direction":"higher"}, "0.9509 0.9536 0.9493"),
    ({"metric":"background consistency","direction":"higher"}, "0.9559 0.9624 0.9564"),
    ({"metric":"temporal flickering","direction":"higher"}, "0.9801 0.9775 0.9784"),
    ({"metric":"motion smoothness","direction":"higher"}, "0.9901 0.9887 0.9891"),
    ({"metric":"dynamic degree","direction":"higher"}, "0.5714 0.5000 0.5000"),
    ({"metric":"aesthetic quality","direction":"higher"}, "0.6488 0.6295 0.6355"),
    ({"metric":"imaging quality","direction":"higher"}, "0.7098 0.7004 0.7178"),
    ({"metric":"temporal style","direction":"higher"}, "0.2645 0.2475 0.2562"),
    ({"metric":"appearance style","direction":"higher"}, "0.2431 0.2416 0.2406"),
    ({"metric":"overall consistency","direction":"higher"}, "0.2645 0.2475 0.2562"),
],
    model="WAN2.2-TI2V-5B",
    benchmark="VBench")

coverage("Tables I–VII include text accuracy by batch, VQA, grounding, overlap and ten tabulated video dimensions. Relative deltas and vector-unit timing are excluded.")
