# 2608.11212  Detecting a Route Flip Is Easier Than Knowing Whether to Fix It:

table(4, "Table 1", [
    {"metric":"Route effect","unit":"nats"},
], [
    ({"method":"Quantized-context path"}, "+0.0175[0.0113,0.0234]"),
    ({"method":"Clean-context path"}, "+0.0092[0.0048,0.0134]"),
    ({"method":"Compute × route interaction"}, "+0.0083[+0.0039,+0.0124]"),
],
    model="OLMoE-1B-7B",
    benchmark="WikiText-103 and C4",
    kv_bits="4",
    protocol="N = 96, 95% CI")

table(5, "Table 2", [
    {"model":"OLMoE-1B-7B"},
    {"model":"DeepSeek-MoE-16B"},
], [
    ({"method":"oracle"}, "8.9[6.4,11.4] 8.4[6.4,10.6]"),
    ({"method":"rate-matched random"}, "8.4[5.7,11.1] 6.1[4.1,8.1]"),
    ({"method":"deployable margin"}, "3.6[1.4,5.9] 4.3[2.8,5.7]"),
    ({"method":"oracle −random (paired)"}, "+0.4[−1.8,+2.8] +2.3[+0.9,+3.7]"),
],
    benchmark="WikiText-103 and C4",
    protocol="Clean-route-pin instrument, N = 384",
    metric="Fraction of harmful route component recovered",
    direction="higher",
    unit="%")

table(6, "Table 3", [
    {"metric":"Fraction of routed ceiling recovered","direction":"higher"},
], [
    ({"model":"OLMoE","protocol":"N = 384, norm_topk_prob = False"}, "+0.231[0.095,0.363]"),
    ({"model":"DeepSeek-MoE-16B","protocol":"N = 384, norm_topk_prob = False"}, "0.456[0.246,0.597]"),
    ({"model":"Qwen3-30B","protocol":"N = 384, norm_topk_prob = True"}, "0.021[−0.084,0.116]"),
],
    benchmark="WikiText-103 and C4",
    method="Clean prefix reference")

table(7, "Table 4", [
    {"metric":"Four-run RMF"},
    {"metric":"Route numerator","unit":"nats/token"},
    {"metric":"Within-process control","unit":"nats"},
], [
    ({"method":"KV4, s1.0"}, "0.313±0.020 0.016±0.0013 0±0"),
],
    model="OLMoE-1B-7B",
    benchmark="WikiText-103 and C4",
    kv_bits="4",
    protocol="N = 96. Mean ± between-process SD over five invocations.")

coverage("Tables 1–4 report route effects, gate comparisons, prefix recovery and process controls. Intervals are preserved. The partially qualitative margin-minus-random row, process ranges and plotted AUCs are excluded.")
