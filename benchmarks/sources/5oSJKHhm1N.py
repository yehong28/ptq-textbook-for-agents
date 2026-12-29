# 5oSJKHhm1N  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"model":"Qwen2.5-1.5B"},
    {"model":"Qwen2.5-3B"},
    {"model":"Llama-3.2-1B"},
    {"model":"Pythia-1.4B"},
], [
    ({"method":"butterfly top-k"}, "45.6[43.6,48.5] 83.1[82.7,83.4] 55.0[53.6,58.8] 27.7[26.7,31.1]"),
    ({"method":"Hessian top-k"}, "48.8[41.3,50.6] 67.8[55.0,77.5] 19.6[15.2,20.9] 14.4[14.0,18.0]"),
    ({"method":"local-error top-k"}, "43.2[40.6,46.5] 76.3[64.3,77.6] 15.2[13.6,19.4] 14.4[14.0,18.0]"),
    ({"method":"random-k"}, "16.2[13.6,18.1] 0.8[0.0,1.8] 41.2[33.3,43.4] 29.6[23.8,34.2]"),
    ({"method":"butterfly bottom-k"}, "11.7[10.2,17.0] −0.7[−0.8,−0.6] 34.3[31.2,37.1] 18.7[17.0,20.0]"),
],
    benchmark="Layer restoration test",
    metric="p99 KL recovery",
    direction="higher",
    unit="%",
    protocol="Restore four layers to full precision in RTN-W3. Sequence-bootstrap 95% CI.")

coverage("Table 1 includes the model-specific recovery estimates and bootstrap intervals. Cross-model summaries, plotted tails and appendix benchmarks are omitted.")
