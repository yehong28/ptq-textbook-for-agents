# Few-bit Backward: Quantized Gradients of Activation Functions for Memory Footprint Reduction
table(5,"Table 1",[dict(method=m) for m in ["1-bit GELU","2-bits GELU","3-bits GELU","4-bits GELU","Vanila GELU"]],[
    (dict(benchmark="stsb"),["0.906 (± 0.002)","0.907 (± 0.002)","0.910 (± 0.002)","0.909 (± 0.002)","0.909 (± 0.001)"]),
    (dict(benchmark="mnli-mm"),["0.870 (± 0.001)","0.870 (± 0.002)","0.871 (± 0.002)","0.870 (± 0.001)","0.871 (± 0.002)"]),
    (dict(benchmark="mrpc"),["0.880 (± 0.009)","0.884 (± 0.008)","0.884 (± 0.007)","0.885 (± 0.008)","0.882 (± 0.005)"]),
    (dict(benchmark="cola"),["0.595 (± 0.016)","0.580 (± 0.014)","0.596 (± 0.015)","0.607 (± 0.014)","0.604 (± 0.013)"]),
    (dict(benchmark="mnli"),["0.873 (± 0.001)","0.872 (± 0.002)","0.874 (± 0.001)","0.874 (± 0.002)","0.874 (± 0.001)"]),
    (dict(benchmark="sst2"),["0.939 (± 0.003)","0.938 (± 0.003)","0.941 (± 0.004)","0.941 (± 0.003)","0.943 (± 0.002)"]),
    (dict(benchmark="rte"),["0.752 (± 0.021)","0.756 (± 0.023)","0.780 (± 0.014)","0.771 (± 0.025)","0.771 (± 0.017)"]),
    (dict(benchmark="qqp"),["0.914 (± 0.001)","0.915 (± 0.000)","0.916 (± 0.001)","0.916 (± 0.001)","0.916 (± 0.001)"]),
    (dict(benchmark="qnli"),["0.925 (± 0.002)","0.925 (± 0.002)","0.926 (± 0.002)","0.927 (± 0.002)","0.927 (± 0.002)"]),
],model="RoBERTa-base",metric="GLUE task-specific accuracy/correlation",direction="higher",protocol="Five runs, GELU gradient precision")
table(7,"Table 2",[dict(method="ActNN"),dict(method="Few-bit")],[
    (dict(protocol="1-bit budget, five runs"),["0.8880 (±0.0008)","0.9080 (±0.0006)"]),
    (dict(protocol="2-bit budget, five runs"),["0.9072 (±0.0005)","0.9097 (±0.0006)"]),
    (dict(protocol="3-bit budget, five runs"),["0.9106 (±0.0003)","0.9114 (±0.0007)"]),
    (dict(protocol="4-bit budget, five runs"),["0.9113 (±0.0006)","0.9114 (±0.0005)"]),
],benchmark="QQP",model="RoBERTa-base",metric="Accuracy",direction="higher")
coverage("Tables 1 and 2, backward precision budgets. Excludes generative and vision plots.")
