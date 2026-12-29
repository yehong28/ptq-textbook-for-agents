# Low-Precision Reinforcement Learning: Running Soft Actor-Critic in Half Precision
cols=[dict(protocol=f"Network width / batch = {x}") for x in ["32/512","32/1024","64/512","64/1024"]]
table(8,"Table 2",cols,[
    (dict(method="fp32"), "92.98 181.53 188.96 373.43"),
    (dict(method="fp16 (ours)"), "76.46 127.10 93.76 171.12"),
],model="Soft Actor-Critic",benchmark="Cheetah",metric="Minibatch time",unit="ms",direction="lower")
table(8,"Table 3",cols,[
    (dict(method="fp32"), "2.55 4.94 4.23 8.21"),
    (dict(method="fp16 (ours)"), "1.36 2.61 2.28 4.37"),
],model="Soft Actor-Critic",benchmark="Cheetah",metric="Memory",unit="GB",direction="lower")
coverage("Tables 2–3 absolute time and memory. Excludes relative factors and plotted returns.")
