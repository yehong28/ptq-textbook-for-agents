# The Era of 1-bit LLMs, Tables 1–4 and labeled ratios in Figures 2–3.
def config(name,size):
    d=dict(model=name+" "+size,method=name)
    if name=="BitNet b1.58":
        d.update(weight_bits="1.58",activation_bits="8",format="ternary weights, INT8 activations")
    else:
        d.update(format="FP16",weight_bits="16")
    return d
data=[('LLaMA LLM', '700M', '2.08 1.00 1.18 1.00 12.33'),
 ('BitNet b1.58', '700M', '0.80 2.60 0.96 1.23 12.87'),
 ('LLaMA LLM', '1.3B', '3.34 1.00 1.62 1.00 11.25'),
 ('BitNet b1.58', '1.3B', '1.14 2.93 0.97 1.67 11.29'),
 ('LLaMA LLM', '3B', '7.89 1.00 5.07 1.00 10.04'),
 ('BitNet b1.58', '3B', '2.22 3.55 1.87 2.71 9.91'),
 ('BitNet b1.58', '3.9B', '2.38 3.32 2.11 2.40 9.62')]
red="RedPajama, 100 billion tokens"
gpu=dict(benchmark="decoding",hardware="GPU",evaluator="FasterTransformer with Ladder 2-bit kernel for BitNet")
table(3,"Table 1",[dict(gpu,metric="runtime memory",unit="GB",direction="lower"),dict(gpu,metric="memory ratio",unit="×",direction="higher"),
    dict(gpu,metric="latency per output token",unit="ms",direction="lower"),dict(gpu,metric="speedup",unit="×",direction="higher"),
    dict(benchmark="WikiText2 and C4",split="validation",metric="perplexity",direction="lower",notes="Single PPL column for two named datasets. Aggregation unspecified.")],
    [(config(n,s),v) for n,s,v in data],training=red,notes="Ratios for 3.9B refer to the 3B LLaMA comparison.")
table(3,"Table 2",[dict(benchmark=b) for b in "ARC-Easy ARC-Challenge HellaSwag BoolQ OpenBookQA PIQA WinoGrande Avg.".split()],
    [(config(n,s),v) for (n,s,_),v in zip(data,['54.7 23.0 37.0 60.0 20.2 68.9 54.8 45.5',
 '51.8 21.4 35.1 58.2 20.0 68.1 55.2 44.3',
 '56.9 23.5 38.5 59.1 21.6 70.0 53.9 46.2',
 '54.9 24.2 37.7 56.7 19.6 68.8 55.8 45.4',
 '62.1 25.6 43.3 61.8 24.6 72.1 58.2 49.7',
 '61.4 28.3 42.9 61.5 26.6 71.5 59.3 50.2',
 '64.2 28.7 44.2 63.5 24.2 73.2 60.5 51.2'])],training=red,metric="accuracy",direction="higher",shots="0",evaluator="lm-evaluation-harness")
table(4,"Table 3",[dict(metric="max batch size"),dict(metric="max batch size ratio",unit="×"),dict(metric="throughput",unit="tokens/s"),dict(metric="throughput ratio",unit="×")],
    [(config("LLaMA LLM","70B"),"16 1.0 333 1.0"),(config("BitNet b1.58","70B"),"176 11.0 2977 8.9")],
    benchmark="generation",hardware="2 A100 cards, 80GB each",protocol="Pipeline parallelism, sequence 512, maximum fitting batch",direction="higher")
table(5,"Table 4",[dict(benchmark=b) for b in "Winogrande PIQA SciQ LAMBADA ARC-easy Avg.".split()],
    [(dict(method="StableLM",model="StableLM-3B",notes="From StableLM technical report"),"64.56 76.93 90.75 66.09 67.78 73.22"),
     (config("BitNet b1.58","3B"),"66.37 78.40 91.20 67.63 68.12 74.34")],
    training="2T tokens, StableLM recipe",metric="accuracy",shots="0",protocol="Average accuracy and normalized accuracy when both apply",direction="higher")
cols=[config("BitNet b1.58",s) for s in ("1.3B","3B","7B","13B","70B")]
table(4,"Figure 2",cols,[(dict(metric="latency ratio"),"1.67 2.71 2.90 3.68 4.10"),(dict(metric="memory ratio"),"2.93 3.55 4.40 5.12 7.16")],
      benchmark="decoding",direction="higher",unit="×",notes="Relative to LLaMA at the same size.")
table(5,"Figure 3",cols,[(dict(metric="energy ratio"),"18.6 21.7 29.1 32.9 41.2")],benchmark="end-to-end energy",hardware="7nm process node",
      protocol="512 tokens",unit="×",direction="higher",notes="Relative to FP16 LLaMA.")
coverage("Tables 1–4 and all size-specific printed ratios in Figures 2 and 3. Does not digitize logarithmic axes or treat operation-level costs as end-to-end scores.")
