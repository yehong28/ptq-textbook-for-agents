# FLUTE · Fast Matrix Multiplications for Lookup Table-Quantized LLMs

[arXiv:2407.10960v4](https://arxiv.org/html/2407.10960v4) · Fig. 3 discussion and GPT-Fast / vLLM protocols

**Reported evidence.** At four bits with group size 128, the matrix tests approach 4× on some A6000 shapes. GPT-Fast uses batch one and a one-token prompt with torch.compile and no CUDA Graphs. In vLLM the 70B full-precision baseline needs four A6000s or two A100s. Quantized runs include a single-device configuration. A kernel peak cannot stand in for that comparison.

**Control to run.** Fix the tensor-parallel degree for the paired 70B speed test. Separately report GPU-seconds for the one-device deployment.

**Scope remaining.** Complete Table 1 values, graph compatibility changes, prompt-length sensitivity and replication.
