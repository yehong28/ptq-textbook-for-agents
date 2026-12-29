# Systems and formats · primary reading pass

All 34 initially abstract-only records in these five topics have targeted checks against versioned primary texts. The [reading ledger](reading_ledger.csv) records the sections reviewed and what remains open. Each note separates the authors’ results from a proposed control. The readings cover selected claims. No models or benchmarks were run.

## Before comparing speedups

- **Fix the number of devices.** [XFP](XFP.md) gives 110 versus 73.6 tokens/s on one RTX PRO 6000. The 138 tokens/s result uses two GPUs. [QMoE](QMoE.md) estimates the full-precision trillion-parameter baseline by sharing expert weights.
- **Separate capacity from speed.** [COMET](COMET.md) distinguishes throughput at the memory limit from equal-batch comparisons. [QUICK](QUICK.md) reports an out-of-memory FP16 baseline for 70B, leaving AWQ as the available denominator.
- **Read the phase and power boundary.** [T-MAC](T-MAC.md) on Jetson AGX Orin uses less energy per token than GPU llama.cpp while generating fewer tokens per second. [MobileQuant](MobileQuant.md) shows that a change with a large prompt effect can have little effect on generation.
- **Check the task-level numbers.** [Four Over Six](Four-Over-Six.md) prints 72.2 for a four-task row whose equal-weight mean is 72.925. [The KV benchmark](KV-benchmark.md) has a much larger two-bit loss on code completion than its broad average suggests.

The [serving chapters](../../textbook/ch21-22-serving-and-kernels.md) work through arithmetic intensity, cache capacity, communication and energy. The [storage calculator](../../research_opportunities/storage/README.md) lets you vary packing and metadata assumptions.

## Primary reading notes

| Paper | Selected evidence |
|---|---|
| [MARLIN](MARLIN.md) | Tables 1–2 and Figs. 14–15 discussion |
| [QUICK](QUICK.md) | §4.3 Table 1 and limitations |
| [T-MAC](T-MAC.md) | Tables 5 and 7 discussion |
| [QQQ](QQQ.md) | Experiment setup, §4.3 and Fig. 6 discussion |
| [FLUTE](FLUTE.md) | Fig. 3 discussion and GPT-Fast / vLLM protocols |
| [2/4/16-bit GPU](2-4-16-bit-GPU.md) | Table 3, Llama-2-7B and 70B rows |
| [Integer Scale](Integer-Scale.md) | Inference framework and §§5.4–5.5, Fig. 5 |
| [I-LLM](I-LLM.md) | Implementation details and §4.2 Table 4 |
| [VecInfer](VecInfer.md) | Fig. 6 discussion and Table 5 codebook ablation |
| [OneComp](OneComp.md) | Table 3 JointQ versus GPTQ |
| [MobileQuant](MobileQuant.md) | On-device setup and Appendix A.2 Table 8 |
| [ABQ-LLM](ABQ-LLM.md) | Appendix Table 12 LLaMA-13B |
| [QMoE](QMoE.md) | Tables 7–8 and Fig. 5 runtime discussion |
| [ELUTQ](ELUTQ.md) | Appendix H.2 Table 15 |
| [FluxBin](FluxBin.md) | Table 8 energy protocol and Table 12 GEMV |
| [PolyQ](PolyQ.md) | §5.1 CPU setup and Tables 2–3 |
| [OdysseyLLM](OdysseyLLM.md) | Inference setup and Appendix A.3 Table 7 |
| [MicroMix](MicroMix.md) | §4.4 Fig. 6 discussion and Table 9 |
| [ResServe](ResServe.md) | Appendix C.5 HTTP protocol and Table 9 |
| [COMET](COMET.md) | Figs. 11–12 throughput protocols |
| [DualQuant](DualQuant.md) | Packed accuracy check and Table 11 GPU breakdown |
| [Four Over Six](Four-Over-Six.md) | Table 6 in HTML and PDF p. 9, Blackwell implementation discussion |
| [LLMC](LLMC.md) | Appendix A.6 and Figs. 6–9 discussion |
| [KV benchmark](KV-benchmark.md) | Experiment hardware and Table 6, 15 LongBench datasets |
| [MoPEQ](MoPEQ.md) | §§5.1–5.3 assignment evaluation |
| [MoE generalization](MoE-generalization.md) | §§5.2–5.3 and Table 2 |
| [ProQuant](ProQuant.md) | Implementation setup and Tables 3–4 |
| [MXFP benchmark](MXFP-benchmark.md) | Tables 9–10 discussion on W4A16 and W4A8KV8, limitations |
| [MXINT combinations](MXINT-combinations.md) | Combination order and Appendix Table 3 |
| [AXE](AXE.md) | Experiment setup and Appendix B.2 Tables 4–5 |
| [XFP](XFP.md) | Tables 6–7 on DGX Spark and RTX PRO 6000, Table 17 sampling |
| [CVXQ](CVXQ.md) | PDF p. 9, 2.x-bit Llama-2 discussion and Table 3b |
| [QuantMoE-Bench](QuantMoE-Bench.md) | Experimental setup and Table 8 frequency/outlier ablation |
| [VSRAQ](VSRAQ.md) | Calibration setup and §5.1 Table 5 |
