# Selected primary readings on calibration and transfer

These focused readings extend the [two discovery screens](../discovery/README.md). Each link opens a note with the versioned primary text, precise locator, result, limitation and next comparison. Numbers are reported by the papers unless explicitly calculated. I inspected selected text and tables. I did not rerun model experiments or inspect the complete appendices. The [ledger](reading_ledger.csv) records exactly which portions were used. Each reading upgrades an existing ID.

| Reading | Key result or decision |
|---|---|
| [Data-centric recovery](Data-centric-recovery.md) | Reasoning calibration trades QA for stronger generation at two bits. |
| [Calibrating Beyond English](Calibrating-Beyond-English.md) | The GPTQ multilingual gain is much larger than the AWQ gain in the same Wikipedia panel. |
| [SARQC](SARQC.md) | Compare saliency with identity weighting before assigning all improvement to regularization. |
| [Looped transformers](Looped-transformers.md) | Later recurrent states matter even after matching the number of activation rows. |
| [Statistical pre-calibration](Statistical-pre-calibration.md) | The timing and perplexity results overlap substantially with AdpQ. |
| [LCD](LCD.md) | Per-language adapters gain substantially in Arabic but lose to mixed training in French. |
| [Multilingual evaluation](Multilingual-evaluation.md) | Quantization damage outside English depends on model and group scaling. |
| [Fragile inputs](Fragile-inputs.md) | Full-precision gate patching recovers most of the perplexity loss on selected high-error inputs. |
| [Compression Tax](Compression-Tax.md) | The seven flagged group contrasts all miss the multiplicity-adjusted threshold. |
| [Quantization meets reasoning](Quantization-meets-reasoning.md) | Step-aligned recovery has a much larger effect on math than on general knowledge. |
| [Generalization benchmark](Generalization-benchmark.md) | Changing the number of shots can reverse the preferred calibration dataset. |
| [dLLM PTQ study](dLLM-PTQ-study.md) | General-task accuracy can hide much larger diffusion-model losses on code. |
| [SalQ-VLM](SalQ-VLM.md) | Randomly suppressing visual tokens can help one task while harming another. |
| [QuantEase](QuantEase.md) | The coordinate-descent advantage is more consistent at three bits on BLOOM. |
| [CDQuant](CDQuant.md) | A small extra gain from block coordinate descent can cost much more on FFN2. |
| [QERA](QERA.md) | An exact low-rank objective can lose to its approximation on held-out perplexity. |
| [ODLRI](ODLRI.md) | Selecting fewer outlier columns can help even when the correction rank stays fixed. |
| [Sliced Wasserstein](Sliced-Wasserstein.md) | The sliced-Wasserstein loss gain varies with both the optimizer and the group size. |
| [Qronos](Qronos.md) | Better perplexity after correcting previous-layer error need not improve the zero-shot mean. |
| [ADMM-Q](ADMM-Q.md) | The gain at two bits and the measured serving speedup come from different configurations. |
| [Q2N](Q2N.md) | The apparent benefit of null-space projection depends on the calibration source and endpoint. |
| [CafeQ](CafeQ.md) | Block size sharply changes the margin over a random transform without calibration data. |
| [DiscQuant](DiscQuant.md) | At 3.25 bits per weight, the GSM8K gain over GPTQ is 9.9 points on Phi-3 and 2.0 on Llama 3.1. |
| [EoRA](EoRA.md) | A low-rank correction recovers 11.45 GSM8K points at W3. Its execution cost depends on fusion. |
| [LQER](LQER.md) | The extra gain from activation scaling varies across two W4A8 models. |
| [Mixed scaling](Mixed-scaling.md) | A fit to best-of-100 configurations answers a different search question from an average random draw. |
| [Precision scaling](Precision-scaling.md) | The data axis of this PTQ scaling law is pretraining exposure. |
