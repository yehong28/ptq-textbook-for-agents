# When a promising quantization idea falls short

ICLR 2027  /  26 December 2026

What if the model learned to use a two-bit memory? What if every token could buy a few more bits for the experts it needs? These twelve experiments show where an appealing idea runs into trouble, what still works and what I would try next.

Open the reading guide (workspace file `ptq/research_notes/review_synthesis/quantization_setbacks.html`) · [Separate guide to ablations](negative_directions.md) · [Review archive and coverage](README.md)

[Compare 15 textbook cases by benchmark, model and result](../../../output/negative-results.html#iclr)

Each quotation links to the original reviewer note. Bold emphasis is added. Questions sometimes prompted new experiments, whose results appear separately. Review excerpts are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reading order

- **KVLoRA** — Teach the model to use a two-bit memory
- **FP4 pretraining** — Keep the last transformer block in high precision
- **IncMoE** — Let every token choose how many weight bits to read
- **PPCC** — Pick calibration data that preserves which quantizer wins
- **TraceKV** — Preview the answer before compressing the cache
- **TTQ** — Quantize a different model for each prompt
- **TReQ** — Repair a frozen checkpoint without touching its codes
- **Fixed-grid refinement** — Spend spare compute fitting each layer more accurately
- **SIEVE** — Spend the most bits on the most valuable individual tokens
- **RetryPrec** — Try the cheap model first, then spend precision on failures
- **Ternary recovery** — Choose the best ternary starting point before a huge training run
- **Self-training** — Use a quantized copy as a cheap teacher

I selected twelve additional cases from the local ICLR 2027 rejection archive. Each concerns a complete strategy tried in a stated setting. Several papers themselves diagnose the failed idea and propose an alternative. A weak result in one setting does not make the paper a failure or establish its rejection reason. The linked discussions and manuscripts are the sources for the numbers. The live OpenReview site required browser verification, so I used the locally archived versions. This selection does not establish novelty, author motivations or how often these failures occurred.

Lower perplexity and lower divergence are better. Higher accuracy and retrieval scores are better. Wrong metric means that the quantity optimized improved while a separate practical goal lagged. Resource cost means the comparison changes when memory, time or both count. The proposed follow-ups are my judgments. I have not run these models.

## KVLoRA — Teach the model to use a two-bit memory

Cache · Wrong metric

**The idea**

Leave the cache format alone and train small changes to the attention projections. The model can learn to write compressed memories and read them back. This would make aggressive compression useful on existing runtimes.

> “**near-floating perplexity does not restore long-context retrieval**, which argues against perplexity-only evaluation of KV-cache quantizers.”
>
> [Reviewer MwXB · Official review](https://openreview.net/forum?id=FYmK6zNgGt&noteId=Kr9qUeiKt4) · On the two-bit cache

**What happened**

On TinyLlama-1.1B, a rank-48 adapter trained on 20 million tokens took perplexity from 576.10 to 11.40. The floating cache scored 10.40. On an independent associative retrieval test, the floating cache found 170 of 180 answers. The compressed cache found zero. Three trained adapters found 11, 12 and 11. A separate rank-96 run with 40 million tokens found 9 of 180 on its own suite.

**How far the evidence goes**

More than 99.8% of the raw perplexity gap closed, but at most 7.1% of the lost retrieval successes returned. On the unadapted model, two-bit keys with high-precision values got 0/180. High-precision keys with two-bit values got 158/180. These settings localize the failure to keys in this test. The adapter did help in other four-bit settings.

**What I would try**

Try a training loss that rewards retrieving a target over a plausible distractor. Compare at fixed cache bytes against spending extra bits on keys. I would skip another rank increase until the model can reliably find the right token.

[Tables 3–4](https://openreview.net/pdf?id=FYmK6zNgGt) · [Larger retry and key test](https://openreview.net/forum?id=FYmK6zNgGt&noteId=SB6CPRMKam) · [Chair](https://openreview.net/forum?id=FYmK6zNgGt&noteId=gP0JZuWQNC) · [Decision](https://openreview.net/forum?id=FYmK6zNgGt&noteId=ZCAHRHSgWj)

## FP4 pretraining — Keep the last transformer block in high precision

Training · Scale reversal

**The idea**

The last block is close to the loss and leaves little room for later layers to correct its errors. Protecting it costs only a small fraction of full-precision training.

> “Can you report **held-out validation loss at 1B**?”
>
> [Reviewer oi96 · Official review](https://openreview.net/forum?id=eEicXkAWDk&noteId=AQlBA4BJc5) · Related question about validation

**What happened**

In simulated NVFP4 pretraining, keeping the last block in BF16 closed 33% of the training-loss gap to BF16 at 60M parameters and 31% at 130M. At 1B the full low-precision gap was 0.0863 nats. Protecting the last block increased it to 0.182 and 0.180 in two runs. Using BF16 for the final 3% of training across the whole model instead left a gap of 0.0655.

**How far the evidence goes**

Both unstable runs hit sustained gradient clipping near the transition between blocks 20 and 21, around 16–18% of training. The cause remains unknown. This is one FineWeb-Edu recipe using simulated rounding and BF16 matrix multiplication. The 1B baseline had one seed. The unstable runs use a 500-step final mean, versus 1,000 for the others. The endpoint is training loss.

**What I would try**

Branch from a shared checkpoint before the event. Keep the last block in BF16 from the start of the branch, delay the switch until after peak learning rate, or keep the original precision. A late switch changes the training history, so first reproduce the original instability. I would only fund this if the checkpoints are available.

[Appendix F and Table 8](https://openreview.net/pdf?id=eEicXkAWDk) · [Chair](https://openreview.net/forum?id=eEicXkAWDk&noteId=cdFnt3AQnm) · [Decision](https://openreview.net/forum?id=eEicXkAWDk&noteId=83F2t5JJfC)

## IncMoE — Let every token choose how many weight bits to read

MoE weights · Resource cost

**The idea**

Store experts once as nested two-bit slices. Read extra slices only for the experts most important to the current token. A single checkpoint can serve several quality levels.

> “The paper does not yet show a serving setting where this flexibility **outweighs the extra memory and latency**.”
>
> [Reviewer 8zBk · Follow-up](https://openreview.net/forum?id=DIQey66k9W&noteId=NBbe6NH2TQ) · On serving costs

**What happened**

On Mixtral-8×7B at four average bits read, dynamic allocation improved perplexity from 5.84 for uniform truncation to 5.68. A separately quantized GPTQ-4 checkpoint reached 5.60, decoded in 36.18 versus 37.62 ms/token on an H20 and needed about half the stored weight payload. The six-task mean slightly favored IncMoE, 63.54 vs 63.30.

**How far the evidence goes**

The system buys flexibility by keeping eight bits available. For a service that always reads four, much of that storage is idle. At six average bits the ranking reversed on perplexity, 5.36 vs 5.42, with slower decoding. A workload that actually switches precision could justify the bytes.

**What I would try**

Store a two-bit base for all experts and only a subset of upgrade slices. First measure how much of the benefit of dynamic reads survives when the stored expert payload is capped at four bits on average. Replay real batches because tokens sharing an expert may force extra reads.

[Manuscript](https://openreview.net/pdf?id=DIQey66k9W) · [Quality and latency](https://openreview.net/forum?id=DIQey66k9W&noteId=RUkMaIaCl1) · [Reviewer](https://openreview.net/forum?id=DIQey66k9W&noteId=NBbe6NH2TQ) · [Authors’ narrower claim](https://openreview.net/forum?id=DIQey66k9W&noteId=JQmlwpptKx) · [Stored bytes and five-bit PPL](https://openreview.net/forum?id=DIQey66k9W&noteId=ORlDTtopF8) · [Batch effects](https://openreview.net/forum?id=DIQey66k9W&noteId=JQmlwpptKx) · [Chair](https://openreview.net/forum?id=DIQey66k9W&noteId=teXgkcJKjC) · [Decision](https://openreview.net/forum?id=DIQey66k9W&noteId=XbOkAT9BoG)

## PPCC — Pick calibration data that preserves which quantizer wins

Weight PTQ · Transfer failure

**The idea**

A compact calibration set only needs to preserve the ranking of competing bit allocations. That is a more targeted goal than matching all the data statistics.

> “How does PPCC perform when combined with **other configuration selection methods**, such as AMQ and HIGGS?”
>
> [Reviewer vftk · Follow-up](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=7Kx4oKuSWX) · Question before the extra experiments

**What happened**

On Llama-3.1-8B Base at 3.25 bits, replacing random calibration with PPCC raised the task average from 60.47 to 61.88 with PricePTQ and from 61.22 to 61.62 with AMQ. With HIGGS allocation the same strategy cut it from 59.83 to 52.10, even as perplexity improved from 18.94 to 15.82. GPTQ built the final models.

**How far the evidence goes**

The authors report that the small perturbations used to measure HIGGS sensitivity fell below the noise on many attention layers. The fit returned 89 negative sensitivities out of 224. It assigned two bits to 96 layers, versus 10–35 with three random calibration sets. The data was used for allocation and quantization, so the total drop cannot be attributed to one step alone.

**What I would try**

Choose data for the measurement the allocator actually makes. For HIGGS, try increasing the perturbation until independent draws agree on the sign. Then hold the final GPTQ data fixed. Compare with plain random selection and clipping negative scores to zero.

[Manuscript](https://openreview.net/pdf?id=dbB7Ni8kVL) · [Three allocators](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=BpqbVNSjCP) · [Selection cost](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=micJ3IuqG3) · [Chair](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=7R8AqYvIn5) · [Decision](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=TXuklDClQf)

## TraceKV — Preview the answer before compressing the cache

Cache · Short horizon

**The idea**

Generate a short reference continuation. Use its gradients to choose cache rounding errors that cancel one another on likely future tokens. The stored format stays the same.

> “Although the paper evaluates beyond the selection horizon, cumulative KL ratios **do not isolate improvements on subsequent tokens**.”
>
> [Reviewer jx5E · Official review](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=5GKqf8YV1q) · On measuring later tokens separately

**What happened**

The authors used the first 32 tokens for fitting. On 24 math prompts per model, relative to KVarN, Qwen3-4B prediction divergence fell 32% over tokens 33–64, then rose 4.8% over 65–128. On DeepSeek-8B the reductions were 14.2% and 0.2%. Separate MATH-500 results still gained 2.2 and 1.8 points.

**How far the evidence goes**

On Qwen, time to first token rose from 0.38 to 6.10 seconds. For 512 output tokens the total rose from 9.06 to 14.77 seconds. Longer answers spread out the cost, but the measured advantage fades with distance from the preview. This diagnostic used a shared BF16 history. It does not prove a drop in free-generation accuracy. Timings used 1,024-token prompts and eager simulated quantization.

**What I would try**

Use a fixed total preview budget. Compare one 32-token preview against four diverse eight-token previews. Keep a rounding change only if different previews favor it. Measure tokens 65–128 and actual answer correctness, including the extra startup time.

[Manuscript](https://openreview.net/pdf?id=qSAFcuWbeQ) · [Future tokens and timing](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=vsKEdnEDKt) · [Math evaluation](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=uCAN8CXhg9) · [Chair](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=Lmw97WJ1gY) · [Decision](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=R01CUAMS6q)

## TTQ — Quantize a different model for each prompt

Weight PTQ · Resource cost

**The idea**

The best calibration sample for a request might be the prompt itself. Estimate activation statistics during prefill, then quantize the weights once and reuse them during decoding.

> “So against AWQ, TTQ **trades memory and speed for accuracy**.”
>
> [Reviewer NbnW · Official review](https://openreview.net/forum?id=klXcnEEMjl&noteId=7BkHrayxyx) · On the cost of fitting each prompt

**What happened**

On SmolLM2-135M W3, TTQ beat AWQ in eight of nine causal WikiText-2 comparisons. At a 512-token prefix and 128 future tokens, perplexity fell from 24.65 to 23.47. The systems result is the setback. On Qwen3-4B with a 512-token prompt, peak memory was 10.40 GiB for TTQ W4, 7.73 for BF16 and 2.67 for AWQ W4.

**How far the evidence goes**

Both full and quantized weights coexist. Peak memory exceeded BF16 on all three measured Qwen sizes. Estimated request latency exceeded AWQ across all six prompt/output configurations. This is bad for fitting a larger model on one device, but the premise of prompt conditioning survived. The causal quality and memory experiments used different models.

**What I would try**

Keep one packed checkpoint. Use the prompt to choose a tiny per-group scale adjustment or a few residuals prepared offline. Count every alternative in the storage budget. Compare against a single static model that spends those same bytes on better weights.

[Manuscript](https://openreview.net/pdf?id=klXcnEEMjl) · [Causal quality](https://openreview.net/forum?id=klXcnEEMjl&noteId=sZEpyLbv30) · [Memory and latency](https://openreview.net/forum?id=klXcnEEMjl&noteId=YSU9xXi58p) · [Chair](https://openreview.net/forum?id=klXcnEEMjl&noteId=G0gqohGoTt) · [Decision](https://openreview.net/forum?id=klXcnEEMjl&noteId=equO18BR58)

## TReQ — Repair a frozen checkpoint without touching its codes

Weight PTQ · Transfer failure

**The idea**

Learn a small linear map that mixes channels at the output of each quantized projection. It could repair a checkpoint after deployment without rerunning the quantizer.

> “Despite lower block reconstruction MSE, MXFP4 and NVFP4 **sometimes show worse perplexity or downstream accuracy**.”
>
> [Reviewer PYqh · Official review](https://openreview.net/forum?id=m6tf9gModK&noteId=NcHm6tGza4) · On the difference between local and final error

**What happened**

On Qwen3-8B, the full refit reduced held-out divergence by 36.53% in INT4 but increased it by 12.97% in MXFP4. On Ministral-3-8B, FlatQuant W4A4 scored 74.23% MMLU against 61.79% for the submitted TReQ pipeline. The authors tried the repair directly on top of FlatQuant.

**How far the evidence goes**

That second attempt reduced layer error by 7.28% on 32 unseen conversations. End-to-end divergence went from 0.04908 to 0.04972 and MMLU from 74.23 to 74.29 across 14,042 questions. Neither endpoint improved significantly. On Qwen MXFP4 the loss also worsened on the fitting conversations, making ordinary overfitting a poor explanation there.

**What I would try**

Keep the original model as a candidate at every step. Fit a repair against the next block’s output and accept it only when a separate conversation set predicts lower final divergence. Drop it if the compute-matched alternative of retuning scales works as well.

[Manuscript](https://openreview.net/pdf?id=m6tf9gModK) · [FlatQuant retry](https://openreview.net/forum?id=m6tf9gModK&noteId=rQ9My1BxYt) · [Format reversal](https://openreview.net/forum?id=m6tf9gModK&noteId=kmCpcxvuzT) · [Chair](https://openreview.net/forum?id=m6tf9gModK&noteId=6PYkbKuMl2) · [Decision](https://openreview.net/forum?id=m6tf9gModK&noteId=8suV8SlF4h)

## Fixed-grid refinement — Spend spare compute fitting each layer more accurately

Weight PTQ · Wrong metric

**The idea**

After quantization, leave the scales and storage fixed. Search for better integer rounding decisions. This seems like a way to buy quality offline without changing inference at all.

> “Figure 1(a), however, shows worsening model PPL **even on the same calibration examples**.”
>
> [Reviewer Qff3 · Official review](https://openreview.net/forum?id=Loi7z1kAY2&noteId=xRLHlCvefG) · On testing the same text

**What happened**

On three-bit Llama-3.2-1B-Instruct, 18 of 32 AWQ edits lowered layer error yet raised model perplexity on the very same WikiText-2 calibration text. Among locally improving changes on a larger sweep, 413/560 for AWQ and 264/560 for GPTQ increased held-out WikiText-2 perplexity. The sweeps reuse layers and are correlated.

**How far the evidence goes**

The full-model follow-up used five seeds. Seven-task means moved 55.83 → 55.65, 61.69 → 61.39 and 68.46 → 68.36 for 3B GPTQ, 3B AWQ and 8B GPTQ. These are small losses, and C4 perplexity improved in two settings. The authors’ robust objective improved all three accuracy means. The negative concerns just optimizing the original reconstruction objective harder.

**What I would try**

Generate the same candidate edits for every rule. Test whether one subsequent block of replay ranks them better than immediate layer error, then measure true end-to-end loss for each edit. Compare against the paper’s robust method before claiming any improvement.

[Figure 1](https://openreview.net/pdf?id=Loi7z1kAY2) · [Full checkpoints, Table Q1](https://openreview.net/forum?id=Loi7z1kAY2&noteId=PDR31367YH) · [Chair](https://openreview.net/forum?id=Loi7z1kAY2&noteId=nIvt434JuU) · [Decision](https://openreview.net/forum?id=Loi7z1kAY2&noteId=MTYagUkyoF)

## SIEVE — Spend the most bits on the most valuable individual tokens

Cache · Wrong metric

**The idea**

Choose between keeping, compressing and evicting tokens so that a fixed code budget preserves attention outputs. A mixed solution ought to beat applying one rule everywhere.

> “Token-level allocation can lead to **truncated multi-token answers**, which can be partially mitigated by smoothing token importance scores over neighboring positions.”
>
> [Reviewer hRRP · Official review](https://openreview.net/forum?id=M33a4XnrZE&noteId=VMo5QvM9b5) · On losing part of an answer

**What happened**

At 128K context on Llama-3.1-8B with two key code bits on average and values kept exact, SIEVE produced head-output error 0.094 vs 0.706 for dense TurboQuant-MSE. The retrieval scores went the other way, 0.442 vs 0.942. Even OBCache-K plus Ada-KV reached 0.762.

**How far the evidence goes**

The allocator often saved the first token of a number and damaged the rest. Across 80 single- and multi-key answers pooled over two budgets, 36% retained the first three digits but missed the answer, versus 0% for dense quantization. Pooling scores over nearby positions already reduced this failure at 8K and 32K on Llama. This is a key-code budget comparison, with no guarantee of equal full cache bytes.

**What I would try**

Try spending bits on complete numbers, identifiers and short spans. The baseline must include the authors’ positional smoothing and dense quantization. Evaluate exact answers, code and ordinary text at the same actual cache footprint.

[Finding F6 and Table 9](https://openreview.net/pdf?id=M33a4XnrZE) · [Chair](https://openreview.net/forum?id=M33a4XnrZE&noteId=cEAdMazl5o) · [Decision](https://openreview.net/forum?id=M33a4XnrZE&noteId=UnlnHskulC)

## RetryPrec — Try the cheap model first, then spend precision on failures

Inference · Resource cost

**The idea**

With a reliable verifier, easy problems exit cheaply. The remaining problems should benefit most from switching to the higher-precision version of the model.

> “once the memory needed to keep both copies loaded is counted as a cost, **the method chooses low precision throughout**”
>
> [Reviewer GURd · Official review](https://openreview.net/forum?id=ICN47EWhiX&noteId=e7B7WNeICT) · On charging for both models

**What happened**

The policy gained 2.83 solve-rate points on average under equal wall time. Once both resident checkpoints were charged by memory × time, it chose low precision throughout all 12 settings. For Qwen2.5-32B coding, keeping both required 86.5 GB vs 19.1 GB for W4 alone. At 1,617.6 GB·s, 19 W4 attempts solved 86.78% versus 69.97% for two W4 attempts and one BF16 attempt.

**How far the evidence goes**

An individual high-precision retry while holding both copies cost the memory-time of roughly 7.4 low-precision attempts on the W4 copy alone. The authors report a smaller 0.44–0.54 point advantage with staged loading or separate pools. These are schedule estimates based on sampled attempts and costs. For an idle high-memory machine, the time-only result can be the relevant one.

**What I would try**

Replay a real arrival trace against a single low-precision model and a shared pool of higher-precision workers. Charge queues, idle residency, transfers and verification. A low-precision retry sweep over temperatures is an important control.

[Appendix B.7 and Table 22](https://openreview.net/pdf?id=ICN47EWhiX) · [Memory accounting](https://openreview.net/forum?id=ICN47EWhiX&noteId=uQDOKvVePA) · [Chair](https://openreview.net/forum?id=ICN47EWhiX&noteId=FrlQzLl3ad) · [Decision](https://openreview.net/forum?id=ICN47EWhiX&noteId=5gBYCkMqLl)

## Ternary recovery — Choose the best ternary starting point before a huge training run

Training · Wrong metric

**The idea**

Prescribe sparsity and preserve group energy so the ternary model closely imitates its teacher immediately. If that initial advantage persists, extra effort on projection should buy a better recovered model.

> “Energy-OPT reaches **the lowest final KL (0.6288) but the lowest GSM8K (41.02)**”
>
> [Reviewer 3aD6 · Official review](https://openreview.net/forum?id=2j2PCoIKdi&noteId=mAB6n5HuGu) · On the final arithmetic test

**What happened**

After 400,000 matched updates on Qwen3-1.7B, Energy-OPT had the best teacher divergence both initially and at the end, 10.17 → 0.6288. It scored last on GSM8K at 41.02%. AbsMean had the worst initial and final divergence, 14.81 → 0.6700, yet topped GSM8K at 47.81%. Energy scored 47.01%.

**How far the evidence goes**

Energy-OPT took 563 H100-hours vs 408 for Energy. Picking the best teacher match after roughly six billion recovery tokens would still select the worst math score of the four. This was one training seed, three decoding seeds and a matched distillation objective distinct from the main pipeline. It does not settle the ranking on other tasks.

**What I would try**

Before another large run, compare how early teacher agreement, free-running accuracy and answer-token margins pick the eventual winner using saved checkpoints. If none rank methods reliably, choose on compute and stability until replication is affordable.

[Tables 1, 7 and 8](https://openreview.net/pdf?id=2j2PCoIKdi) · [Why the ranking reversed](https://openreview.net/forum?id=2j2PCoIKdi&noteId=QNejq5WzAC) · [Chair](https://openreview.net/forum?id=2j2PCoIKdi&noteId=jpaTmgeo7Q) · [Decision](https://openreview.net/forum?id=2j2PCoIKdi&noteId=Bn3o526YQ3)

## Self-training — Use a quantized copy as a cheap teacher

Training · Transfer failure

**The idea**

If the low-bit copy can still recognize correct answers, perhaps it can generate cheap training data. Filter for completed solutions, then train a student on those traces.

> “The 12B penalty **appears largely through increased truncation**, and all learning experiments use one adapter-SFT recipe.”
>
> [Reviewer nrpp · Official review](https://openreview.net/forum?id=J09wbKGDLf&noteId=w60crlJU6r) · On unfinished answers

**What happened**

On a Gemma 4 12B experiment the authors approximately matched the number of solutions and problems. The NF4 learner gained 21.4 points on BF16-source solutions and 2.5 on NF4-source solutions on a holdout selected for partial solvability. The source advantage was 4.6 points on MATH-500. The full-precision learner changed by +0.6 vs −21.7 points on the selected holdout.

**How far the evidence goes**

The 12B sources still differed in correctness, 88.6% vs 83.0%. The authors found a similar gap when they approximately matched correctness too. On 12B, much of the change involved failure to finish. The chair flags this and the limited range of training recipes. Even a good verifier cannot tell us how useful a complete trace is as a training example.

**What I would try**

Pair traces by problem, correctness, finish reason and length. Train small identical adapters and evaluate on untouched tasks. If equalizing completion quality removes the penalty, fix selection before changing the quantizer.

[Figure 1 and matched-coverage analysis](https://openreview.net/pdf?id=J09wbKGDLf) · [Chair](https://openreview.net/forum?id=J09wbKGDLf&noteId=qZNnIIzrUf) · [Decision](https://openreview.net/forum?id=J09wbKGDLf&noteId=yoCa0qOBS7)

## Three experiments worth screening

These pilots target one specific claim each. The costs cover preliminary screens with working code and local weights. No Intel timing is assumed. The failure ranges are my subjective estimates for missing a stated target, conditional on a working reproduction. Treat a confidence interval spanning the target as unresolved. Use fresh prompts and record actual packed bytes before scaling up.

### IncMoE — First choice for a large MoE with ample memory

The reported Mixtral results suggest testing a narrow region near six bits. The authors give perplexity 5.49 and 5.36 at five and six bits. Matching GPTQ-6 at 5.42 takes about 5.54 bits under linear interpolation. Interpolating latency separately from 37.62 to 45.88 ms/token across four to six bits gives 43.97 ms/token there. GPTQ-6 took 44.71. The entire predicted advantage is about 0.74 ms/token and disappears above 5.72 bits. These intermediate timings are estimates, not observations.

The authors measured 6–8% extra executed bits in small batches at the four-bit target. If even 6% carried over, 5.54 would become 5.87. I estimate a 75–90% chance of missing a 5% decode speedup at equal or better perplexity on the reported hardware. Test allocation for the whole batch before deciding which expert slices to fetch. Charge the union of requested slices and compare with both token-level allocation and a fixed checkpoint.

Start with 4 layers × 4 execution targets (4, 5, 5.5, 6) × 3 batch sizes (1, 4, 8) × 2 rules = 96 cached replays. At an assumed 30–90 seconds each that is 48–144 minutes before capture and final model evaluation. Record resident GiB separately. The authors report 44.46 GiB of expert storage. A service with room for only a four-bit model needs a different representation.

[Manuscript](https://openreview.net/pdf?id=DIQey66k9W) · [Quality and latency](https://openreview.net/forum?id=DIQey66k9W&noteId=RUkMaIaCl1) · [Reviewer](https://openreview.net/forum?id=DIQey66k9W&noteId=NBbe6NH2TQ) · [Authors’ narrower claim](https://openreview.net/forum?id=DIQey66k9W&noteId=JQmlwpptKx) · [Stored bytes and five-bit PPL](https://openreview.net/forum?id=DIQey66k9W&noteId=ORlDTtopF8) · [Batch effects](https://openreview.net/forum?id=DIQey66k9W&noteId=JQmlwpptKx) · [Chair](https://openreview.net/forum?id=DIQey66k9W&noteId=teXgkcJKjC) · [Decision](https://openreview.net/forum?id=DIQey66k9W&noteId=XbOkAT9BoG)

### KVLoRA — Best failure to study closely

Use the same short retrieval prompts for every arm and keep the deployed two-bit format fixed. Compare ordinary distillation, a loss emphasizing target lookup, and the same loss with distractors. First check whether uncompressed keys alone restore retrieval. This is a diagnostic with extra bytes, so report it separately.

I estimate a 75–90% chance that simply increasing capacity again misses 90 correct answers out of 180. The reported best count was 12, and the larger training attempt reached 9 on its own prompt set. A new objective should at least double the 12/180 count on a fresh matched set before receiving a longer run. Require a gain on unseen retrieval templates while tracking everyday text loss.

Screen the unadapted model with four key/value precision pairs and 180 shared prompts. At 2,048 tokens each that is about 1.47 million input tokens. At an assumed 500–2,000 tokens/s the forward passes take 12–49 minutes. Training is separate. Three 20M-token arms would consume 60M training tokens per seed.

[Tables 3–4](https://openreview.net/pdf?id=FYmK6zNgGt) · [Larger retry and key test](https://openreview.net/forum?id=FYmK6zNgGt&noteId=SB6CPRMKam) · [Chair](https://openreview.net/forum?id=FYmK6zNgGt&noteId=gP0JZuWQNC) · [Decision](https://openreview.net/forum?id=FYmK6zNgGt&noteId=ZCAHRHSgWj)

### PPCC — Cheapest way to test a weight quantization idea

On cached Llama-3.1-8B activations compare random and selected data. Repeat the HIGGS sensitivity measurement at three noise levels with paired draws. Fit slopes on one split, check signs on another and keep the final GPTQ data unchanged. Include a zero floor on negative scores as a simple control.

I estimate a 55–75% chance that changing the noise level alone fails to recover half the 7.73-point task loss. Stop if sign agreement improves but equal-byte allocations still lose to random data. Even full recovery only restores parity. A new method must ultimately outperform a strong random-data baseline.

Two data rules × three noise levels × two independent draws = 12 sensitivity sweeps. The reported 12–14 minutes on one H100 covers selection for an 8B model only. If one sweep takes s minutes, budget roughly 12s plus selection and the cost of any final builds and benchmarks.

[Manuscript](https://openreview.net/pdf?id=dbB7Ni8kVL) · [Three allocators](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=BpqbVNSjCP) · [Selection cost](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=micJ3IuqG3) · [Chair](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=7R8AqYvIn5) · [Decision](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=TXuklDClQf)
