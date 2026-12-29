# Vector and additive quantization

## Core

- [AQLM (2024)](https://arxiv.org/abs/2401.06118v4) — Reconstructs each group by summing entries from several learned tables. Residual initialization, discrete beam search and continuous updates address the cost of fitting a huge joint dictionary. Its further block tuning makes the distinction between initial encoding and recovery essential. · [Repository walkthrough](../../repository-walkthroughs/006-AQLM.md)

- [QuIP# (2024)](https://arxiv.org/abs/2402.04396v2) — Combines randomized Hadamard preprocessing with a structured eight-dimensional lattice code and block error feedback. This provides a fixed-codebook alternative to fitting layer-specific vectors. The reported pipeline also tunes remaining parameters after compression, which can materially change the result. · [Repository walkthrough](../../repository-walkthroughs/057-QuIP-sharp.md)

- [GPTVQ (2024)](https://arxiv.org/abs/2402.15319v2) — Extends sequential error compensation to groups represented by vector centroids. It connects scalar GPTQ to a joint reconstruction decision, allowing a controlled study of vector dimension. Larger groups make assignment and table estimation more difficult. · [Repository walkthrough](../../repository-walkthroughs/core/2402.15319.md)

## Methods

### Change the unit of representation

- [VPTQ (2024)](https://arxiv.org/abs/2409.17066v2) — Takes vectors down a column across outputs so that one input feature controls a vector decision. Weighted clustering, residual tables and error propagation refine the initial fit. The final result depends on vector orientation, normalization and how many vectors share a table.

- [Pyramid Vector Quantization for LLMs (2024)](https://arxiv.org/abs/2410.16926v2) — Separates a rotated vector’s direction from its amplitude and assigns them distinct budgets. This offers structured control over radial error for both weights and activations. The best split depends on the actual distribution after mixing.

- [HIGGS (2024)](https://arxiv.org/abs/2411.17525v1) — Uses Hadamard mixing and grids optimized for approximately Gaussian coordinates. It avoids fitting a codebook from calibration activations. Predicting model loss from relative distortion still requires checking the assumptions behind its layerwise approximation.

- [AAAC (2026)](https://arxiv.org/abs/2605.08692v2) — Fits two activation-weighted scalar dictionaries and selects one per group. It captures heterogeneous weight distributions without a high-dimensional lookup. Finer selection requires more metadata unless the scale representation has a compatible spare bit.

- [SeedLM (2024)](https://arxiv.org/abs/2410.10714) — Represents a block by a seed selecting a generated basis and compressed coefficients in that basis. The family of available reconstructions grows without storing every vector. Seed search and coefficient precision jointly determine achievable distortion.

- [Q-Palette (2025)](https://arxiv.org/abs/2509.20214v2) — Expands the menu of fractional rates using scalar and vector representations. More finely spaced distortion choices reduce the loss from forcing each layer onto a small set of integer bit widths. The available rates still depend on the actual realizable codes.

### Replace independent nearest-neighbor assignment

- [QTIP (2024)](https://arxiv.org/abs/2406.11235v4) — Uses a bitshift trellis so successive reconstructions share state. The effective vector length can grow without storing one table entry per possible long vector. The state transition, starting condition and search metric become part of the encoder.

- [CurveTQ (2026)](https://arxiv.org/abs/2610.09212) — Inserts conditional curvature weights from an LDL factorization into the branch cost of a trellis search. This offers an alternative to mixing away variation in the native coordinates. Its leverage depends on how much curvature varies within coding blocks.

- [Message-Passing Quantization (2026)](https://arxiv.org/abs/2610.32127) — Retains approximate posterior information over candidate codewords before refining a hard solution by block coordinate descent. This delays irreversible decisions. Approximate message passing can be sensitive to model mismatch and the structure of the measured input covariance.

### Refit the encoder or recover the compressed model

- [Two-pass Trajectory Calibration (2026)](https://arxiv.org/abs/2612.37417v1) — Refits a codebook to the values actually encountered during error feedback. An improvement on saved inputs can reverse when earlier decisions change those inputs. A fresh pass and an acceptance test separate the two objectives.

- [PV-Tuning (2024)](https://arxiv.org/abs/2405.14852v2) — Alternates updates of shared values with updates to the discrete assignments of compressed parameters. It gives additive and vector codes a recovery route beyond a straight-through estimator. Its convergence conditions are restricted and its extra training data must be charged separately from the initial fit.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#p7)

[AQLM](../../../output/main-conference.html#paper-Q066) · [QTIP](../../../output/main-conference.html#paper-Q369) · [QuIP#](../../../output/main-conference.html#paper-Q082) · [CodeGEMM](../../../output/main-conference.html#paper-Q412) · [GLVQ](../../../output/main-conference.html#paper-Q439) · [NestQuant](../../../output/main-conference.html#paper-Q133) · [Q-Palette](../../../output/main-conference.html#paper-Q405) · [RSAVQ](../../../output/main-conference.html#paper-Q398) · [RWKVQuant](../../../output/main-conference.html#paper-Q144) · [GSRQ](../../../output/main-conference.html#paper-Q186) · [Proteus](../../../output/main-conference.html#paper-Q244) · [S-Quant](../../../output/main-conference.html#paper-Q234) · [UniSVQ](../../../output/main-conference.html#paper-Q233)

### Manuscript studies

#### I.7.1 · Extreme Compression of Large Language Models via Additive Quantization

**ICML 2024 · #066** · Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf) · [Proceedings](https://proceedings.mlr.press/v235/egiazarian24a.html) · [OpenReview](https://openreview.net/forum?id=5mCaITRTmO)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=1) · [pp. 3–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=3) · [pp. 16–18](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=16)

AQLM replaces a group of weights with several small indices. Each index selects a vector from a different learned dictionary, and their sum approximates the original group. A beam search keeps several promising combinations of indices while minimizing the error in the layer’s output.

The authors alternate discrete code selection with updates to the dictionary entries and scales. Once the linear layers in a transformer block have been converted, they use the original block outputs as targets and optimize the remaining continuous parameters with Adam. The converted block then produces the input for the next block. This local calibration stage precedes any additional optimization of the entire network.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=3) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=7) · [pp. 16–18](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=16)

The authors compare several Llama 2 sizes at different effective storage rates, including a sweep between two and three bits for the 13B model. They also report a separate set of results after end-to-end fine-tuning.

The main comparison reports the average bits per parameter for each configuration. In addition to WikiText-2, Table 1 gives C4 perplexity and a five-task average over WinoGrande, PIQA, HellaSwag and the two ARC variants. For the 13B model the C4 scores at 2.19 and 2.53 bits are 7.16 and 6.82 respectively. Table 4 evaluates the subsequent fine-tuning stage.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=1) · [pp. 7–9](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=7) · [pp. 16–18](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=16)

The 7B model reached WikiText-2 perplexity 5.21 at 4.04 bits. The authors give 5.59 for strict two-bit 13B in the text. Table 1 reports 5.37 and 5.13 for 13B at 2.19 and 2.53 bits. After end-to-end fine-tuning, 13B at 2.19 bits reached 5.22 (Table 4).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=8)

> “the Pareto-optimal bitwidth for AQLM appears to be around 2.5 bits per parameter”

##### Our interpretation of the idea

More parameters give a model additional ways to capture the structure of language. If representing each parameter too coarsely destroys much of that structure, a smaller model can still provide better predictions within a similar memory allowance. Rates just above two bits matter here because they reveal how quickly the ranking changes. Fine-tuning can move that crossover again.

#### I.7.2 · QTIP: Quantization with Trellises and Incoherence Processing

**NeurIPS 2024 · #369** · Albert Tseng, Qingyao Sun, David Hou, Christopher De Sa

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=1) · [pp. 3–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=3) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=8)

QuIP# assigns a short block of weights to a vector in a table. QTIP represents a longer sequence of weights as a path through a trellis. At each position the decoder uses the current state and the next bits to recover a value and advance to another state. Many possible sequences share parts of the same path.

To encode the weights, the authors search the trellis for a path with low reconstruction error. For every state at the current position they keep the least costly route into it and record the preceding state. A final backward pass through these records recovers the sequence of choices. The decoder follows the stored choices going forward. The number of active states determines how many candidate histories the encoder must compare at a given position.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=1) · [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=5) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=8)

The authors apply these representations to the 8B and 70B Llama 3 checkpoints. They report WikiText-2 perplexity and performance on individual question-answering tasks, including the ARC-Easy science questions, at the same nominal weight precision.

The Llama 3 table uses a context of 8,192 tokens for the perplexity evaluation. The authors report multiple weight precisions for both methods. The three-bit comparison below pairs each compressed checkpoint with the original model of the same size and lists ARC-Easy separately from the language-model loss.

##### Reported results  ·  [pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=5) · [pp. 8–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=8)

In Table 7, uncompressed Llama 3 70B and 8B score 86.9 and 80.1 on ARC-Easy. At three bits, QuIP# scores 36.6 and 77.4 respectively, with WikiText-2 perplexities of 3.59 and 6.27. Three-bit QTIP scores 77.8 and 79.3 on the same task.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/6de2e84b8da47bb2eb5e2ac96c63d2b0-Paper-Conference.pdf#page=1)

> “TCQ uses a stateful decoder that separates the codebook size from the bitrate and effective dimension.”

##### Our interpretation of the idea

We give the science questions particular weight because they expose a failure that lower perplexity would miss. The floating-point 70B model starts ahead of 8B on these questions. At three bits the order reverses for QuIP# even though next-token prediction still favors the larger model. We would check the evaluation pipeline and the rounding procedure before attributing that discrepancy to vector dimension alone.

#### I.7.3 · QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks

**ICML 2024 · #082** · Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa

[Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf) · [Proceedings](https://proceedings.mlr.press/v235/tseng24a.html) · [OpenReview](https://openreview.net/forum?id=9BrydUVcoe)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=5) · [pp. 20–21](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=20)

QuIP# applies a randomized Hadamard transform to spread the contribution of large weight entries across coordinates. It rounds groups of transformed weights to vectors from a dictionary and stores one index per group. The E8P dictionary takes its representatives from a structured lattice in eight dimensions.

Eight weights at two bits apiece provide a sixteen-bit index. The lattice construction lets many vectors share the same list of absolute magnitudes. The decoder retrieves those magnitudes and applies a pattern of signs. A parity constraint determines the eighth sign from the other seven and the selected pattern, reducing how many distinct vectors must appear explicitly in the lookup table.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=5) · [pp. 20–21](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=20)

The authors compare the structured E8P dictionary with representatives learned by clustering Gaussian samples. In Table 7 they fix the model at Llama 2 70B, use eight-dimensional codes at two bits per weight and evaluate 4,096-token contexts without fine-tuning.

Table 7 also includes a four-dimensional lattice at two bits per weight and larger versions of the four- and eight-dimensional lattices at higher storage rates. The uncompressed reference gives perplexities of 3.120 and 5.533 on WikiText-2 and C4 respectively. The storage discussion separates the bits in a weight index from the size of the dictionary used during decoding.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=1) · [pp. 5–7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=5) · [pp. 20–21](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=20)

At two bits, k-means gave perplexity 4.452 on WikiText-2 and 6.925 on C4 versus 4.156 and 6.535 for E8P. The authors store the k-means entries in FP16 and the E8P entries as four-bit integers (Appendix C.3 and Table 7).

##### From the paper  ·  [p. 20](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tseng24a/tseng24a.pdf#page=20)

> “Finally, we observe that empirically, E8P actually outperforms K-means”

##### Our interpretation of the idea

Once the transformed weights look approximately Gaussian, fitting a dictionary to Gaussian samples seems a natural way to distribute its entries. Typical reconstruction error may still give too little weight to rare directions that affect predictions. The structured dictionary also exploits symmetry for storage. Evaluating both perplexity and table size tests what the learned alternative buys.

#### I.7.4 · CodeGEMM: A Codebook-Centric Approach to Efficient GEMM in Quantized LLMs

**NeurIPS 2025 · #412** · Gunho Park, Jeongin Bae, Byeongwook Kim, Baeseong Park, Jiwon Ryu, Hoseung Kim, Se Jung Kwon, Dongsoo Lee

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3151e460c41ba67dc55412861184ef35-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=1) · [pp. 5–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=5)

A codebook replaces a group of weights with a short index. AQLM can use one 16-bit index to choose a vector from 65,536 entries. It can also add two vectors, each selected by an eight-bit index from 256 entries. CodeGEMM computes products with representative vectors once and then looks up partial sums.

For a given input the product of an input segment and a representative weight vector is the same wherever that vector occurs at that position. CodeGEMM builds a table of these products for each input tile. The weight indices then select the partial sums needed for each output coordinate. Changing the number of indices changes both the number of lookups and the number of candidate entries for which products can be prepared.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=1) · [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=7)

The authors time the unfused linear operations in one Llama 3 decoder block on an A100. They sum the operation times for each AQLM layout, the FP16 cuBLAS reference and their own kernel.

Table 2 uses two-bit weight representations for the compressed Llama 3 models. The sixteen bits in the AQLM comparison encode a group of weights. The benchmark sums kernel latencies in microseconds for the linear operations within a block. It includes the 8B and 70B layer shapes and a dense FP16 implementation of the same matrix multiplications.

##### Reported results  ·  [pp. 7–8](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=7)

For the 8B model, the one-index AQLM layout takes 645.51 µs, the two-index layout 250.12 µs and FP16 cuBLAS 332.45 µs. For the 70B model, the corresponding times are 2,285.5, 674.67 and 1,111.36 µs.

##### Further evidence  ·  [p. 10](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=10)

In Table 5 the authors run a complete Llama 3.1 70B decoder and pair throughput with mean accuracy over MMLU, WinoGrande, HellaSwag and the two ARC tests. With group size 128, CodeGEMM uses 2.125 bits per weight and gives 51.2 tokens per second and 70.11% accuracy. Reducing the group size to 32 costs 2.500 bits and gives 49.1 tokens per second and 73.15%. AQLM with one 16-bit index averages 2.055 bits per weight, 5.5 tokens per second and 73.89% accuracy.

##### From the paper  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/3151e460c41ba67dc55412861184ef35-Paper-Conference.pdf#page=7)

> “AQLM-1×16 suffers from significantly higher latency due to inefficient dequantization caused by its large codebook … which exceeds on-chip cache capacity.”

##### Our interpretation of the idea

We see the AQLM baselines as the revealing comparison. Replacing one lookup by two can save time if the smaller tables stay on chip. A storage estimate that accounts only for indices would predict a tie. These measurements also leave out attention and scheduling, so we would avoid converting the kernel ratio directly into a user-facing speedup.

#### I.7.5 · Learning Grouped Lattice Vector Quantizers for Low-Bit LLM Compression

**NeurIPS 2025 · #439** · Xi Zhang, Xiaolin Wu, Jiamang Wang, Weisi Lin

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a0183ad2088503d707669e1d222bc8c4-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=4) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=8)

GLVQ groups weight vectors and fits a separate lattice to each group. Its decoder uses integer coordinates and a small matrix to generate the representative vector for a group of weights. The comparison includes a one-dimensional GPTVQ configuration and AQLM, which adds vectors selected from several tables.

The encoder searches for integer coordinates whose image under a learned basis lies close to a weight vector. The authors discuss approximate nearest-point search and how the basis enters the reconstruction error. A basis shared over a group of vectors is stored once. The decoder combines that basis with each vector’s integer coordinates. The paper implements versions that represent different numbers of weights together.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=8)

The authors evaluate these two-bit representations on Llama 2 7B. They report perplexity and measure the number of tokens generated per second on an RTX 4090, including a timing run with the uncompressed checkpoint.

The speed table lists generation in tokens per second and WikiText-2 perplexity for the 7B and 70B models separately. On the same 7B run the eight-dimensional GLVQ version gives 102.3 tokens per second and 5.87 perplexity. The figures below use the 32-dimensional version together with the scalar and additive alternatives.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=8)

On an RTX 4090 with Llama 2 7B, GPTVQ-1D gives perplexity 10.1 at 143.5 tokens/s, AQLM 6.59 at 20.6 tokens/s and GLVQ-32D-u 5.55 at 100.2 tokens/s. The original model generates 33.1 tokens/s.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/a0183ad2088503d707669e1d222bc8c4-Paper-Conference.pdf#page=1)

> “assigns each group of weights a customized lattice codebook, defined by a learnable generation matrix”

##### Our interpretation of the idea

We would have picked AQLM over the scalar baseline if we had looked only at perplexity. The throughput result reverses the decision when faster decoding is a requirement. We would still hesitate to attribute the difference to codebook structure alone. The GPU kernels and their maturity can affect that ranking as much as the stored representation.

#### I.7.6 · NestQuant: nested lattice quantization for matrix products and LLMs

**ICML 2025 · #133** · Semyon Savkin, Eitan Porat, Or Ordentlich, Yury Polyanskiy

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf) · [Proceedings](https://proceedings.mlr.press/v267/savkin25a.html) · [OpenReview](https://openreview.net/forum?id=4OWGON33HE)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=1) · [pp. 3–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=3) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=9)

Rounding each coordinate separately places vectors on a rectangular grid. NestQuant encodes a group of coordinates together using a finer lattice inside a region defined by a coarser lattice. The region controls how many distinct codes must be stored. The authors use a Gosset lattice to place more of those codes in the region occupied by typical weight and activation vectors.

The implementation works with eight coordinates at a time. It distinguishes ordinary rounding to a nearby lattice point from overload, where the nearest point lies outside the region that the code can represent. Increasing the scale expands that region and simultaneously increases the squared distance between neighbors. The paper analyzes both contributions when choosing the scale for a block.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=1) · [pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=3) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=9)

The Llama 3 8B experiment begins with weights alone, adds cached keys and values, then includes rounding of activations. For each setting the authors report WikiText-2 perplexity and the rate per entry before and after compressing scale coefficients with zstd.

Table 3 varies the lattice parameter across 8, 10, 12 and 14. At the two endpoints the stored rates before compressing the scales are 3.25 and 4.06 bits per entry. The reference perplexity of the original model is 6.139. Each row evaluates the same three combinations of compressed tensors.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=3) · [p. 9](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=9) · [p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=15)

Table 3 reports Llama 3 8B WikiText-2 perplexity of 6.700 with weights alone, 6.968 with KV added and 7.989 once activations are included at 3.18 bits per entry after scale compression. At 3.99 bits the sequence is 6.308, 6.379 and 6.633.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/savkin25a/savkin25a.pdf#page=1)

> “a drop-in quantizer for any matrix multiplication step”

##### Our interpretation of the idea

Fixed weights can be encoded once. Activations have to represent whatever the current prompt produces, including occasional large values, and errors can affect the entries later written to the cache. The final step of the sweep therefore measures the cost of activation rounding in an already compressed network. An activation-only run would help distinguish its independent cost from that interaction.

#### I.7.7 · Q-Palette: Fractional-Bit Quantizers Toward Optimal Bit Allocation for Efficient LLM Deployment

**NeurIPS 2025 · #405** · DEOKJAE LEE, Hyun Oh Song

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/10df8641edc837ca49360d5fb1d182f0-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=1) · [pp. 4–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=4) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=8)

Q-Palette includes several ways to encode weights after a rotation brings their distribution closer to a Gaussian. Some versions round weights individually, others encode vectors, and a trellis version links a sequence of code choices. A code covering multiple weights can spend a fractional number of bits per weight on average.

The authors start from a total memory constraint and assign real-valued bit budgets to layers using their sizes and estimated distortion costs. To implement intermediate rates they consider codes spanning multiple entries. In the trellis version a sliding group of bits identifies the next block of reconstructed weights. Neighboring groups overlap, so the encoder has to account for which values can follow one another when choosing the sequence.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=1) · [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=8)

In the three-bit comparison the authors evaluate their trellis quantizer and QTIP without calibration examples. They report perplexity on WikiText-2 and average task accuracy on three sizes of language model.

The table separates data-free methods from methods that see examples during calibration. The TCQ-3 comparison uses a three-bit trellis throughout. The paper also includes a mixed allocation under a three-bit average budget. On Llama 3.1 8B that separate configuration gives 6.28 perplexity and 67.5 average accuracy.

##### Reported results  ·  [pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=8)

At three bits on Llama 3.1 8B, WikiText-2 perplexity moves from 6.81 with QTIP to 6.78 with TCQ-3. Average accuracy moves from 66.9 to 66.0. Both metrics favor TCQ-3 on the 1B and 3B models.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/10df8641edc837ca49360d5fb1d182f0-Paper-Conference.pdf#page=1)

> “fractional-bit quantizers that range from trellis-coded quantizers offering near-optimal distortion to simpler vector and scalar quantizers optimized for faster inference”

##### Our interpretation of the idea

We would hesitate to choose a decoder on the strength of a 0.03 improvement in perplexity when its downstream mean moves in the opposite direction. The smaller checkpoints support a different decision, so averaging over sizes would blur this tradeoff. Per-task differences and variation over repeated runs would matter before declaring a regression.

#### I.7.8 · RSAVQ: Riemannian Sensitivity-Aware Vector Quantization for Large Language Models

**NeurIPS 2025 · #398** · Zukang Xu, Xing Hu, Qiang Wu, Dawei Yang

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/022a921af644da887f5930377f9d53d6-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf#page=1) · [pp. 5–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf#page=5)

RSAVQ represents groups of weights by indices into a table of vectors. The method uses Fisher information to estimate which directions in parameter space are sensitive to perturbations. It uses that estimate to guide the direction of the approximation error and allocates the available bits according to channel sensitivity.

The authors decompose a proposed rounding error according to its effect on the model under the Fisher metric. They use the natural gradient direction to adjust that error. A separate computation assigns a sensitivity to each weight channel. The logarithms of the channel scores determine each channel’s share of the layer budget. The authors round those allocations and group channels so several of them can use the same codebook.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf#page=1) · [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf#page=7)

The authors measure language-model perplexity and zero-shot accuracy for several model families. A separate evaluation measures the number of tokens generated per second. The accuracy and throughput comparisons cover different checkpoints.

The calibration examples are drawn from RedPajama. In the two-bit evaluation the authors report perplexity on held-out text separately from the average of several zero-shot tasks. Their generation benchmark identifies the checkpoint used for the speed measurement in its own table. The numerical results below retain both model names.

##### Reported results  ·  [pp. 7–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf#page=7)

In Table 2, two-bit RSAVQ on Llama 3 8B gives 8.79 perplexity and 61.72 average zero-shot accuracy. FP16 gives 6.14 and 68.66. The paper reports 60.60 tokens per second on a different model, Llama 2 7B.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf#page=1)

> “project quantization errors onto low-sensitivity directions in the parameter space”

##### Our interpretation of the idea

A small reconstruction error is attractive only insofar as it preserves predictions the deployment cares about. We would insist on quality and timing for the same checkpoint before making that decision. Attaching another model’s speed to the best quality row can describe a configuration that was never measured.

#### I.7.9 · RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization

**ICML 2025 · #144** · Chen Xu, Yuxuan Yue, Zukang Xu, Xing Hu, Jiangyong Yu, Zhixuan Chen, Sifan Zhou, Zhihang Yuan, Dawei Yang

[Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf) · [Proceedings](https://proceedings.mlr.press/v267/xu25at.html) · [OpenReview](https://openreview.net/forum?id=UOw6Qt0qYU)

##### What the paper does  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=1) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=5)

RWKV carries information forward through recurrent states and combines some signals by multiplying corresponding coordinates. RWKVQuant inspects each weight distribution to select between rounding individual values and assigning vectors to a learned codebook. It chooses vector quantization when its proxy detects outliers and adapts the codebook optimization to the model’s elementwise products.

The first screening step applies a coarse test for unevenness across a weight distribution. A matrix below that threshold undergoes a second test for unusually large values within local groups. Both tests must pass for scalar quantization. A matrix exceeding either threshold receives a vector codebook, including cases where only a small part of the matrix contains extreme values.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=1) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=6)

The comparison includes nearest rounding, activation-aware weight scaling with AWQ and rotations with QuaRot on recurrent models from two RWKV generations. The authors evaluate LAMBADA perplexity and average accuracy on nine zero-shot tasks at two baseline storage rates.

The bit count includes scale storage for scalar methods and the codebook for vector methods. RWKVQuant sets the thresholds per model to put nine tenths of layers at 3.25 bits with scalar quantization and the rest at 3.5 bits with vector quantization. Calibration uses 128 examples from the corresponding test data.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=3) · [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=6) · [p. 15](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=15)

At 3.25 bits per weight on RWKV6-14B, RTN gave 3.34 LAMBADA perplexity and 61.16 average accuracy across nine tasks. AWQ gave 8.18 and 49.35, QuaRot 14.05 and 54.76 (Table 2).

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25at/xu25at.pdf#page=1)

> “a coarse-to-fine proxy capable of adaptively selecting different quantization approaches by assessing the uniformity and identifying outliers in the weights”

##### Our interpretation of the idea

A transform that works between consecutive matrix multiplications can be difficult to move through an elementwise product without changing the function. Repeated use of the resulting state could also magnify a small one-step error. Comparing outputs before rounding, after rounding one step and after a long sequence would separate a problematic transform from recurrent accumulation.

#### I.7.10 · GSRQ: Gain-Shape Residual Quantization for Sub-1-bit KV Cache

**ICML 2026 · #186** · Soosung Kim, Minjae Park, Eui-Young Chung, Jaeyong Chung

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf) · [Proceedings](https://proceedings.mlr.press/v306/kim26bf.html) · [OpenReview](https://openreview.net/forum?id=HoRGEhSUdN)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=1) · [p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=5) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=7)

Vector quantization replaces a cached vector with a representative learned from a cluster of examples. GSRQ separates how long a vector is from which direction it points when fitting those representatives. It then subtracts the chosen approximation and applies another codebook to the remaining error. The stored sequence of code indices describes the sum of those corrections.

The codebook fit assigns different weights to tokens according to the gradient of the language-model loss with respect to each vector. The algorithm scales the gradient norms relative to their sample median and takes the logarithm of one plus the result. The same token weights apply to each successive residual, so the initial sensitivity measurement influences every code assigned to a vector.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=6)

The authors compare CQ, AntKV and GSRQ on three language models at several matched rates below and above one bit. They compute perplexity separately for WikiText-2 and C4.

The perplexity test uses the base checkpoints of Llama 2 7B, Llama 3 8B and Mistral 7B, with a separate FP16 reference on each corpus. The instruction-tuned checkpoints appear in a different evaluation on LongBench and GSM8K, for which the authors calibrate using SlimPajama.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=1) · [pp. 7–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=7)

Table 1 shows CQ at one bit on Llama 3 8B rising from FP16 perplexities of 5.54 to 9.56 on WikiText-2 but 7.10 to 81.74 on C4. At 0.75 bits WikiText-2 worsened further to 11.18 while C4 improved to 72.05. GSRQ at one bit gave 7.20 and 8.92.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kim26bf/kim26bf.pdf#page=1)

> “Euclidean centroid averaging can induce centroid shrinkage, which weakens the angular alignment term in the l2 distortion and makes directional preservation harder.”

##### Our interpretation of the idea

The average of vectors pointing in different directions can be much shorter than any one of them. A shrunken representative could change both the strength of an attention score and which token receives weight. The unusual improvement for CQ on C4 at a lower rate deserves a check across codebook seeds and individual documents before attributing it to bit width.

#### I.7.11 · Proteus: Lookup-Free Trellis-Coded Quantization by Lattice-Breaking Compute Codes for 2-Bit LLMs

**ICML 2026 · #244** · Zhengwu Yang, Xunchao Li, Ke Cheng, Kunlong Liu, Jianfeng Yang, Haoshuang Wang, Kaipeng Deng, Qingqing Dang, Yanlin Sha, Yanjun Ma, Dianhai Yu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf) · [Proceedings](https://proceedings.mlr.press/v306/yang26ah.html) · [OpenReview](https://openreview.net/forum?id=SHYZM21zO7)

##### What the paper does  ·  [pp. 1–4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf#page=8)

In trellis coding, consecutive decoded weights depend on overlapping windows of a shared bit stream. A decoder can use each window as an index into a table of numerical values. Proteus replaces that lookup with integer mixing and a layer-specific affine transformation. The authors select a generator from a pool of candidates for each layer.

For each candidate generator the encoder searches for a sequence of compatible windows. It uses a Viterbi search over the trellis together with blockwise rounding and compensation. The layer score measures reconstruction error weighted by a curvature matrix and normalized by the corresponding magnitude of the original layer. This search fixes the integer mixing parameters and packed weight stream used at inference.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf#page=8)

The authors compare against QTIP at several weight widths and report both the observed memory bandwidth and the number of tokens generated per second. They also vary the decoding batch size.

Table 5 measures steady-state generation on one NVIDIA H800 at batch size one. Timing begins after warmup and excludes prompt processing. The bandwidth calculation uses the same decoding interval. Table 6 keeps Llama-2-7B weights at two bits and compares batches of 1, 16, 32 and 64.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf#page=1) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf#page=8)

On Llama-2-70B at two bits Proteus reduces observed bandwidth from QTIP’s 1,020 to 740 GB/s without improving throughput (36.29 to 36.28 tokens/s). On 7B the throughput ratio ranges from 0.95× at batch 16 to 1.05× at batch 32 (Tables 5–6).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yang26ah/yang26ah.pdf#page=8)

> “both kernels are HBM-bound, so PROTEUS and QTIP achieve comparable throughput.”

##### Our interpretation of the idea

The premise is attractive when fetching weights limits generation speed. A table small enough to stay on the chip changes the calculation. Generating each value arithmetically then competes with a fast local read. To price that trade, compare the two decoders while a second workload consumes the freed bandwidth. A single request’s latency would miss any gain in total server capacity.

#### I.7.12 · S-Quant: Rethinking Weight Quantization with Seed-Based Generation

**ICML 2026 · #234** · Mingzi Wang, Lancheng Zou, Shuo Yin, Zhuolun He, Bei Yu

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf) · [Proceedings](https://proceedings.mlr.press/v306/wang26lw.html) · [OpenReview](https://openreview.net/forum?id=HbopJMswYa)

##### What the paper does  ·  [pp. 1–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=1)

S-Quant stores a recipe for reconstructing each block of a language model’s weights. A short seed initializes a linear feedback shift register, a circuit that generates a reproducible stream of bits. The decoder uses those bits to generate several basis matrices and combines them with coefficients specific to the block. Only the seed and coefficients need to be read for that reconstruction.

The encoder starts with two basis matrices and tries candidate seeds. For each seed it solves a least-squares problem for the coefficients, then measures the fraction of the original block’s squared magnitude explained by the reconstruction. If the best candidate falls below a threshold, the search repeats with one more basis matrix. Consecutive blocks share a scale when their coefficients are rounded to eight-bit integers.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=6)

The authors compare prediction quality with other weight formats and evaluate the area, energy and latency of dedicated decoding hardware.

The WikiText-2 comparison starts from pretrained checkpoints. S-Quant and SeedLM take no calibration examples. AWQ and OmniQuant use channel-wise scaling in the four-bit comparison, and the authors omit subsequent fine-tuning for OmniQuant and QuIP#. They run a separate set of zero-shot tasks with the Language Model Evaluation Harness.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=1) · [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=3) · [pp. 6–7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=6)

On Llama-3-70B WikiText-2, perplexity is 3.6 at 3.8 bits with S-Quant versus 3.8 at four bits with SeedLM and 2.9 at FP16. At 2.7 bits S-Quant reaches 5.4 (Table 2). QuIP# entries marked out of memory omit perplexity. The authors estimate speedup on a dedicated accelerator.

##### From the paper  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lw/wang26lw.pdf#page=1)

> “We partition each weight tensor into fixed-size blocks and assign a single seed to each block.”

##### Our interpretation of the idea

The appeal is the chance to replace a costly read from memory with a few cheap operations close to the multiplier. I would first check how many coefficient reads and generator cycles are needed per weight at matched perplexity. On a processor already busy with integer arithmetic, a shorter stored representation could move the bottleneck into the decoder.

#### I.7.13 · UniSVQ: 2-bit Unified Scalar-Vector Quantization

**ICML 2026 · #233** · Haoyu Wang, Haiyan Zhao, Xingyu Yu, Zhangyang Yao, Xu Han, Zhiyuan Liu, Maosong Sun

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf) · [Proceedings](https://proceedings.mlr.press/v306/wang26lg.html) · [OpenReview](https://openreview.net/forum?id=kVBDNMTGWh)

##### What the paper does  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=1) · [pp. 5–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=5)

UniSVQ represents groups of weights with points on an integer lattice that can be stretched, rotated and shifted by a learned transformation. The resulting codebook has adjustable geometry while retaining integer coordinates for computation. The authors first redistribute values with a randomized Hadamard transform and fit the quantization grid, then refine blocks of the model using reconstruction error.

The grid specifies which vectors can be stored. The authors use LDLQ to choose among them sequentially, factoring the input Hessian into a triangular matrix, a diagonal matrix and the transpose of the triangular factor. After a group is assigned, its error contributes to an adjustment of the remaining columns. The off-diagonal entries of the factorization determine the adjustment coefficients.

##### How the authors studied it  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=6)

The authors use Qwen3 8B to test how the starting grid and subsequent fine-tuning affect the final model. Table 2 replaces the random orthogonal initialization with a D4 lattice generator in one run and omits fine-tuning in a separate run. It reports the mean zero-shot accuracy and the fraction of the uncompressed model’s accuracy retained by each configuration.

Table 5 switches to Llama 3 8B and tests two-bit quantization with and without the randomized Hadamard transform. The authors evaluate both next-token prediction on WikiText and accuracy on question-answering tasks. The FP16 model and GPTQ provide reference scores for this second checkpoint.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=1) · [pp. 6–8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=6)

On Qwen3 8B, the zero-shot mean was 67.95 with the proposed initialization, 61.00 with a D4 lattice generator and 66.99 without fine-tuning (Table 2). On Llama 3 8B, removing randomized Hadamard preprocessing raised WikiText perplexity from 20.04 to 8,314.12 (Table 5).

##### From the paper  ·  [p. 8](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26lg/wang26lg.pdf#page=8)

> “Removing RHT leads to near-random performance.”

##### Our interpretation of the idea

A lattice can pack points efficiently under a symmetric distance measure while placing them poorly for the weight groups of a trained network. Preprocessing changes the distribution those points must cover. The two experiments suggest checking geometry both before and during fitting, although their different checkpoints prevent a direct comparison of the importance of the two steps.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### A two-bit checkpoint decodes more slowly than FP16

If decoding is limited by reading weights, a smaller file should generate more tokens per second. In [QuIP#, ICML 2024, §6.3 and Table 6](https://proceedings.mlr.press/v235/tseng24a.html), Llama-2-7B on an RTX 4090 generates 33.1 tokens/s in FP16, 20.6 with the tested two-bit AQLM implementation and 106.3 with two-bit QuIP#. The authors point to irregular reads from a 1 MiB codebook per layer that exceeds L1 capacity.

**Control.** Time the same complete generation loop, including decoding the indices. [AQLM, ICML 2024, Table 5](https://proceedings.mlr.press/v235/egiazarian24a.html) reports a speedup on a single gate projection on an RTX 3090. Both observations can hold. Kernel scope, device and implementation matter.

### A dictionary with 64 times as many entries loses all five tasks

At about one stored bit per weight on Llama-2-7B, [PV-Tuning, NeurIPS 2024, Appendix M, Table 10](https://proceedings.neurips.cc/paper_files/paper/2024/file/091166620a04a289c555f411d8899049-Paper-Conference.pdf#page=32) compares 14-bit indices over 16 weights with 8-bit indices over eight weights. Switching to the smaller dictionary cuts WikiText-2 perplexity from 8.28 to 7.62 and C4 from 10.37 to 9.73. All five individual zero-shot scores rise.

**Calculation.** Over sixteen weights the smaller dictionary permits 256 × 256 index pairs, versus 16,384 joint choices. The latter can encode cross-group structure. Measure which benefit survives matched file size and fitting time. The five appendix scores average 50.21% for the larger dictionary, while the main table prints 50.66%.

## Future work

### How far can a table travel between layers?

AQLM learns tables from individual weight populations. QuIP# relies on a shared structured geometry. Explore intermediate sharing by fitting a transfer matrix whose entries measure the loss of borrowing another layer’s table after refitting only scales and assignments. Cluster by transfer loss or by weight statistics and reinvest saved bits in residual tables. Reserve layers from a different checkpoint. If the clusters fail to transfer, estimate whether rotation or normalization can remove the incompatibility.

### Is vector orientation a property of the quantizer or the data?

GPTVQ and VPTQ couple different coordinates in a single decision. Give a solver horizontal, vertical and small rectangular tiles with equal vector length and table size. Derive the conditional metric for each tile after eliminating still-free coordinates. Test whether its spectrum predicts which shape wins on unseen activations. Randomly permuting rows should remove any benefit tied to their original neighborhood. An advantage surviving that control would point to the compensation rule itself.

### How much improvement is lost in additive search?

AQLM searches over sums whose number grows exponentially in the number of tables. Develop lower bounds from convex relaxations of the remaining choices, then use branch and bound on small instances to certify the distance from a beam solution to the optimum. Measure the gap under full output error and a diagonal approximation. If search is already near optimal on difficult groups, improving table geometry should take precedence over expanding the beam.

### Can codebook learning anticipate the next compensation pass?

Two-pass Trajectory Calibration separates fitting saved lookup inputs from replay. For fixed indices, optimize the original output loss directly in table space. Then predict which assignments might cross their nearest-neighbor boundaries during a proposed step. Compare conservative updates with proposals that deliberately cross a few early boundaries. Track gains from changed and unchanged assignments separately. A high acceptance rate paired with low total improvement would warn against using stability as the optimization target.

### When should a trellis spend bits on its initial state?

QTIP introduces dependence across neighboring groups. At a reset, the encoder can fix the start state, signal it or constrain the path to end where it began. Derive the net distortion cost of each rule at an identical total bit budget including every reset. Test short blocks with concentrated curvature near their ends and randomly shifted boundaries. If the apparent benefit vanishes after charging state bits, it came from extra capacity.

### Do rotation and curvature weighting really substitute for each other?

CurveTQ puts conditional weights into the trellis search. QTIP reduces anisotropy by mixing. Construct weight and input populations with independently controlled marginal tails, covariance eigenvalues and eigenvector alignment. Cross rotation with curvature weighting while holding the trellis, reset policy and feedback order fixed. Derive when a coordinate-weighted branch cost reproduces the full output metric. A remaining gap under matched diagonals would identify information lost in correlations or in the feedback schedule.

### Can a projector predict the value of a residual table?

VPTQ learns another table for errors remaining after the first assignment. Some residual energy lies along directions that scarcely affect outputs. Estimate the possible gain from the residual covariance under the relevant conditional metric before training a second table. Use a bound to choose between a wider first table, a second table and finer normalization. Compare with exhaustive choices on small layers. Loose bounds near the allocation boundary would limit their usefulness.

### Which posterior information survives hard decoding?

Message-Passing Quantization keeps uncertain code assignments alive while neighboring decisions evolve. Test whether the posterior needs to retain multiple explicit codewords or whether a mean and covariance are sufficient. Construct blocks with two separated modes sharing the same first two moments as a diffuse alternative. Compare against exact enumeration at small sizes, then test whether posterior entropy identifies the blocks where extra search pays. Miscalibrated confidence could make selective refinement worse than a uniform budget.

### Can an implicit codebook learn its distribution without memorizing layers?

SeedLM generates candidate bases, while HIGGS assumes a target distribution after mixing. Fit a small shared generator to residual structure left by the rotation, charging every parameter and every seed. Compare with learned explicit tables and fixed generators at identical rate and fitting cost. Hold out model families with different weight tails. A gain confined to the training layers would suggest that the generator acts as an expensive private dictionary.

### Does fine-tuning improve the table or compensate elsewhere?

PV-Tuning can alter both assignments and shared values. QuIP# can improve a model while holding compressed matrices fixed. Start from the same encoded checkpoint and allow only assignment changes, only table updates, only neighboring scales and normalization, or their combinations. Match training tokens and report the number of discrete edits. Transfer the adapted tables back into the original surrounding network. A loss of all gains after transplantation would reveal dependence on cross-layer coadaptation.
