# Kron-LoRA | Check the operator in another field

[Submission](https://openreview.net/pdf?id=x5HDAixMaK#page=1) · [Rejected](https://openreview.net/forum?id=x5HDAixMaK&noteId=wjW2H6Vn6r) · 12 extracted pages

The [first-use claim](https://openreview.net/pdf?id=x5HDAixMaK#page=2) ranges across parameter-efficient fine-tuning and matrix approximation. [Section 3](https://openreview.net/pdf?id=x5HDAixMaK#page=3) learns A ⊗ (B₁B₂). [qn2e](https://openreview.net/forum?id=x5HDAixMaK&noteId=yUhnkierbC) accepts priority. An independent check changes the classification. [The ICLR 2024 LyCORIS paper, §3, p. 4](https://www.cyber-meow.com/assets/file/LyCORIS.pdf#page=4) already offers LoKr with optional low-rank decomposition of just the right Kronecker factor. Different application, same structural operation. Test what the language-model partition, training schedule or implementation adds. Do not count the combination alone as a new principle.

[sZ8f](https://openreview.net/forum?id=x5HDAixMaK&noteId=u1tr1BShOA) supplies a second, independent test. [Tables 1–3](https://openreview.net/pdf?id=x5HDAixMaK#page=5) compare Mistral KronA at 2.28M parameters and 54.74, the hybrid at 5.74M and 75.22, and LoRA at 21.26M and 74.39. Resize both parents near 5.74M, training each with the same task mixture, before attributing a win to factorization. [Table 4](https://openreview.net/pdf?id=x5HDAixMaK#page=7) saves 227.86 MiB peak with lower throughput. Price a bank of adapters separately. [Table 5](https://openreview.net/pdf?id=x5HDAixMaK#page=8) warrants repeating one order, ARC-Easy to HellaSwag, in which LoRA falls to 3.68 while reversing the order leaves a small gap.

[oJrL](https://openreview.net/forum?id=x5HDAixMaK&noteId=hhERQXNUDi) calls the suite GLUE. [The reply](https://openreview.net/forum?id=x5HDAixMaK&noteId=RcUeWxPFlY) echoes that name despite the [eight listed tasks](https://openreview.net/pdf?id=x5HDAixMaK#page=4). That is a reading error regardless of provenance. [Other](https://openreview.net/forum?id=x5HDAixMaK&noteId=4HzLQmoBP6) [responses](https://openreview.net/forum?id=x5HDAixMaK&noteId=Jnj66mSpht) promise comparisons. The [chair](https://openreview.net/forum?id=x5HDAixMaK&noteId=bPs0f9i59t) still lacks them.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sZ8f](https://openreview.net/forum?id=x5HDAixMaK&noteId=u1tr1BShOA) | 70 | substantive | Uses the actual budget mismatch to propose repartitioning the parent and checks the evaluation recipe. Does not identify LoKr. |
| [oJrL](https://openreview.net/forum?id=x5HDAixMaK&noteId=hhERQXNUDi) | 60 | mixed | Links the storage argument to how many tasks should be tested and catches a cost inconsistency. Misidentifies the benchmark suite. |
| [qn2e](https://openreview.net/forum?id=x5HDAixMaK&noteId=yUhnkierbC) | 50 | mixed | Separates parameter count from peak memory and asks about partitioning. Accepts priority without showing a wider check. |

<!-- checked pages=1-12 reviews=all discussion=all -->
