# How many bytes does a PTQ layout use?

**Count the serialized fields before matching methods by bit width.** Two ternary planes with two FP16 scales per group of 128 occupy 4.25 bits per weight under PTQTP’s stated encoding. The same accounting applies to cache entries, with additional charges for protected tokens, indices and shared codebooks.

[14 worked cases](examples.csv) · [Engine](account.py) · [Editable input](layout.json) · [Examples](examples.py) · [Tests](test_account.py)

## Try it

Run from the workspace root with Python 3.10 or later. The engine uses only the standard library. The examples and tests also read the local [BAQ histogram estimates](../../research_notes/evidence/plot_estimates.csv).

```powershell
python -B ptq/research_opportunities/storage/account.py ptq/research_opportunities/storage/layout.json
python -B ptq/research_opportunities/storage/round_trip.py
python -B -m unittest discover -s ptq/research_opportunities/storage
python -B ptq/research_opportunities/storage/examples.py
```

The first command reports each allocation and their sum as JSON. The sample combines a QServe-style weight matrix and a hypothetical cache slice, totaling **5,662,848 bytes**. Edit a copy of the input to describe your own allocations. The final command rebuilds only `examples.csv`. All examples are calculations from specified layouts. The independent file check below measures the synthetic two-plane layout. No model checkpoints or GPU memory measurements were used.

### CPU file check for the 4.25-bit result

[The round trip](round_trip.py) writes a temporary 1,024 × 4,096 synthetic matrix in 32,768 groups of 128. Each group contains two 32-byte planes and two little-endian FP16 scales. The trits −1, 0 and 1 use codes 0, 1 and 2, four slots per byte starting at the low end. All nine pairs occur, and each group has a distinct scale pair. No header or additional alignment is included.

After closing and reopening the file, the reader verified **8,388,608 trits and 65,536 scales**. File length was **2,228,224 bytes**, including 131,072 bytes of scales. Eight times that length divided by 4,194,304 weights gives **4.25 bits per weight**. The fixture uses no calculator code. The [18-test suite](test_account.py) compares the file length with the calculator and checks rejection of mutations to either plane or scale, truncation and extra bytes. Temporary files are removed automatically. This validates one layout consistent with the [two-plane storage equation](../../research_notes/reviews/opportunities.md). A released checkpoint or GPU kernel can use a different layout.

## What gets charged

Each input is a list of objects. Use `"kind": "matrix"` with `rows`, `cols` and `bits`, or `"kind": "cache"` with `tokens`, `dim` and `bits`. Python callers can instead import `matrix`, `cache` and `combine` from [account.py](account.py) and call `.report()` on the resulting bill.

| Parameters | Storage rule |
|---|---|
| `bits`, `slot_bits`, `vector` | Logical bits per code and integer physical bits per slot. Slot width defaults to the ceiling of `bits`. Each code represents `vector` scalars, default one. For 6-bit indices into 16-dimensional centroids, use `bits=6, vector=16` for 0.375 logical bits per scalar. |
| `pad_to`, `align_bytes` | Round scalar width up to a multiple of both `pad_to` and `vector`. Round each resulting code row up to `align_bytes` bytes. Defaults are one. A partial live vector consumes a whole slot. |
| `group`, `scale_bits`, `zero_bits`, `row_scale_bits` | A group spans scalar columns, default one group per row. Charge the ceiling of padded width divided by group size. Include one optional additional scale per row. A partial group consumes full metadata. To pad its codes too, set `pad_to` to the group size. |
| `exceptions`, `exception_bits`, `index_bytes` | Total sparse overrides across the allocation. Keep the underlying dense codes and add values at 16 bits each by default, plus the specified whole bytes per index. Zero index bytes assumes implicit locations or a separately charged map. |
| `books`, `entries`, `centroid_bits` | Total number of resident books × entries per book × `vector` × bits per centroid scalar, default 16. Charge shared tables once across all parts. |
| `extra_bytes` | Additional explicit costs such as allocation headers, page tables, sparse row offsets or blocked layout slack. |

Side arrays for group scales, channel scales, zero points, centroids and exceptions each round up to a byte separately. The model assumes tightly packed entries within each side array. It excludes allocator overhead, temporary dequantization buffers, model layers absent from the input and workspace memory unless charged explicitly.

**Read the result.** `logical_bps` averages intended code width over original scalars, including the chosen precision of protected cache entries. `stored_bps` equals eight times `total_bytes` divided by the original scalar count. `logical_bits` is a reference quantity. Sum the physical columns from `codes_bits` through `extra_bits` to reconstruct the stored total in bits. For mixed weights and cache, compare storage totals and each part’s rate separately. A pooled rate depends on the context length.

### Cache layout

One row represents one token in one head and one K or V stream. Defaults are one sequence, layer and head, with both streams. The number of original scalars is `batch × layers × heads × streams × tokens × dim`. Supply KV heads for grouped-query attention. For distinct K and V formats use two objects with `streams=1`. Charge shared positions and books in one part.

The number of protected tokens is `min(window, tokens) + anchors − overlap`. Give the actual intersection explicitly. Impossible set sizes raise an error. Protected entries default to FP16, configurable via `protected_bits`, and replace their quantized rows. Set `retain_codes` to `true` for a duplicate compressed copy. Protected values round to a byte per sequence, layer, head and stream. The anchor list costs `batch × layers × anchors × anchor_bytes` bytes and is shared across heads and streams. Window positions are implicit. Codebook count is an allocation-wide total even when all entries are protected.

## Checks against paper descriptions

| Case | Calculated result | Source and assumptions |
|---|---:|---|
| PTQTP, 1,024 × 4,096 | 2,101,248 B per-row scales or 2,228,224 B at group 128 | [v1 Eq. 13](https://arxiv.org/html/2509.16989v1) and [v3 Eq. 16](https://arxiv.org/html/2509.16989v3) use two 2-bit slots plus two FP16 scales per group. The nine possible pairs have log₂(9) ≈ 3.17 logical bits. See the [v1 arithmetic check](../../research_notes/reviews/opportunities.md) for the discrepancy in the earlier prose. |
| BAQ, OPT-2.7B | About 2.013 bits per plotted entry | [Figure 2](../../research_notes/evidence/BAQ-p008.md) has nine estimated counts. One packed stream per bar, including zero-width entries, gives about 71.3 MB before metadata. The estimated 283 million entries cover an unresolved population. Table 1 reports 1.92. |
| QServe, 1,024 × 4,096 | 4.097656 bits/weight with packed zeros, 4.128906 with byte zeros | [Eqs. 4–5](https://arxiv.org/pdf/2405.04532v3#page=5) specify W4, an FP16 row scale, group U8 scales and U4 zero points. Assume groups of 128. Rounding each zero to a byte would cost 16,384 additional bytes. |
| TurboQuant, one 128-channel vector | 36 B from the split alone, 40 B with two hypothetical FP16 norms | [v1 §4.3, Table 1 discussion](https://arxiv.org/html/2504.19874v1) gives 32 channels at three bits and 96 at two. That is 2.25 bits per scalar. One 16-bit value per subset would close the gap to 2.5. The actual extra fields remain unresolved. |
| Sparse synthetic matrix | 427 B for 390 weights | Three 130-element rows at three bits, padded to 256 columns and aligned to 64 bytes. Each row occupies 128 B. Add 12 B of scales, 3 B of zeros, five 2-byte overrides with 2-byte indices and 8 B of offsets. |

### AnTKV and the cost of a protected window

[AnTKV v2 §4 and Table 1](https://arxiv.org/html/2506.19505v2) use 1% protected tokens for perplexity, and 64 anchors plus a 32-token window for LongBench. The paper excludes centroids from the reported widths. The following layouts illustrate those choices under explicit additional assumptions.

Use one sequence and one layer, eight KV heads, two streams and 128 dimensions. Assume one 8-bit index per eight coordinates. Give each stream, head and eight-coordinate position a separate 256-entry FP16 codebook. These **256 books total 1 MiB**, shared across tokens. Store each anchor position once in two bytes. Book geometry, placement and overlap are hypothetical.

| Tokens and policy | Stored bytes | Bits per scalar |
|---|---:|---:|
| 6,400 with 1% protected, payload only | 1,884,160 | 1.1500 |
| Same plus books and positions | 2,932,864 | 1.7901 |
| 8,192 with 64 anchors and 32 disjoint recent tokens | 3,514,496 | 1.6758 |
| Same with 16 anchors inside the window | 3,453,056 | 1.6465 |
| Disjoint, retain quantized copies too | 3,539,072 | 1.6876 |
| 65,536 with 64 anchors and 32 disjoint recent tokens | 18,194,560 | 1.0845 |

The 16-token intersection saves 61,440 bytes by replacing 16 fewer compressed entries with FP16. The longer sequence spreads fixed costs over more entries. The 64K row is a storage scenario only. Draw no accuracy or capacity conclusion from it.
