# CoreQ: Mismatch-Corrected Successive Rounding for LLM Quantization

[Primary paper, 2602.05902v3](https://arxiv.org/html/2602.05902v3). §4.1, selected comparisons from §§4.2–4.3 and Tables 1–2, Appendix C.2–C.4 and Tables 6–8, HTML.

## How much mismatch should the target absorb?

CoreQ varies how much error from earlier layers enters each layer’s calibration target. [Appendix C.2, Table 6](https://arxiv.org/html/2602.05902v3#A3) holds the GPTQ-based rounding procedure fixed for 3-bit per-channel Llama 2 7B. At K=1, WikiText2 perplexity is 9.36 with no correction, 8.91 with coefficient 0.25, 10.40 with full correction and 8.41 with the layer-specific rule.

Table 8 compares whole methods. With 16 C4 sequences GPTAQ and CoreQ score 11.09 ± 0.34 and 11.03 ± 1.00. At 128 they score 8.84 ± 0.23 and 8.41 ± 0.21. The full-correction row from Table 6 cannot stand in for GPTAQ.

## Three controls

- §4.1 specifies 128 × 2,048 C4 positions and five seeds. Llama 3 8B 3-bit g128 takes 547.5 s for GPTQ and 575.2 s for CoreQ on one H200. Six-task accuracy rises from 66.82% to 68.92% (Table 1).
- Table 7 profiles GPU time on a different model, Llama 2 13B. Its percentages exclude host overhead.
- The [earlier GPTAQ notes](../../papers/GPTQv2.md) record no sample-count sweep. Table 8 adds evidence under this later implementation.

## Follow-up

Compare the adaptive rule with the best fixed coefficient chosen on separate validation streams. Hold calibration tokens constant and vary document count by slicing each source into shorter or longer windows. Track per-layer correction and final accuracy across streams. If an equally validated fixed rule closes the gap, the case for layer specificity weakens.

**Remaining checks** — Proofs, complete methods, figures, code and run-level timing logs.
