# How Does Quantization Affect Multilingual LLMs?

[arXiv:2407.03211v2](https://arxiv.org/pdf/2407.03211v2#page=7) · §§4.3–4.5, pp. 6–8, Tables 5 and 6

**Quantization damage outside English depends on model and group scaling.**

Table 5 reports relative change against FP16. Command 35B W4-g averages −1.2% for English versus −5.2% across non-English languages. At 103B the corresponding values are −2.0% and −1.5%. Table 6 shows the 103B MGSM loss in the Latin-script/Indo-European group moving from −8.0 to −1.8 under W4 group scaling. The cross-lingual confusion measure for that group moves from +2.9 to −0.9.

**Limit.** The tasks and subsets matter. These relative values should not be treated as raw accuracy points. The authors lack training mixture information and use mC4 as a proxy. Model size alone is not identified.

**Comparison to run.** Evaluate the same tokenized multilingual prompts within each model at fixed group size. Report absolute accuracy, relative change and language adherence separately, then stratify by script and tokenizer expansion.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
