# Q519 | Junk DNA Hypothesis: Pruning Small Pre-Trained Weights $\textitIrreversibly$ and $\textitMonotonically$ Impairs “Difficult" Downstream Tasks in LLMs

table(
    7, "Table 2",
    [
        {"method": "Pruning"},
        {"method": "Quantization (GPTQ)"},
    ],
    [
        ({"benchmark": "TriviaQA","protocol": "Closed Book"}, "0.996 0.799"),
        ({"benchmark": "TriviaQA","protocol": "Context_len = 100%"}, "0.996 0.794"),
        ({"benchmark": "TriviaQA","protocol": "Context_len = 60%"}, "0.975 0.399"),
        ({"benchmark": "TriviaQA","protocol": "Context_len = 20%"}, "0.987 0.316"),
        ({"benchmark": "MMLU","protocol": "Option Count 4"}, "0.979 0.872"),
        ({"benchmark": "MMLU","protocol": "Option Count 3"}, "1.0 0.799"),
        ({"benchmark": "MMLU","protocol": "Option Count 2"}, "1.0 0.666"),
    ],
    model="Vicuna-7B",
    metric="Spearman’s rank correlation",
    notes="Correlation across compression strengths. Section 4 compares one-shot low-magnitude pruning with GPTQ on all linear layers. Table 1 maps task settings 3 and 2 to benchmarks and model.",
)

coverage("Extracted Table 2 (p. 7). Extracted both correlations for all seven difficulty conditions. Figure 7 depicts individual strength comparisons and Table 3 estimates human–model difficulty. Other tables, figures and appendix results remain outside this extraction.")
