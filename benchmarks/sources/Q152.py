# The Expressive Power of Low Precision Softmax Transformers with (Summarized) Chain-of-Thought
table(8,"Section 5.2, accuracy by depth",[dict(model=f"Transformer d=512, H=8, L={l}") for l in [4,5,6,7,8]],[
    (dict(method="SCoT"),"16.3 97.2 99.5 99.7 99.6"),
],benchmark="sudoku-extreme",metric="Accuracy",unit="%",direction="higher",split="Random 10000 test puzzles",format="Mixed precision, bfloat16 activations")
table(9,"Section 5.4",[dict(metric="Accuracy",unit="%",split="Random 10000 test puzzles"),
    dict(metric="Solved",unit="puzzles",split="100 hardest test puzzles by CoT trace length")],[
    (dict(method="SCoT"),"99.96 92"),
],model="Transformer d=768, L=12, H=12",benchmark="sudoku-extreme",direction="higher",
    format="Mixed precision, bfloat16 activations",training="CoT length at most 2^12")
coverage("Section 5 depth table and generalization results under the stated default precision. Excludes plotted FP32 and bfloat16 comparisons.")
