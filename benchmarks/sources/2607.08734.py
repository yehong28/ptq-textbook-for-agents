# The Illusion of Equivalency
models = [dict(model=m) for m in ["Llama-3.2-3B","Vicuna-7B-v1.5","Mistral-7B-v0.1","Llama-3.1-8B"]]
table(7,"Table 2",models,[
    (dict(method="Base"), "8.16 7.31 5.54 6.45"),
    (dict(method="Q8 0"), "10.23 9.24 6.98 8.12"),
    (dict(method="Q6 K"), "10.24 9.27 7.00 8.15"),
    (dict(method="Q5 0"), "10.42 9.36 7.09 8.34"),
    (dict(method="Q5 K"), "10.29 9.29 7.03 8.20"),
    (dict(method="Q4 0"), "10.87 9.62 7.27 8.73"),
    (dict(method="Q4 K"), "10.50 9.35 7.06 8.35"),
    (dict(method="Q3 K"), "11.44 9.58 7.22 8.98"),
    (dict(method="Q2 K"), "16.95 11.66 8.40 12.56"),
],metric="perplexity",benchmark="WikiText2",direction="lower")
table(7,"Table 3",models,[
    (dict(method="Base"), "11.47 10.22 8.17 9.68"),
    (dict(method="Q8 0"), "12.98 11.90 9.41 10.94"),
    (dict(method="Q6 K"), "13.03 11.90 9.43 10.99"),
    (dict(method="Q5 0"), "13.25 12.06 9.45 11.25"),
    (dict(method="Q5 K"), "13.10 11.89 9.45 11.05"),
    (dict(method="Q4 0"), "14.00 12.38 9.62 11.85"),
    (dict(method="Q4 K"), "13.38 11.93 9.49 11.30"),
    (dict(method="Q3 K"), "14.80 12.00 9.51 12.29"),
    (dict(method="Q2 K"), "21.50 13.95 10.53 16.96"),
],metric="perplexity",benchmark="C4",direction="lower")
coverage("Page 7 perplexity tables, labeled Tables 2 and 3 in their captions and III and IV in the running text. Excludes plotted and diagnostic comparisons.")
