# $\mathrmμ$nit Scaling: Simple and Scalable FP8 LLM Training
cols = [dict(model="LLM " + size, method=method, format=precision, training=precision + " training",
             notes="Convergence failure marked by an asterisk in Table 5." if (size, method, precision) == ("13B", "SP", "FP8") else None)
        for size in ("1B", "3B", "7B", "13B") for method in ("SP", "µS") for precision in ("BF16", "FP8")]
table(8, "Table 5", cols, [
    (dict(benchmark="Final Train Loss", metric="training cross-entropy", protocol="Mean over last 41.9M tokens", direction="lower", unit=None, evaluator=None), "2.590 2.588 2.580 2.590 2.399 2.400 2.381 2.390 2.228 2.231 2.216 2.226 2.112 2.211 2.108 2.119"),
    (dict(benchmark="ARC Easy", shots="3"), "52.1 52.4 53.4 53.3 60.7 60.8 61.9 60.8 67.2 65.6 67.1 68.0 72.3 35.7 71.8 69.7"),
    (dict(benchmark="Jeopardy", shots="3"), "4.1 4.3 4.5 3.5 13.4 11.3 16.8 16.6 27.3 27.4 32.7 30.6 40.2 0.2 43.1 41.7"),
    (dict(benchmark="SQuAD", shots="3"), "32.6 33.2 30.9 31.3 42.3 45.3 47.9 47.8 53.9 50.0 57.1 55.1 52.9 1.5 62.8 61.6"),
    (dict(benchmark="HellaSwag", shots="0"), "47.2 47.5 48.3 47.4 57.1 57.7 59.6 59.5 66.8 66.5 69.2 68.2 73.9 29.7 74.6 74.3"),
    (dict(benchmark="BIG-bench Wikidata QA", shots="3"), "47.3 48.6 49.3 50.2 53.0 55.0 56.2 57.5 60.4 60.0 60.0 59.9 66.9 4.0 66.1 62.9"),
    (dict(benchmark="WinoGrande", shots="5"), "55.0 52.6 51.1 52.0 58.8 54.9 59.5 58.6 62.8 64.1 65.7 65.3 70.3 57.8 71.1 70.5"),
    (dict(benchmark="OpenBookQA", shots="10"), "32.8 32.4 32.0 32.4 37.8 38.2 38.8 36.2 42.4 42.0 44.0 41.8 45.2 26.6 45.8 46.6"),
    (dict(benchmark="PIQA", shots="0"), "70.7 71.1 71.5 71.2 74.5 75.2 74.3 74.3 77.2 77.0 76.7 76.5 78.7 54.5 80.1 79.4"),
    (dict(benchmark="TriviaQA", shots="3"), "9.7 10.5 10.8 9.7 17.8 17.7 20.4 18.7 30.2 29.1 32.5 33.8 42.4 0.5 44.3 44.8"),
    (dict(benchmark="Winograd", shots="3"), "64.5 69.6 67.0 68.9 73.3 74.0 75.8 76.6 78.8 80.6 80.6 80.6 83.9 62.6 86.1 82.8"),
    (dict(benchmark="LAMBADA", shots="0"), "44.8 44.5 43.6 41.3 52.8 54.2 55.9 57.4 60.3 60.7 63.0 64.6 65.7 34.8 61.6 64.3"),
    (dict(benchmark="CoQA", shots="0"), "19.3 21.3 20.8 20.0 26.2 25.4 27.9 28.6 28.2 32.0 33.3 35.0 39.8 13.2 44.4 44.6"),
    (dict(benchmark="ARC Challenge", shots="3"), "25.4 26.0 27.8 25.0 30.3 30.1 31.8 30.9 36.1 35.7 38.3 39.0 42.0 27.6 42.2 41.5"),
    (dict(benchmark="COPA", shots="0"), "65.0 68.0 64.0 70.0 69.0 68.0 68.0 71.0 76.0 76.0 78.0 80.0 83.0 62.0 84.0 78.0"),
    (dict(benchmark="BIG-bench Operators", shots="3"), "12.4 12.9 13.8 14.3 19.5 17.1 17.1 18.6 21.4 20.0 20.0 23.3 31.4 24.3 37.6 37.1"),
    (dict(benchmark="GSM8K", shots="0"), "2.4 2.6 2.4 2.4 3.7 1.7 2.3 2.0 3.9 5.0 4.0 3.9 8.7 0.0 9.3 10.9"),
], evaluator="Databricks Model Gauntlet", metric="score", unit="%", direction="higher")
coverage("Table 5 covers all 16 configurations. Format describes training precision. Tables 1–4 give scaling rules or configuration details. Excludes plots and appendices.")
