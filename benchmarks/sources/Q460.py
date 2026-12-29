# Q460 | Low Precision Streaming PCA

table(
    2, "Table 1",
    [
        {"metric": "Runtime","unit": "s","direction": "lower"},
    ],
    [
        ({"method": "Oja's algorithm","format": "64 bits","notes": "Following uncertainty term 0.00136. Separator glyph is corrupted in the text."}, "0.0274"),
        ({"method": "Oja's algorithm","format": "16 bits","notes": "Following uncertainty term 0.0000235. Separator glyph is corrupted in the text."}, "0.000398"),
    ],
    model="Streaming PCA",
    benchmark="Runtime benchmark described in Appendix F.1",
    protocol="Data and intermediate variables represented at the listed precision",
)

coverage("Extracted Table 1 (p. 2). Main-text runtime table only. Theoretical error bounds and appendix experiments are excluded. Other tables, figures and appendix results remain outside this extraction.")
