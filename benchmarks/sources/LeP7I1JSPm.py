# LeP7I1JSPm  Factorized Semantic IDs for Controllable

table(7, "Table 2", [
    {"metric":"RouteRecall","direction":"higher","unit":"%"},
], [
    ({"method":"Frozen k-means","protocol":"Equal-block baseline"}, "40.51"),
    ({"method":"Joint EMA partition","protocol":"Equal-block baseline"}, "38.54"),
    ({"method":"Frozen k-means","protocol":"Proportional baseline"}, "36.70"),
    ({"method":"Sinkhorn joint partition","protocol":"Proportional baseline"}, "34.15"),
],
    benchmark="Polyvore Outfits-ND",
    model="Role-conditioned Transformer teacher",
    split="test",
    checkpoint="Seed 42",
    notes="Compatibility code partitioning, K = 512 and L = 4. Compare only within a baseline allocation.")

coverage("Table 2 compares learned partitions and frozen codebooks. Teacher-only results and color-control studies are excluded.")
