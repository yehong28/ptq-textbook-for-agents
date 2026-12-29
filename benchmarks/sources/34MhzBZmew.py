# 34MhzBZmew  000

table(6, "Table 2", [
    {"metric":"Greedy generation accuracy G","direction":"higher"},
    {"metric":"Verifier AUROC","direction":"higher"},
    {"metric":"Within-problem ranking W","direction":"higher"},
    {"metric":"Selection accuracy","direction":"higher"},
    {"metric":"Normalized utility S8","direction":"higher"},
], [
    ({"method":"FP16"}, ".467 .825 .698 .500 .301"),
    ({"method":"HQQ-8"}, ".473 .544 .411 .430 -.172"),
    ({"method":"bnb-int8"}, ".460 .530 .399 .423 -.217"),
    ({"method":"bnb-NF4"}, ".470 .518 .412 .443 -.082"),
    ({"method":"HQQ-4"}, ".460 .595 .455 .450 -.059"),
    ({"method":"HQQ-3"}, ".383 .490 .398 .443 -.194"),
    ({"method":"HQQ-2"}, ".017 .473 .539 .470 .121"),
],
    benchmark="MATH-500",
    model="Qwen2.5-7B-Instruct",
    protocol="300 problems, 84 mixed-label problems for W")

table(7, "Table 3", [
    {"metric":"Greedy generation accuracy G","direction":"higher"},
    {"metric":"Verifier AUROC","direction":"higher"},
    {"metric":"Within-problem ranking W","direction":"higher"},
], [
    ({"model":"Qwen2.5-3B","method":"FP16"}, ".400 .670 .565"),
    ({"model":"Qwen2.5-3B","method":"HQQ-8"}, ".403 .684 .571"),
    ({"model":"Qwen2.5-7B","method":"FP16"}, ".467 .825 .698"),
    ({"model":"Qwen2.5-7B","method":"HQQ-8"}, ".473 .544 .411"),
    ({"model":"Qwen2.5-14B","method":"FP16"}, ".483 .772 .597"),
    ({"model":"Qwen2.5-14B","method":"HQQ-8"}, ".480 .772 .604"),
    ({"model":"Qwen2.5-32B","method":"FP16"}, ".510 .562 .385"),
    ({"model":"Qwen2.5-32B","method":"HQQ-8"}, ".510 .563 .388"),
],
    benchmark="MATH-500")

table(7, "Table 4", [
    {"metric":"Mean margin, correct candidates","direction":"higher"},
    {"metric":"Mean margin, incorrect candidates","direction":"higher"},
    {"metric":"Correct–incorrect separation D","direction":"higher"},
    {"metric":"ECE","direction":"lower"},
    {"metric":"Brier score","direction":"lower"},
], [
    ({"method":"FP16"}, "13.29 3.45 9.84 0.304 0.335"),
    ({"method":"HQQ-8"}, "2.32 1.08 1.24 0.344 0.396"),
],
    benchmark="MATH-500",
    model="Qwen2.5-7B-Instruct",
    protocol="300 problems, 84 mixed-label problems for W")

coverage("Tables 2–4 include absolute generation, verification, selection and calibration results. Differences, candidate counts and intervals given only in prose are omitted.")
