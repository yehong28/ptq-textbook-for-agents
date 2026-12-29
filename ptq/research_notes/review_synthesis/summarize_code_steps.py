"""Reaggregate saved layer losses and paired GPT-2 windows, without loading a model."""
import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SPLITS = ("heldout_ptq", "heldout_essay", "fresh_essay")
POLICIES = ("exact_1", "exact_8", "refresh_8", "shortlist_32", "same_count")
PROJECTIONS = {f"h.{layer}.{kind}.c_proj" for layer in range(12) for kind in ("attn", "mlp")}


def load(prefix, kind, field, index):
    with (HERE / f"{prefix}_{kind}.csv").open(encoding="utf-8-sig", newline="") as src:
        result = {}
        for row in csv.DictReader(src):
            key = int(row["bits"]), row["policy"], row["split"], row[index]
            if key in result:
                raise ValueError(f"Duplicate observation {key}")
            result[key] = float(row[field])
        return result


def aggregate():
    fp = None
    for base, prefix in (("rtn", "code_steps"), ("gptq", "code_steps_gptq")):
        mse = load(prefix, "layers", "output_mse", "projection")
        edits = load(prefix, "layers", "mean_edits_per_row", "projection")
        loss = load(prefix, "nll", "nll", "window")
        names = (base, *POLICIES, *(("first_1", "first_8", "refresh_first_8") if base == "rtn" else ()))
        all_splits = ("calibration", *SPLITS)
        assert set(mse) == {(b,p,s,j) for b in (2,4) for p in names for s in all_splits for j in PROJECTIONS}
        assert set(loss) == {(b,p,s,str(i)) for b in (2,4) for p in names for s in SPLITS for i in range(8)} | {
            (32,"fp32",s,str(i)) for s in all_splits for i in range(8)}
        ref = {k:v for k,v in loss.items() if k[0] == 32}
        assert fp is None or ref == fp
        fp = ref
        for b in (2,4):
            for j in PROJECTIONS:
                assert edits[b,"shortlist_32","calibration",j] == edits[b,"same_count","calibration",j]
            for p in names:
                row = dict(start=base, bits=b, policy=p)
                row["edits"] = mean(edits[b,p,"calibration",j] for j in PROJECTIONS)
                for s in all_splits:
                    row[s + "_mse"] = mean(mse[b,p,s,j] for j in PROJECTIONS)
                for s in SPLITS:
                    values = [loss[b,p,s,str(i)] for i in range(8)]
                    row[s + "_nll"] = mean(values)
                    row[s + "_lower_than_start"] = sum(v < loss[b,base,s,str(i)] for i,v in enumerate(values))
                yield row


if __name__ == "__main__":
    rows = list(aggregate())
    with (HERE / "code_steps_summary.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} comparisons from the saved results, matched by projection, split and window")
