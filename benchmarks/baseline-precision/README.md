# Which "Original / Dense / Baseline" rows are full precision?

The explorer pins full-precision reference rows above the other methods. These 2,231 rows from 101 papers are
named only Original, Dense or Baseline and the dataset did not establish their precision.

| Verdict | Rows | Groups |
|---|---|---|
| Paper confirms full precision (pinned) | 1,010 | 240 |
| Paper shows the row is quantized | 377 | 52 |
| Paper does not settle it | 844 | 184 |

Readers searched each paper and read the relevant passages. They did not read the manuscripts in full, so an
unsettled row may have a statement that was missed. Some pins rest on a matching value in another table of the
same paper or on a paper-wide statement; each pinned row shows its quote. Where a paper states the precision
only for the KV cache, the row's label says so. Rows with other names, such as "External baseline", were not
checked.

* `INSTRUCTIONS.md`: the criteria the readers followed.
* `work/`: the groups and their row ids. `verdicts/`: one verdict per group with its quote or reason.
* `review.json`: five groups held back on review, and labels narrowed to the KV cache.
* `confirmed.json`: what the page pins. `not-pinned.jsonl`: everything else, with reasons.
* `apply.py`: rechecks each quote against the paper text and writes the pins into the page template.
