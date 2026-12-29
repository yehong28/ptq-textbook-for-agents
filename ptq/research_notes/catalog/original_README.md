# PTQ of LLMs — literature project (in progress)

Status as of 2026-12-24. This is an early snapshot, far from the 200-paper target.

## What exists

| Path | Contents |
|---|---|
| `papers/2507.18553-gptq-babai.md` | Notes on "GPTQ as Babai's nearest plane" (main text + most appendices read) |
| `papers/2307.13304-quip.md` | Notes on QuIP (main text + most of the supplement read) |
| `rejected_papers/00-quick-review-summaries.md` | 8 OpenReview threads: scores, reviewer objections, meta-review, decision |
| `rejected_papers/01-quick-review-summaries-batch2.md` | 17 more threads in table form, plus cross-cutting observations |
| `rejected_catalog.csv` | The first 9 rejected/withdrawn entries (batch 2 is only in the markdown table so far) |
| `reading_progress.csv` | Ledger of what was actually read and to what depth |

## Not done

- `textbook/`, `research_notes/`, `research_opportunities/`, `paper_catalog.csv`, `bibliography.bib` do not exist yet.
- Only 2 papers read in depth. 25 review threads read at summary level (no rebuttals, no paper text).
- OpenReview search returned about 250 rejected, withdrawn or pending quantization submissions (most are ICLR 2027 submissions). That list was not saved to disk; rerun the search to regenerate it.
- No judgment yet on whether reviewers were technically right, and no research directions.

## Access notes

- OpenReview's API works from the in-app browser after its browser check is completed once.
- arXiv PDFs cannot be read in the in-app browser; use `arxiv.org/html/<id>` (2024+) or `ar5iv.labs.arxiv.org/html/<id>` (older).
