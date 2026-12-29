# ICML and NeurIPS conference papers

[Read by chapter](../../../output/main-conference.html) · [Print edition](../../../output/pdf/main-conference.pdf) · [Library by number](../../../data/quant_conferences/index.html) · [Paper and page index](coverage.csv)

This edition covers 469 published papers, one numbered subsection per paper. Book I has 128 papers on post-training quantization and evaluation. Book II has 37 on training and fine-tuning. The ten appendix chapters contain 304 papers on distributed optimization, training arithmetic, inference hardware, binary networks, language models, attention, generative models, perception, discrete representations and learning theory.

The library contains 264 ICML papers from 2018–2026 and 205 NeurIPS papers from 2018–2025. The initial search selected 467 papers from 42,637 titles. Two more NeurIPS papers were added separately. This is the complete published library (workspace file `data/quant_conferences/README.md`). It is a selection from the proceedings.

Each subsection starts with the procedure and the comparison the authors made. The reported results are followed by a short quotation from the manuscript. Ellipses mark omissions. We selected the passages, comparisons and chapter placements. **Our interpretation of the idea** gives our judgments about the evidence and its limitations. Uncheck **Show our interpretation** to remove those paragraphs from both the reader and its search results.

Page numbers count from the first page of each PDF. The notes are based on selected manuscript sections. They do not establish that we read every page, audited reviews or reproduced the experiments.

## Editing this edition

The source for each paper is in the numbered records in experiments (workspace file `data/quant_conferences/experiments`) and procedures (workspace file `data/quant_conferences/procedures`). The [chapter map](placement.csv) assigns each library ID to one section. A few papers have a [second comparison](additional-evidence.jsonl). Edit these inputs before rebuilding. The generated sections in Books I and II are delimited by HTML comments. Other chapter text is preserved.

From the repository root, rebuild the library with `python -B ptq/research_notes/review_synthesis/build_proceedings_library.py`. Run `python -B ptq/research_notes/review_synthesis/check_proceedings_references.py` and `python -B ptq/textbook/main-conference/check.py` to check transcription against page text. These checks locate figures, tables and values but cannot determine whether a measurement is attached to the correct comparison.

Run `python -B ptq/textbook/main-conference/build.py` to regenerate the chapters and reader. Run `python -B ptq/textbook/contents.py` to integrate the chapters into both books. With Playwright, Chrome and PyMuPDF available, run `node ptq/textbook/main-conference/print.cjs` followed by `python -B ptq/textbook/main-conference/verify_print.py` for the bookmarked PDF. Run `contents.py` again after printing to refresh the archive.
