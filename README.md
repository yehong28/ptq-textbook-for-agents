# Quantization of language models

**[Open the reader](index.html)** · [Illustrated chapters (PDF)](output/pdf/ptq-chapters.pdf) · [Workbook (EPUB)](output/epub/quantization-workbook.epub) · [Workbook (PDF)](output/pdf/quantization-workbook.pdf)

**[Core method walkthroughs](ptq/repository-walkthroughs/core/README.md)** · [Conference walkthroughs](ptq/repository-walkthroughs/README.md) · [Download the current reader][current]

On GitHub, follow the links beside each paper in the **Core** section of a chapter. For offline search, extract the current reader archive, open `index.html` in a browser and choose **Core method walkthroughs**. Keep the extracted folders together. The [dated releases][releases] preserve earlier editions.

Read the [two book outlines and manuscripts](ptq/textbook/README.md), try the [workbook labs](ptq/textbook/edition/README.md), or explore [469 conference papers](output/pdf/main-conference.pdf), [negative results](output/pdf/negative-results.pdf) and [208 implementation walkthroughs](ptq/repository-walkthroughs/README.md). The illustrated reader covers PTQ chapters 1, 4, 8 and 12. The other outline entries describe planned coverage and selected papers.

This snapshot includes the reading notes and published outputs. Original paper downloads, third-party checkouts, raw review exports and temporary experiment files stay in the research workspace. Some source references and rebuild scripts require those inputs.

[releases]: https://github.com/yehong28/ptq-textbook-for-agents/releases/latest
[current]: https://github.com/yehong28/ptq-textbook-for-agents/archive/refs/heads/main.zip

## PTQ textbook for agents

[Paper-reported quantization results](benchmarks/README.md) · [Combined data](benchmarks/combined.jsonl.gz) · [Coverage by paper](benchmarks/coverage.jsonl)

This partial dataset keeps scores, baseline rows, settings and source locations together. Check the coverage entry before treating a missing row as evidence about a paper.

[Browse the written paper summaries](paper-index.html). Choose a chapter, then narrow its write-ups by any paper-level spreadsheet field. For comparisons with source, open **More filters** and choose **Method walkthrough** or **Repository reading** under **Write-up kind**. Each result previews the existing prose. Open it to read the full notes and follow their evidence links. Search covers the selected chapter’s text, including its paper entries, conference readings and paper-and-review notes. Papers without an editorial chapter assignment appear under **No assigned chapter**. **All records** also includes catalog entries without a write-up.

The [walkthroughs](ptq/repository-walkthroughs/README.md) cover 204 distinct repositories. All 188 papers with implementation code and 20 with partial code have walkthroughs. The adjacent `inventory.tsv` tracks all 350 papers, including eight with documentation alone, six named sources without a local copy and 128 papers without a confirmed repository. The source queue in `next-source.tsv` is empty.

Agents can use the same filters from the command line.

```sh
python lookup.py --fields
python lookup.py --list-chapters
python lookup.py --chapter I.1 --filter "Venue=ICML"
python lookup.py --chapter agent/weights "round-to-nearest" --json
python lookup.py --filter "Venue=ICML" --filter "Type=Method" --filter "Bits per weight<=4"
python lookup.py --filter "By benchmark.Benchmark or metric=GSM8K" --filter "By benchmark.Role=Primary"
python lookup.py --scope chapters --filter "Authors~Dettmers" --json
```

Repeat `--filter` to combine conditions. Use `=` for a whole cell, `~` for text within a cell, and `<`, `<=`, `>` or `>=` for numbers. An empty equality finds missing values. Filters on the same tab must match the same row. Unqualified columns prefer **Paper metadata**, then **Reading list**. For an original value, qualify the column with its tab, for example `Ratings.Decision`. Paper metadata prefers the reading list and fills gaps from the ICLR export, candidate audit or author catalog. Year in this group is the conference year. Blank cells preserve unknowns.

The HTML works offline. Chapter and reading-record links resolve beside the textbook files. To refresh from updated exports, run `python build_paper_index.py "path/to/ICLR ICML NeurIPS LLM quantization.xlsx" "path/to/ICLR quantization metadata.csv"` in the textbook directory of the project workspace. The workbook’s Coverage and Guide tabs contain aggregate counts and documentation.

[Search all 1,008 rejection lessons](reviews/readings/lessons.md) · [Eleven new ideas revisited](reviews/readings/new-ideas.md) · [Weighing reviewer evidence](reviews/reviewer-evidence.md)

[Paper-by-paper reading log](reviews/readings/coverage.md) · [What has been read and what remains](reviews/readings/README.md)

**[Start with AGENTS.md](AGENTS.md)** and open one topic. Each topic gives the central idea, a way to tell competing explanations apart and citations to the relevant parts of the papers.

**[Read 48 implementations](implementations/README.md)** through eight worked comparisons of [rounding](implementations/rounding.md), [calibration](implementations/calibration.md), [bit allocation](implementations/allocation.md), [cache reads](implementations/cache.md), [activation transformations](implementations/bases.md), [low-bit formats](implementations/formats.md), [cache representations](implementations/cache-formats.md) and [token selection](implementations/selection.md). Use `python -B lookup.py --code QServe` to trace the checkpoint from conversion to inference or `python -B lookup.py --code "dead columns"` to find specific passages.

**[Research judgment from ICLR reviews](core/research.md)** covers [choosing an idea](reviews/taste.md), [expert predictions](reviews/intuition.md), [cheap tests](reviews/kill-tests.md), [repeated open questions](reviews/demand.md), [how contributions are valued](reviews/contributions.md) and [contrarian research](reviews/contrarian.md). The [reading guide](details/research.md) distinguishes direct quotations, author experiments and our inferences. The [survey](reviews/screen.md) compares accepted and rejected submissions.

For a method or paper ID, run `python lookup.py "QuIP#"` or `python lookup.py 2402.02750`. Narrow a cross-listed method with `python lookup.py GPTQ --topic calibration`. Use `python lookup.py QUASAR --topic research` to jump to the chapter passage and reviewer quotation. Search uses Python 3.10+ and its standard library.

The paper lists provide search cues. The core files give claims with source locators. The numerical probes use synthetic inputs. With NumPy installed, run one with `python checks/cache.py` or check all links, lookups and probes with `python verify.py --numerics`.
