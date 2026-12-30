# Research database Pages deployment

This Pages build hosts the catalog and searchable implementation walkthroughs, plus the human-readable benchmark explorer. It deliberately excludes textbook chapters, agent book files, PDF/EPUB editions, labs, raw research inputs, and unrelated repository files. Private Library and local file inventory metadata are removed from the hosted catalog. Method walkthrough, repository-reading, labeled core method analysis, and short contribution synopsis records are embedded; verbatim fenced code and quoted passages are replaced with source-citation notices, with original files unchanged.

Build locally into a new empty directory:

```sh
python tools/build-pages-reader.py --out /path/to/new/site
```

Open `index.html`. The site links to the exact published repository revision for underlying walkthrough files. The data is partial and source-reported, not independently reproduced.

The GitHub Actions workflow deploys on pushes to `main` or manual dispatch only if repository Actions variable `PTQ_PAGES_APPROVED=true`. Set this variable only after approving the public research-database scope. GitHub Pages requires a public repo on a free plan; eligible plans may also support private repos.

To withdraw the site, disable Pages in Settings > Pages (or `gh api --method DELETE repos/yehong28/ptq-textbook-for-agents/pages` after confirming the repository) **and** remove `PTQ_PAGES_APPROVED` in Settings > Secrets and variables > Actions > Variables. Disable the workflow if desired. Repo privacy alone may not remove the site; downloaded copies cannot be recalled. No automatic takedown is configured.
## Current deploy-from-branch mode

GitHub's OAuth token refused to push a workflow file because it lacks workflow scope. The hosted site uses the dedicated gh-pages branch instead. Build the approved artifact with the command above, commit the generated files to gh-pages and push that branch without force. Main stays the source of truth. Automatic Actions-based main updates require the user to authorize workflow-write access separately. To stop the current site, disable Pages under Settings > Pages; no scheduled deletion is configured.

The benchmark explorer packs every reported cell into per-model compressed blocks, loading only the selected exact model label. It retains reported values, availability status, source page/table/revision and recorded protocol metadata, does not compute unverified baseline deltas, and prevents global score ranking across incompatible or missing protocols. Within each benchmark and metric, full-precision rows are pinned on top and the rest are listed best first; this order is not a cross-paper rank. Build the explorer with `python tools/build-benchmark-explorer.py --out /path/to/new/site/benchmarks.html`. It applies `tools/precision-metadata/` to the dataset; `benchmarks/baseline-precision/` records which unlabelled baselines were pinned from their paper.

### Author abstract metadata

The 1,884 author abstracts are verbatim as preserved in pinned public OpenReview-derived Paper Copilot venue-year metadata, not extracted from PDFs or generated from paper text. Each exact forum ID, catalog title, archived site link, and abstract text was checked against the existing abstract index, and every source snapshot was checked against its recorded SHA-256. The selected records are stored in `public-abstracts.jsonl` with source forum, archive URL, revision, year, hashes and [OpenReview CC0 metadata terms](https://openreview.net/legal/terms). The original OpenReview note revision is not established. The 132 records whose cached site link points only to an ICLR poster page were intentionally excluded; other catalog papers lack verified cached metadata abstracts. [Paper Copilot documents OpenReview-source metadata](https://github.com/papercopilot/openreview) and [the processed public venue lists](https://github.com/papercopilot/paperlists). No article-body prose or figures are included on this basis. The `extract-public-abstracts.py` command can reproduce the selected records using the existing pinned source cache and its abstract-index file.
