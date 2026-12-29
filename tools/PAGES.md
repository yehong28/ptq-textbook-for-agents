# Research database Pages deployment

This Pages build hosts the catalog and searchable implementation walkthroughs, plus the human-readable benchmark explorer when present. It deliberately excludes textbook chapters, agent book files, PDF/EPUB editions, labs, raw research inputs, and unrelated repository files. Private Library and local file inventory metadata are removed from the hosted catalog. Only method walkthrough and repository-reading records are embedded; verbatim fenced code and quoted passages are replaced with source-citation notices, with original files unchanged.

Build locally into a new empty directory:

```sh
python tools/build-pages-reader.py --out /path/to/new/site
```

Open `index.html`. The site links to the exact published repository revision for underlying walkthrough files. The data is partial and source-reported, not independently reproduced.

The GitHub Actions workflow deploys on pushes to `main` or manual dispatch only if repository Actions variable `PTQ_PAGES_APPROVED=true`. Set this variable only after approving the public research-database scope. GitHub Pages requires a public repo on a free plan; eligible plans may also support private repos.

To withdraw the site, disable Pages in Settings > Pages (or `gh api --method DELETE repos/yehong28/ptq-textbook-for-agents/pages` after confirming the repository) **and** remove `PTQ_PAGES_APPROVED` in Settings > Secrets and variables > Actions > Variables. Disable the workflow if desired. Repo privacy alone may not remove the site; downloaded copies cannot be recalled. No automatic takedown is configured.
## Current deploy-from-branch mode

GitHub's OAuth token refused to push a workflow file because it lacks workflow scope. The hosted site uses the dedicated gh-pages branch instead. Build the approved artifact with the command above, commit the generated files to gh-pages and push that branch without force. Main stays the source of truth. Automatic Actions-based main updates require the user to authorize workflow-write access separately. To stop the current site, disable Pages under Settings > Pages; no scheduled deletion is configured.
