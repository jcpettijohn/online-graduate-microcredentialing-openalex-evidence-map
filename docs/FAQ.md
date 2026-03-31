# FAQ

## Why are there both `CITATION.cff` and `.zenodo.json` files?
GitHub can use `CITATION.cff` to display a citation suggestion, while Zenodo can use `.zenodo.json` for richer deposit metadata. Before your first public release, update the GitHub URL placeholder in `CITATION.cff` and add an ORCID if you want one displayed.

## Why does Pack A stop at 2020 while Pack B starts at 2010?
This public snapshot preserves the raw export windows from the working directory used to build the archived run. The final deduplicated analytic set spans 2010–2025 because Pack B contributes the pre-2020 records.

## Why are all records retained in the analytic set?
For this manuscript, the seedless triage step was used for annotation-only evidence mapping. Weak-supervision labels and model scores were retained for auditability, but no records were auto-included or auto-excluded.

## Why are there no IJETHE files here?
They were intentionally removed as legacy submission materials unrelated to the Knowledge manuscript.

## Can I make a narrower follow-on corpus?
Yes. The included scripts can be reused to rerun the workflow with different query packs, date ranges, or analytic-set selection rules. The existing snapshot is simply the archived run prepared for this manuscript.
