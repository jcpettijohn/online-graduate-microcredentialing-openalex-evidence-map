# Changelog

## 1.0.0 (2026-03-31)
- Cleaned the original working folder into a GitHub/Zenodo-ready public snapshot.
- Removed IJETHE submission files, macOS metadata, the embedded `.git/` directory, duplicate ZIP bundles, archived runs, stale backups, and unrelated appendix/protocol files.
- Kept only the scripts, data, outputs, and documentation needed to audit and rerun the evidence-map workflow for the Knowledge manuscript.
- Added manuscript and supplementary folders, machine-readable seedless-triage CSVs, and public-facing documentation for reproducibility and release.

## 1.0.3-review (2026-04-01)
- Added a conservative validated typology extension (`scripts/09b_generate_validated_typology.py`) that restricts classification to typology-eligible records and leaves mixed/no-cue cases unclassified rather than defaulting ties to learning-first or stackable.
- Added a reviewer-response validation audit workflow (`scripts/11_validate_typology.py`) plus blinded/coded sample files under `data/validation/`.
- Regenerated the evidence-map typology table/figure to reflect the validated classifiable subset and added a typology-validation summary table and confusion-matrix figure under `outputs/`.
- Updated the top-level README and runner script to include the new validation artifacts and commands.
