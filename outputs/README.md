# outputs/

This directory contains the main audit artifacts and manuscript-facing outputs for the archived run.

## Core audit artifacts
- `openalex_search_log_openalex_microcred_packA_2020_2026.json`
- `openalex_search_log_openalex_microcred_packB_2010_2026.json`
- `title_abstract_screening.csv`
- `ml_title_abstract_report.json`
- `core_analytic_set.csv`
- `prisma_counts.json`
- `evidence_map_typology.csv`
- `theme_assignments.csv`
- `theme_topics.csv`

## Manuscript-ready outputs
- `fig_publications_by_year.pdf`
- `fig_core_by_query.pdf`
- `fig_evidence_map_2x2.pdf`
- `fig_theme_sizes.pdf`
- `table_corpus_overview.tex`
- `table_core_by_query.tex`
- `table_core_by_year.tex`
- `table_evidence_map_2x2.tex`
- `table_top_venues.tex`
- `table_theme_topics.tex`

## Archived run summary
- Deduplicated records retained in analytic set: 2,150
- Learning-first × Stackable: 1,669
- Signal-first × Stackable: 318
- Learning-first × Standalone: 139
- Signal-first × Standalone: 24

The screening sheet is the main per-record audit artifact. It preserves weak-supervision labels, scores, rule-group matches, model scores, and analytic-set flags for all retained records.
