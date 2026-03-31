# File manifest
Repository tree for the public snapshot:

```text
├── data
│   ├── processed
│   │   ├── dedup_report.json
│   │   ├── duplicates_map.csv
│   │   ├── ingest_report.json
│   │   ├── records_deduped.csv
│   │   └── records_ingested.csv
│   ├── raw
│   │   ├── openalex_microcred_packA_2020_2026.csv
│   │   └── openalex_microcred_packB_2010_2026.csv
│   └── README.md
├── docs
│   ├── DATA_DICTIONARY.md
│   ├── FAQ.md
│   ├── PIPELINE_OVERVIEW.md
│   ├── RELEASE_CHECKLIST.md
│   └── REPRODUCIBILITY.md
├── manuscript
│   ├── learning_pathways_and_credential_signals_in_online_graduate_micro_credentialing_openalex_evidence_map.pdf
│   └── README.md
├── outputs
│   ├── core_analytic_set.csv
│   ├── core_analytic_set_record_ids.txt
│   ├── core_analytic_set_report.json
│   ├── evidence_map_typology.csv
│   ├── fig_core_by_query.pdf
│   ├── fig_evidence_map_2x2.pdf
│   ├── fig_publications_by_year.pdf
│   ├── fig_theme_sizes.pdf
│   ├── manuscript_artifacts_summary.json
│   ├── ml_title_abstract_methods_snippet.tex
│   ├── ml_title_abstract_report.json
│   ├── ml_title_abstract_report.md
│   ├── openalex_search_log_openalex_microcred_packA_2020_2026.json
│   ├── openalex_search_log_openalex_microcred_packB_2010_2026.json
│   ├── prisma_counts.json
│   ├── prisma_flow.csv
│   ├── prisma_tikz.tex
│   ├── README.md
│   ├── table_core_by_query.tex
│   ├── table_core_by_year.tex
│   ├── table_corpus_overview.tex
│   ├── table_evidence_map_2x2.tex
│   ├── table_theme_topics.tex
│   ├── table_top_venues.tex
│   ├── theme_assignments.csv
│   ├── theme_coding_sheet.csv
│   ├── theme_model_report.md
│   ├── theme_topics.csv
│   └── title_abstract_screening.csv
├── scripts
│   ├── 00_fetch_openalex.py
│   ├── 00z_reset_project.py
│   ├── 01_ingest_records.py
│   ├── 02_deduplicate_records.py
│   ├── 03_prepare_title_abstract_screening.py
│   ├── 04b_ml_autoscreen_title_abstract.py
│   ├── 04d_make_core_analytic_set.py
│   ├── 06_compute_prisma.py
│   ├── 09_generate_manuscript_artifacts.py
│   ├── 10_theme_modeling.py
│   ├── ml_screening.py
│   ├── README.md
│   ├── run_all.sh
│   ├── utils.py
│   └── weak_supervision.py
├── supplementary
│   ├── README.md
│   ├── seedless_triage_rule_inventory.csv
│   ├── seedless_triage_scored_examples.csv
│   └── supplementary_file_s1_seedless_triage_rule_inventory_and_scored_examples.pdf
├── .gitignore
├── .zenodo.json
├── CHANGELOG.md
├── CITATION.cff
├── config.yaml
├── LICENSE
├── requirements-min.txt
└── requirements.txt
```
