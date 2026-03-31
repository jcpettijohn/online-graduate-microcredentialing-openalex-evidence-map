# Data dictionary
This dictionary covers the main CSV artifacts retained in the public snapshot.
## `data/raw/openalex_microcred_packA_2020_2026.csv`
- `type` — OpenAlex or imported publication type.
- `title` — Record title.
- `abstract` — Abstract text reconstructed from OpenAlex when available.
- `year` — Publication year.
- `authors` — Semicolon-delimited author string.
- `doi` — Digital Object Identifier.
- `url` — Canonical record URL or DOI URL.
- `keywords` — Keywords/concepts associated with the record.
- `publication` — Publication venue.
- `source_query` — Query stratum that retrieved the record.
- `openalex_id` — OpenAlex work identifier.
- `cited_by_count` — OpenAlex citation count at the time of retrieval.

## `data/raw/openalex_microcred_packB_2010_2026.csv`
- `type` — OpenAlex or imported publication type.
- `title` — Record title.
- `abstract` — Abstract text reconstructed from OpenAlex when available.
- `year` — Publication year.
- `authors` — Semicolon-delimited author string.
- `doi` — Digital Object Identifier.
- `url` — Canonical record URL or DOI URL.
- `keywords` — Keywords/concepts associated with the record.
- `publication` — Publication venue.
- `source_query` — Query stratum that retrieved the record.
- `openalex_id` — OpenAlex work identifier.
- `cited_by_count` — OpenAlex citation count at the time of retrieval.

## `data/processed/records_ingested.csv`
- `record_id` — Stable internal identifier used across pipeline outputs.
- `database` — Source database name.
- `source_file` — Raw input file that contributed the record.
- `type` — OpenAlex or imported publication type.
- `title` — Record title.
- `abstract` — Abstract text reconstructed from OpenAlex when available.
- `authors` — Semicolon-delimited author string.
- `year` — Publication year.
- `doi` — Digital Object Identifier.
- `url` — Canonical record URL or DOI URL.
- `keywords` — Keywords/concepts associated with the record.
- `publication` — Publication venue.
- `source_query` — Query stratum that retrieved the record.
- `openalex_id` — OpenAlex work identifier.
- `cited_by_count` — OpenAlex citation count at the time of retrieval.

## `data/processed/records_deduped.csv`
- `record_id` — Stable internal identifier used across pipeline outputs.
- `database` — Source database name.
- `source_file` — Raw input file that contributed the record.
- `type` — OpenAlex or imported publication type.
- `title` — Record title.
- `abstract` — Abstract text reconstructed from OpenAlex when available.
- `authors` — Semicolon-delimited author string.
- `year` — Publication year.
- `doi` — Digital Object Identifier.
- `url` — Canonical record URL or DOI URL.
- `keywords` — Keywords/concepts associated with the record.
- `publication` — Publication venue.
- `source_query` — Query stratum that retrieved the record.
- `openalex_id` — OpenAlex work identifier.
- `cited_by_count` — OpenAlex citation count at the time of retrieval.

## `outputs/title_abstract_screening.csv`
- `record_id` — Stable internal identifier used across pipeline outputs.
- `database` — Source database name.
- `source_query` — Query stratum that retrieved the record.
- `type` — OpenAlex or imported publication type.
- `openalex_id` — OpenAlex work identifier.
- `cited_by_count` — OpenAlex citation count at the time of retrieval.
- `title` — Record title.
- `year` — Publication year.
- `authors` — Semicolon-delimited author string.
- `publication` — Publication venue.
- `doi` — Digital Object Identifier.
- `url` — Canonical record URL or DOI URL.
- `abstract` — Abstract text reconstructed from OpenAlex when available.
- `keywords` — Keywords/concepts associated with the record.
- `ta_decision` — Retained screening-decision field; in this archived run, all records remained in the analytic set.
- `ta_reason` — Exclusion reason code (blank in the annotation-only archived run).
- `ta_notes` — Free-text notes field.
- `ta_coder` — Manual coder identifier, if used.
- `ta_timestamp` — Timestamp for a manual decision, if used.
- `ta_seed` — Legacy seed flag; unused in the annotation-only archived run.
- `ta_priority` — Legacy prioritization field.
- `ta_model_score` — Ensemble inclusion-probability estimate used for annotation-only ranking.
- `ta_model_score_std` — Ensemble disagreement / uncertainty estimate.
- `ta_decision_source` — Provenance tag for the screening decision/scores.
- `ta_core` — Flag indicating inclusion in the analytic set.
- `ta_core_rank` — Analytic-set rank.
- `ta_core_method` — Method string describing analytic-set selection.
- `ws_label` — Weak-supervision label (`include`, `exclude`, or `unknown`).
- `ws_score` — Additive weak-supervision score for the record.
- `ws_groups` — Semicolon-delimited weak-supervision rule groups matched.
- `ws_has_he_context` — Binary flag for higher-education context cues.
- `ws_has_ai_context` — Binary flag for core micro-credential context cues (legacy column name retained by the pipeline code).

## `outputs/evidence_map_typology.csv`
- `record_id` — Stable internal identifier used across pipeline outputs.
- `purpose` — Heuristic learning-first vs signal-first label.
- `structure` — Heuristic standalone vs stackable label.
- `emap_quadrant` — 2×2 evidence-map quadrant assignment.
- `model_score` — Keyword-based heuristic evidence-map score.
- `title` — Record title.

## `outputs/theme_assignments.csv`
- `record_id` — Stable internal identifier used across pipeline outputs.
- `theme_id` — Auto-generated candidate theme identifier.
- `theme_score` — Per-record score for the assigned candidate theme.
- `theme_top_terms` — Top terms associated with the assigned theme.
- `source_query` — Query stratum that retrieved the record.
- `year` — Publication year.
- `publication` — Publication venue.
- `title` — Record title.
- `doi` — Digital Object Identifier.
- `url` — Canonical record URL or DOI URL.

## `outputs/theme_topics.csv`
- `theme_id` — Auto-generated candidate theme identifier.
- `n_records` — Number of records assigned to the candidate theme.
- `top_terms` — Top TF-IDF/NMF terms used to label the candidate theme.

