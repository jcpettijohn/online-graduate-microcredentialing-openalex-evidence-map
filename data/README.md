# data/

This directory contains the archived run inputs and intermediates needed to audit the evidence map.

## `raw/`
Archived OpenAlex exports from the working snapshot used to build the included analytic set:
- `openalex_microcred_packA_2020_2026.csv` — Pack A (online/graduate emphasis), 1,088 unique records retrieved before cross-pack deduplication.
- `openalex_microcred_packB_2010_2026.csv` — Pack B (ecosystem/governance baseline), 1,447 unique records retrieved before cross-pack deduplication.

## `processed/`
Pipeline-generated intermediates:
- `records_ingested.csv` — harmonized merged input file.
- `records_deduped.csv` — deduplicated corpus used downstream.
- `duplicates_map.csv` — record-to-canonical mapping for removed duplicates.
- `ingest_report.json` and `dedup_report.json` — machine-readable run reports.

## Archived run summary
- Records retrieved: 2,535
- Duplicates removed: 385
- Deduplicated analytic set: 2,150

Because OpenAlex is a living index, later reruns from the API can drift. These archived CSVs preserve the inputs for the included run snapshot.
