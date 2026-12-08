#!/usr/bin/env bash
# Copy the local documents and search artifacts to the bucket that Cloud Run mounts at /mnt/storage:
#   data/                       -> gs://<PROJECT_ID>-citewise/data/       (the documents, one folder per category)
#   artifacts/bm25_params.json  -> gs://<PROJECT_ID>-citewise/artifacts/  (needed by every search)
#   artifacts/chunk_cache/      -> gs://<PROJECT_ID>-citewise/artifacts/chunk_cache/  (re-ingestion skips parsing)
#
#   PROJECT_ID=<PROJECT_ID> bash deploy/gcp/sync-data.sh
#   SKIP_FOLDERS="resumes" PROJECT_ID=... bash deploy/gcp/sync-data.sh   # leave out folders (regex alternatives)
#
# Only adds and updates files; nothing in the bucket is deleted.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
BUCKET="gs://${PROJECT_ID}-citewise"
export CLOUDSDK_CORE_PROJECT="$PROJECT_ID"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

[[ -f artifacts/bm25_params.json ]] || { echo "artifacts/bm25_params.json is missing: run python -m scripts.ingest --all first" >&2; exit 1; }

exclude=()
[[ -n "${SKIP_FOLDERS:-}" ]] && exclude=(--exclude "^(${SKIP_FOLDERS})/")

echo "== documents"
gcloud storage rsync --recursive "${exclude[@]}" data "${BUCKET}/data"
echo "== BM25 parameters"
gcloud storage cp artifacts/bm25_params.json "${BUCKET}/artifacts/bm25_params.json"
if [[ -d artifacts/chunk_cache ]]; then
  echo "== chunk cache"
  gcloud storage rsync --recursive artifacts/chunk_cache "${BUCKET}/artifacts/chunk_cache"
fi
echo "Done: $(gcloud storage du --summarize --readable-sizes "$BUCKET" | awk '{print $1}') in $BUCKET"
