#!/usr/bin/env bash
# Deploy an image that is already in Artifact Registry to Cloud Run:
#   1. the jobs citewise-migrate (schema + seed data) and citewise-task (one-off commands);
#   2. run the migrations;
#   3. the API service, then the UI service;
#   4. a smoke test.
#
# Used by .github/workflows/deploy.yml; it also runs by hand in Cloud Shell (not Git Bash, which rewrites
# arguments such as mount-path=/mnt/storage into Windows paths):
#   PROJECT_ID=my-project PROJECT_NUMBER=123456789 REGION=us-east4 \
#   IMAGE=us-east4-docker.pkg.dev/my-project/citewise/citewise:<tag> bash deploy/gcp/deploy.sh
#
# Resource names match deploy/gcp/bootstrap.sh. Secrets stay in Secret Manager; this script only names them.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}" "${PROJECT_NUMBER:?set PROJECT_NUMBER}" "${REGION:?set REGION}" "${IMAGE:?set IMAGE}"
API_MIN_INSTANCES="${API_MIN_INSTANCES:-0}"   # 1 keeps the API warm (no cold starts), at always-on cost

export CLOUDSDK_CORE_PROJECT="$PROJECT_ID" CLOUDSDK_RUN_REGION="$REGION"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUNTIME_SA="citewise-run@${PROJECT_ID}.iam.gserviceaccount.com"
UI_SA="citewise-ui@${PROJECT_ID}.iam.gserviceaccount.com"
SQL_CONNECTION="${PROJECT_ID}:${REGION}:citewise-db"
BUCKET="${PROJECT_ID}-citewise"
# Cloud Run's deterministic service URLs, known before the first deployment
API_URL="https://citewise-api-${PROJECT_NUMBER}.${REGION}.run.app"
UI_URL="https://citewise-ui-${PROJECT_NUMBER}.${REGION}.run.app"

secret_exists() { gcloud secrets describe "$1" > /dev/null 2>&1; }

# ---------- configuration ----------
secrets="OPENAI_API_KEY=citewise-openai-api-key:latest,PINECONE_API_KEY=citewise-pinecone-api-key:latest"
secrets+=",JWT_SECRET_KEY=citewise-jwt-secret-key:latest,DATABASE_URL=citewise-database-url:latest"
tracing=false
if secret_exists citewise-langsmith-api-key; then
  secrets+=",LANGSMITH_API_KEY=citewise-langsmith-api-key:latest"; tracing=true
fi
if secret_exists citewise-tavily-api-key; then
  secrets+=",TAVILY_API_KEY=citewise-tavily-api-key:latest"
fi
# Free evaluation judges (config/eval.yaml); without them evaluations use the paid OpenAI key.
if secret_exists citewise-gemini-api-key; then
  secrets+=",GEMINI_API_KEY=citewise-gemini-api-key:latest"
fi
if secret_exists citewise-groq-api-key; then
  secrets+=",GROQ_API_KEY=citewise-groq-api-key:latest"
fi
task_secrets="$secrets"
if secret_exists citewise-admin-password; then
  task_secrets+=",ADMIN_PASSWORD=citewise-admin-password:latest"   # only the one-off job sees it
fi

env_file="$(mktemp)"
trap 'rm -f "$env_file"' EXIT
cat "$here/api.env.yaml" > "$env_file"
printf '\nAPI_BASE_URL: "%s"\nCORS_ORIGINS: "%s"\nLANGSMITH_TRACING: "%s"\n' "$API_URL" "$UI_URL" "$tracing" >> "$env_file"

# The API and the jobs: Cloud SQL, the storage bucket (documents, BM25 parameters, chunk cache), secrets.
# uid/gid 1000 is the image's "app" user, so it can write uploads into the bucket.
backend=(
  --image "$IMAGE"
  --service-account "$RUNTIME_SA"
  --set-cloudsql-instances "$SQL_CONNECTION"
  --env-vars-file "$env_file"
  --clear-volumes --add-volume "name=storage,type=cloud-storage,bucket=${BUCKET},mount-options=uid=1000;gid=1000"
  --clear-volume-mounts --add-volume-mount "volume=storage,mount-path=/mnt/storage"
  --cpu 2 --memory 4Gi
  --labels app=citewise
  --quiet
)

# ---------- jobs ----------
echo "::group::Jobs"
gcloud run jobs deploy citewise-migrate "${backend[@]}" --set-secrets "$secrets" \
  --tasks 1 --max-retries 0 --task-timeout 15m \
  --command sh --args="-c,python -m alembic upgrade head && python -m scripts.setup_checkpointer && python -m scripts.seed_categories && python -m scripts.seed_roles"

# One-off commands, e.g. (see docs/deployment.md):
#   gcloud run jobs execute citewise-task --wait --args=-m,scripts.ingest,--all
gcloud run jobs deploy citewise-task "${backend[@]}" --set-secrets "$task_secrets" \
  --tasks 1 --max-retries 0 --task-timeout 6h \
  --command python --args="-m,scripts.check_setup"
echo "::endgroup::"

echo "::group::Migrations"
gcloud run jobs execute citewise-migrate --wait
echo "::endgroup::"

# ---------- API ----------
# One instance, one worker: rate limits, chat turn slots and the ingestion job worker live in the process.
# CPU stays allocated between requests so ingestion jobs keep running in the background.
echo "::group::API"
gcloud run deploy citewise-api "${backend[@]}" --set-secrets "$secrets" \
  --port 8010 --concurrency 40 --timeout 3600 \
  --min-instances "$API_MIN_INSTANCES" --max-instances 1 \
  --no-cpu-throttling --cpu-boost --execution-environment gen2 \
  --startup-probe "httpGet.path=/api/v1/health,httpGet.port=8010,periodSeconds=5,timeoutSeconds=3,failureThreshold=24" \
  --no-invoker-iam-check
echo "::endgroup::"

# ---------- UI ----------
# Streamlit keeps each browser session in memory: session affinity sends a browser back to the same instance.
echo "::group::UI"
gcloud run deploy citewise-ui --image "$IMAGE" --service-account "$UI_SA" \
  --port 8501 --command streamlit \
  --args "run,app/streamlit_app.py,--server.address,0.0.0.0,--server.port,8501,--server.headless,true,--browser.gatherUsageStats,false,--server.maxUploadSize,32" \
  --set-env-vars "API_BASE_URL=${API_URL}" \
  --cpu 1 --memory 1Gi --concurrency 80 --timeout 3600 \
  --min-instances 0 --max-instances 3 --session-affinity --cpu-boost \
  --startup-probe "httpGet.path=/_stcore/health,httpGet.port=8501,periodSeconds=5,timeoutSeconds=3,failureThreshold=24" \
  --no-invoker-iam-check --labels app=citewise --quiet
echo "::endgroup::"

# ---------- smoke test ----------
curl -fsS --retry 5 --retry-delay 3 --retry-all-errors "$API_URL/api/v1/health" > /dev/null
curl -fsS --retry 5 --retry-delay 3 --retry-all-errors "$UI_URL/_stcore/health" > /dev/null
ready_status=$(curl -s -o /dev/null -w '%{http_code}' "$API_URL/api/v1/health/ready" || true)
if [[ "$ready_status" != "200" ]]; then
  # Not fatal: a fresh project has no BM25 parameters until the data is uploaded (deploy/gcp/sync-data.sh).
  echo "::warning::API readiness returned $ready_status. Check $API_URL/api/v1/health/ready"
fi

echo "API: $API_URL/docs"
echo "UI:  $UI_URL"
if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  { echo "api_url=$API_URL"; echo "ui_url=$UI_URL"; } >> "$GITHUB_OUTPUT"
fi
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  # shellcheck disable=SC2016  # the backticks are Markdown
  printf '### Deployed\n\n| | |\n|---|---|\n| App | %s |\n| API docs | %s/docs |\n| Image | `%s` |\n| Readiness | %s |\n' \
    "$UI_URL" "$API_URL" "$IMAGE" "$ready_status" >> "$GITHUB_STEP_SUMMARY"
fi
