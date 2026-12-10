#!/usr/bin/env bash
# One-time Google Cloud setup for CiteWise. Safe to re-run: existing resources are kept.
#
#   gcloud auth login && gcloud config set project <PROJECT_ID>
#   PROJECT_ID=<PROJECT_ID> GITHUB_REPO=<owner>/<repo> bash deploy/gcp/bootstrap.sh
#
# Optional settings:
#   REGION      default us-east4 (Virginia, next to the Pinecone index in aws us-east-1)
#   ENV_FILE    default .env: API keys are copied from it into Secret Manager (never printed);
#               keys that are missing there are asked for
#   SQL_TIER    default db-f1-micro (shared core, the cheapest; db-g1-small or db-custom-1-3840 for more load)
#
# Creates: APIs, an Artifact Registry repository, service accounts, Cloud SQL PostgreSQL 18, a storage bucket,
# Secret Manager secrets, and Workload Identity Federation so GitHub Actions deploys without a key file.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}" "${GITHUB_REPO:?set GITHUB_REPO, e.g. your-name/citewise}"
REGION="${REGION:-us-east4}"
ENV_FILE="${ENV_FILE:-.env}"
SQL_TIER="${SQL_TIER:-db-f1-micro}"

export CLOUDSDK_CORE_PROJECT="$PROJECT_ID"
# gcloud on Windows ends lines with CRLF, and Git Bash keeps the \r: strip it from every captured value.
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)' | tr -d '\r')"
RUNTIME_SA="citewise-run@${PROJECT_ID}.iam.gserviceaccount.com"
UI_SA="citewise-ui@${PROJECT_ID}.iam.gserviceaccount.com"
DEPLOYER_SA="citewise-deployer@${PROJECT_ID}.iam.gserviceaccount.com"
SQL_INSTANCE="citewise-db"
SQL_CONNECTION="${PROJECT_ID}:${REGION}:${SQL_INSTANCE}"
BUCKET="${PROJECT_ID}-citewise"
POOL="github"

exists() { "$@" > /dev/null 2>&1; }
step() { printf '\n== %s\n' "$*"; }

# put_secret NAME: stores standard input as a new version of the secret (created if needed)
put_secret() {
  exists gcloud secrets describe "$1" || gcloud secrets create "$1" --replication-policy automatic --labels app=citewise > /dev/null
  gcloud secrets versions add "$1" --data-file=- > /dev/null
  echo "   stored secret $1"
}

# env_value KEY: the value of KEY in ENV_FILE, without quotes (empty if absent)
env_value() {
  [[ -f "$ENV_FILE" ]] || return 0
  grep -E "^$1=" "$ENV_FILE" | tail -n 1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/" || true
}

# api_key_secret NAME ENV_KEY required|optional
api_key_secret() {
  local name=$1 key=$2 need=$3 value
  if exists gcloud secrets describe "$name"; then
    echo "   kept secret $name"
    return
  fi
  value="$(env_value "$key")"
  if [[ -z "$value" && -t 0 ]]; then
    read -rsp "   $key (input hidden$([[ $need == optional ]] && echo ', Enter to skip')): " value; echo
  fi
  if [[ -z "$value" ]]; then
    [[ $need == required ]] && { echo "   $key is required" >&2; exit 1; }
    echo "   skipped $name (optional)"
    return
  fi
  printf '%s' "$value" | put_secret "$name"
}

step "APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com sqladmin.googleapis.com \
  secretmanager.googleapis.com storage.googleapis.com iam.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com cloudresourcemanager.googleapis.com

step "Artifact Registry: ${REGION}-docker.pkg.dev/${PROJECT_ID}/citewise"
if ! exists gcloud artifacts repositories describe citewise --location "$REGION"; then
  gcloud artifacts repositories create citewise --repository-format docker --location "$REGION" \
    --description "CiteWise container images"
fi
policy="$(mktemp)"
cat > "$policy" <<'JSON'
[
  {"name": "keep-recent", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 10}},
  {"name": "delete-old", "action": {"type": "Delete"}, "condition": {"olderThan": "2592000s"}}
]
JSON
gcloud artifacts repositories set-cleanup-policies citewise --location "$REGION" --policy "$policy" --no-dry-run > /dev/null
rm -f "$policy"

step "Service accounts"
for sa in citewise-run:"CiteWise API and jobs" citewise-ui:"CiteWise UI (no permissions)" citewise-deployer:"CiteWise GitHub deployer"; do
  id="${sa%%:*}"
  exists gcloud iam service-accounts describe "${id}@${PROJECT_ID}.iam.gserviceaccount.com" \
    || gcloud iam service-accounts create "$id" --display-name "${sa#*:}"
done

step "Cloud SQL: ${SQL_CONNECTION} (creating an instance takes about 10 minutes)"
if ! exists gcloud sql instances describe "$SQL_INSTANCE"; then
  gcloud sql instances create "$SQL_INSTANCE" --database-version POSTGRES_18 --edition enterprise \
    --tier "$SQL_TIER" --region "$REGION" --storage-type SSD --storage-size 10 --storage-auto-increase \
    --backup-start-time 03:00 --availability-type zonal --deletion-protection
fi
exists gcloud sql databases describe citewise --instance "$SQL_INSTANCE" \
  || gcloud sql databases create citewise --instance "$SQL_INSTANCE"

step "Secrets"
if ! exists gcloud secrets describe citewise-database-url; then
  # The database password exists only inside the citewise-database-url secret.
  db_password="$(openssl rand -hex 24)"
  gcloud sql users create citewise --instance "$SQL_INSTANCE" --password "$db_password" > /dev/null 2>&1 \
    || gcloud sql users set-password citewise --instance "$SQL_INSTANCE" --password "$db_password" > /dev/null
  printf '%s' "postgresql+psycopg://citewise:${db_password}@/citewise?host=/cloudsql/${SQL_CONNECTION}" \
    | put_secret citewise-database-url
  unset db_password
else
  echo "   kept secret citewise-database-url"
fi
if ! exists gcloud secrets describe citewise-jwt-secret-key; then
  openssl rand -base64 48 | tr -d '\n' | put_secret citewise-jwt-secret-key   # a new key, not the local one
else
  echo "   kept secret citewise-jwt-secret-key"
fi
api_key_secret citewise-openai-api-key OPENAI_API_KEY required
api_key_secret citewise-pinecone-api-key PINECONE_API_KEY required
api_key_secret citewise-langsmith-api-key LANGSMITH_API_KEY optional
api_key_secret citewise-tavily-api-key TAVILY_API_KEY optional
api_key_secret citewise-gemini-api-key GEMINI_API_KEY optional
api_key_secret citewise-groq-api-key GROQ_API_KEY optional
if ! exists gcloud secrets describe citewise-admin-password; then
  if [[ -t 0 ]]; then
    read -rsp "   Password for the first CiteWise admin (10+ characters, input hidden): " admin_password; echo
    read -rsp "   Repeat it: " admin_repeat; echo
    [[ "$admin_password" == "$admin_repeat" ]] || { echo "   Passwords don't match." >&2; exit 1; }
    [[ ${#admin_password} -ge 10 ]] || { echo "   Use at least 10 characters." >&2; exit 1; }
    printf '%s' "$admin_password" | put_secret citewise-admin-password
    unset admin_password admin_repeat
  else
    echo "   skipped citewise-admin-password (no terminal); see docs/deployment.md"
  fi
else
  echo "   kept secret citewise-admin-password"
fi

step "Storage bucket: gs://${BUCKET} (documents, BM25 parameters, chunk cache)"
if ! exists gcloud storage buckets describe "gs://${BUCKET}"; then
  gcloud storage buckets create "gs://${BUCKET}" --location "$REGION" --uniform-bucket-level-access \
    --public-access-prevention --enable-hierarchical-namespace
fi

step "Permissions: runtime service account (least privilege)"
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${RUNTIME_SA}" \
  --role roles/cloudsql.client --condition None > /dev/null
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member "serviceAccount:${RUNTIME_SA}" \
  --role roles/storage.objectUser > /dev/null
for secret in $(gcloud secrets list --filter 'labels.app=citewise' --format 'value(name.basename())' | tr -d '\r'); do
  gcloud secrets add-iam-policy-binding "$secret" --member "serviceAccount:${RUNTIME_SA}" \
    --role roles/secretmanager.secretAccessor > /dev/null
done

step "Permissions: GitHub deployer service account"
for role in roles/run.admin roles/secretmanager.viewer; do   # viewer: secret names only, never values
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${DEPLOYER_SA}" \
    --role "$role" --condition None > /dev/null
done
gcloud artifacts repositories add-iam-policy-binding citewise --location "$REGION" \
  --member "serviceAccount:${DEPLOYER_SA}" --role roles/artifactregistry.writer > /dev/null
for sa in "$RUNTIME_SA" "$UI_SA"; do   # deploy services that run as these accounts
  gcloud iam service-accounts add-iam-policy-binding "$sa" --member "serviceAccount:${DEPLOYER_SA}" \
    --role roles/iam.serviceAccountUser > /dev/null
done

step "Workload Identity Federation: only ${GITHUB_REPO} on master may deploy"
exists gcloud iam workload-identity-pools describe "$POOL" --location global \
  || gcloud iam workload-identity-pools create "$POOL" --location global --display-name "GitHub Actions"
wif_mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref"
wif_condition="assertion.repository == '${GITHUB_REPO}' && assertion.ref == 'refs/heads/master'"
if exists gcloud iam workload-identity-pools providers describe github --location global --workload-identity-pool "$POOL"; then
  # Re-applied so that re-running with a corrected GITHUB_REPO takes effect.
  gcloud iam workload-identity-pools providers update-oidc github --location global --workload-identity-pool "$POOL" \
    --attribute-mapping "$wif_mapping" --attribute-condition "$wif_condition" > /dev/null
else
  gcloud iam workload-identity-pools providers create-oidc github --location global --workload-identity-pool "$POOL" \
    --display-name "GitHub OIDC" --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "$wif_mapping" --attribute-condition "$wif_condition"
fi
gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}" \
  > /dev/null

cat <<EOF

Done. Next steps:

1. Upload the documents and the search artifacts to the bucket:
     PROJECT_ID=${PROJECT_ID} bash deploy/gcp/sync-data.sh

2. In GitHub: Settings -> Secrets and variables -> Actions -> Variables, add
     GCP_PROJECT_ID      ${PROJECT_ID}
     GCP_PROJECT_NUMBER  ${PROJECT_NUMBER}
     GCP_REGION          ${REGION}
   (These are identifiers, not secrets. No key file is needed.)

3. Push to master (or run the "Deploy" workflow). Then create the first admin and index the documents:
     see docs/deployment.md, "After the first deployment".
EOF
