# Deployment: CI/CD and Google Cloud

How CiteWise is tested on every push and deployed to Google Cloud Run from GitHub. For the ordered first launch, follow the [GCP go-live checklist](gcp-go-live.md); this page explains each part.

**Contents:** [Overview](#overview) · [Continuous integration](#continuous-integration) · [Google Cloud architecture](#google-cloud-architecture) · [First-time setup](#first-time-setup) · [After the first deployment](#after-the-first-deployment) · [Everyday use](#everyday-use) · [Costs](#costs) · [Troubleshooting](#troubleshooting)

---

## Overview

```mermaid
flowchart LR
    Dev[git push / pull request] --> CI
    subgraph GitHub Actions
        CI[CI<br/>pytest + PostgreSQL 18<br/>image build + smoke test] -->|passed on master| CD[Deploy<br/>build · push · migrate · deploy]
    end
    CD -->|Workload Identity<br/>no key files| AR[(Artifact Registry<br/>citewise image)]
    CD --> J[Cloud Run job<br/>citewise-migrate]
    CD --> API[Cloud Run<br/>citewise-api]
    CD --> UI[Cloud Run<br/>citewise-ui]
```

| File | What it does |
|---|---|
| [.github/workflows/ci.yml](../.github/workflows/ci.yml) | On every push and pull request: runs all tests against a real PostgreSQL 18, builds the Docker image and checks that the API and the UI start |
| [.github/workflows/deploy.yml](../.github/workflows/deploy.yml) | After CI passes on `master` (or when started by hand): builds and pushes the image, runs the migrations, deploys the API and the UI |
| [.github/dependabot.yml](../.github/dependabot.yml) | Weekly pull requests that update the Actions and Python packages; CI checks each one |
| [deploy/gcp/bootstrap.sh](../deploy/gcp/bootstrap.sh) | One-time Google Cloud setup: database, bucket, secrets, service accounts, GitHub trust |
| [deploy/gcp/sync-data.sh](../deploy/gcp/sync-data.sh) | Copies `data/` and the search artifacts into the bucket |
| [deploy/gcp/deploy.sh](../deploy/gcp/deploy.sh) | The deployment itself; the workflow runs it, and you can run it by hand |
| [deploy/gcp/api.env.yaml](../deploy/gcp/api.env.yaml) | Non-secret production settings (models, index name, limits) |

One image serves every role: the API, the UI and the jobs differ only in their start command.

## Continuous integration

`ci.yml` has two jobs, which run in parallel.

**Tests:**
- Python 3.12 with `pip` caching.
- A `postgres:18` service container provides the test database.
- `REQUIRE_TEST_DATABASE=1` makes the PostgreSQL tests **fail** if the database is unreachable. Locally they are skipped instead.
- No test calls OpenAI, Pinecone or Tavily, so CI needs **no secrets**. Pull requests from forks can run it safely.
- The JUnit report is uploaded as the `test-results` artifact.

**Docker image:**
- Builds the image with the GitHub Actions layer cache, which the deploy workflow reuses.
- Starts one container as the API and one as the UI.
- Waits for `GET /api/v1/health` and `GET /_stcore/health`. On failure, the containers' logs are printed.

To require CI before merging: **Settings → Branches → Add rule** for `master`, then tick *Require status checks* and choose **Tests** and **Docker image**.

## Google Cloud architecture

| Component | Google Cloud service | Notes |
|---|---|---|
| API | Cloud Run service `citewise-api` | 2 vCPU, 4 GiB. **Exactly one instance**: rate limits, chat turn slots and the ingestion worker live in the process. CPU stays allocated, so ingestion jobs keep running between requests. Request timeout is 60 min, for streamed answers. |
| UI | Cloud Run service `citewise-ui` | 1 vCPU, 1 GiB, scales from 0 to 3. Session affinity keeps a browser on one instance (Streamlit sessions are in memory). Has no secrets and no permissions. |
| Migrations | Cloud Run job `citewise-migrate` | `alembic upgrade head` plus the seed data. Runs before every API deployment. |
| One-off commands | Cloud Run job `citewise-task` | Ingestion, creating the admin, `check_setup`… |
| Database | Cloud SQL for PostgreSQL 18, `citewise-db` | Reached through the Cloud SQL Unix socket, so no public IP is needed in the app. Daily backups. |
| Documents and artifacts | Cloud Storage bucket `<project>-citewise` | Mounted at `/mnt/storage` with Cloud Storage FUSE. Holds `data/` (the documents and uploads), `artifacts/bm25_params.json` and the chunk cache. |
| Secrets | Secret Manager | The OpenAI, Pinecone, LangSmith and Tavily keys, `JWT_SECRET_KEY`, `DATABASE_URL` and the first admin password. Injected as environment variables. |
| Images | Artifact Registry `citewise` | Tagged with the commit SHA and `latest`. Keeps the 10 most recent; older ones are removed after 30 days. |
| GitHub → Google trust | Workload Identity Federation | Only this repository, and only `master`, can deploy. There are no long-lived keys in GitHub. |

Pinecone, OpenAI and LangSmith stay where they are. The default region, `us-east4` (Virginia), is close to the Pinecone index in AWS `us-east-1`.

**Service accounts, least privilege:**

| Account | Can |
|---|---|
| `citewise-run` (API and jobs) | Connect to Cloud SQL, read and write the bucket, read the CiteWise secrets |
| `citewise-ui` | Nothing; it only calls the API over HTTPS |
| `citewise-deployer` (GitHub Actions) | Deploy to Cloud Run, push images, list secret *names* (never their values) |

## First-time setup

You need:
- a Google Cloud project with billing enabled;
- the [gcloud CLI](https://cloud.google.com/sdk/docs/install), signed in as a project owner (Cloud Shell has it already);
- the code pushed to a GitHub repository (see [Development → Publishing to GitHub](development.md#publishing-to-github));
- documents ingested locally, so that `artifacts/bm25_params.json` exists.

### 1. Create the Google Cloud resources

From the project folder, in **Git Bash** on Windows, or in Cloud Shell after cloning the repository:

```bash
gcloud auth login
gcloud config set project <PROJECT_ID>
PROJECT_ID=<PROJECT_ID> GITHUB_REPO=<github-user>/<repo> bash deploy/gcp/bootstrap.sh
```

The script:
- enables the APIs;
- creates the Artifact Registry repository, the three service accounts, the Cloud SQL instance and the bucket. Creating the instance takes about **10 minutes**.
- stores the secrets:
  - **API keys** are read from your local `.env` and never printed. Any key that is missing there is asked for, with hidden input.
  - **The database password and a new `JWT_SECRET_KEY`** are generated. They exist only in Secret Manager.
  - **The first admin's password** is asked for, with hidden input.
- grants the permissions and sets up GitHub's Workload Identity Federation;
- finishes by printing the three values for step 3.

It is safe to run again. Existing resources and secrets are kept. Run it again after adding an optional key (LangSmith or Tavily), so the API is allowed to read the new secret.

Options: `REGION` (default `us-east4`), `ENV_FILE` (default `.env`) and `SQL_TIER` (default `db-f1-micro`, the cheapest).

### 2. Upload the documents and the search artifacts

```bash
PROJECT_ID=<PROJECT_ID> bash deploy/gcp/sync-data.sh
SKIP_FOLDERS="resumes" PROJECT_ID=<PROJECT_ID> bash deploy/gcp/sync-data.sh    # to leave a folder out
```

This copies `data/`, `artifacts/bm25_params.json` and `artifacts/chunk_cache/`. The bucket is private. The upload only adds and updates files; nothing in the bucket is deleted.

### 3. Connect GitHub

In the repository, open **Settings → Secrets and variables → Actions → Variables** and add:

| Variable | Value |
|---|---|
| `GCP_PROJECT_ID` | your project id |
| `GCP_PROJECT_NUMBER` | the project number (the script prints it) |
| `GCP_REGION` | `us-east4`, or the region you chose |
| `API_MIN_INSTANCES` *(optional)* | `1` keeps the API warm with no cold starts, at always-on cost. The default is `0`. |

These are identifiers, not secrets. Nothing secret is stored in GitHub. Until `GCP_PROJECT_ID` is set, the Deploy workflow is skipped, so CI works on its own.

Optionally, under **Settings → Environments → production**, add *Required reviewers*. Each deployment then waits for your approval.

### 4. Deploy

Push to `master`. Alternatively, open **Actions → Deploy → Run workflow**. The workflow:

1. builds the image and pushes `…/citewise/citewise:<commit-sha>`;
2. updates both jobs and runs **`citewise-migrate`**. If a migration fails, nothing else is deployed.
3. deploys **`citewise-api`**, then **`citewise-ui`**, pointing the UI at the API;
4. checks both health endpoints. The URLs are shown on the run's summary page and on the `production` environment.

The service URLs are fixed: `https://citewise-api-<PROJECT_NUMBER>.<REGION>.run.app` and `https://citewise-ui-<PROJECT_NUMBER>.<REGION>.run.app`.

## After the first deployment

**Create the first administrator.** The password is the one you entered in `bootstrap.sh`; the job reads it from Secret Manager.

```bash
gcloud run jobs execute citewise-task --region <REGION> --wait \
  --args=-m,scripts.create_admin,--username,admin,--email,you@example.com,--password-env,ADMIN_PASSWORD
```

**Index the documents** into the new database's manifest:

```bash
gcloud run jobs execute citewise-task --region <REGION> --wait --args=-m,scripts.ingest,--all
```

- With the uploaded chunk cache, files aren't parsed again. Only the embeddings are recomputed, which costs about $0.07 for the sample corpus.
- Vector ids come from each file's content, so the vectors already in Pinecone are **overwritten, not duplicated**. The cloud and your local setup can share one index.

**Check readiness.** Open `https://citewise-api-<PROJECT_NUMBER>.<REGION>.run.app/api/v1/health/ready`. Every check (database, Pinecone, BM25, prompts, OpenAI key) should show `"ok": true`.

Then open the UI URL and sign in as `admin`.

## Everyday use

| Task | How |
|---|---|
| Deploy a change | Merge to `master`. CI runs, then Deploy. |
| Deploy again without a change | **Actions → Deploy → Run workflow** |
| Roll back | **Cloud Run → citewise-api → Revisions →** route 100% to the previous revision (do the same for the UI). Or run `IMAGE=…:<old-sha> … bash deploy/gcp/deploy.sh` |
| Change a setting | Edit [deploy/gcp/api.env.yaml](../deploy/gcp/api.env.yaml) and merge |
| Rotate a key | `gcloud secrets versions add citewise-openai-api-key --data-file=-`, paste the key, press Ctrl-D (Ctrl-Z then Enter on Windows), then redeploy |
| Logs | `gcloud run services logs read citewise-api --region <REGION> --limit 100`, or Cloud Logging in the console |
| Health and checks | `gcloud run jobs execute citewise-task --region <REGION> --wait` (runs `scripts.check_setup`) |
| Add documents | Upload them in the app (Ingestion page), or run `sync-data.sh` and then the ingest job |
| Database shell | `gcloud sql connect citewise-db --user citewise --database citewise` (the password is in the `citewise-database-url` secret) |
| Run the deployment by hand | `PROJECT_ID=… PROJECT_NUMBER=… REGION=… IMAGE=… bash deploy/gcp/deploy.sh` |

**Limits on Cloud Run:**
- Request bodies are capped at **32 MiB**, so `MAX_REQUEST_MB` is set to 32, and the UI's upload limit matches it. Upload larger sets in several batches, or with `sync-data.sh`.
- Uploaded documents live in the bucket, so they survive redeployments. Chat attachments live in PostgreSQL and Pinecone.
- The UI calls the API from its own server, so all UI users share the per-IP limits on sign-in, sign-up and refresh. [api.env.yaml](../deploy/gcp/api.env.yaml) raises those limits to allow for this.
- A deployment restarts the API and marks any running ingestion job as failed. An idle API instance can also be shut down mid-job, so run large ingestions with the `citewise-task` job.
- The Cloud SQL instance has deletion protection. To delete it, first run `gcloud sql instances patch citewise-db --no-deletion-protection`.

## Costs

Rough monthly figures in `us-east4` for a demo with light use. Check the [pricing calculator](https://cloud.google.com/products/calculator) for your case.

| Item | Approximate cost |
|---|---|
| Cloud SQL `db-f1-micro`, 10 GB SSD, backups | about $10–12 |
| Cloud Run with `API_MIN_INSTANCES=0` | Billed only while an instance is running; usually a few dollars for demos. The first request after an idle period takes about 10–20 s (a cold start). |
| Cloud Run with `API_MIN_INSTANCES=1` | About $100+ for an always-on 2 vCPU / 4 GiB instance |
| Storage, Artifact Registry, Secret Manager | Under $1 |
| OpenAI, Pinecone, LangSmith | Unchanged: billed by those providers |

To stop paying when you are not demoing:
- set `API_MIN_INSTANCES=0`;
- stop the database with `gcloud sql instances patch citewise-db --activation-policy NEVER`, and start it again with `ALWAYS`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Deploy workflow skipped | `GCP_PROJECT_ID` isn't set, the branch isn't `master`, or CI failed |
| `auth` step: *Permission 'iam.serviceAccounts.getAccessToken' denied* | `GITHUB_REPO` given to `bootstrap.sh` doesn't match the repository (it is case-sensitive). Run the script again with the right value. |
| *The user-provided container failed to start* | Open the revision's logs. It is usually a missing secret, or a `JWT_SECRET_KEY` shorter than 32 bytes. |
| Readiness: `bm25` *missing* | Run `sync-data.sh`, then check that `gs://<project>-citewise/artifacts/bm25_params.json` exists |
| Readiness: `database` *schema … is not the latest* | The migrate job failed: `gcloud run jobs executions list --job citewise-migrate --region <REGION>`, then read its logs |
| Uploads fail with *Permission denied* under `/mnt/storage` | The bucket must be mounted with `uid=1000;gid=1000` (`deploy.sh` does this), and `citewise-run` needs `roles/storage.objectUser` on the bucket |
| `413` on upload | The request was over 32 MiB; upload fewer files at a time |
| The UI says it can't reach the API | `API_BASE_URL` on `citewise-ui` must be the API's URL; redeploying sets it |
