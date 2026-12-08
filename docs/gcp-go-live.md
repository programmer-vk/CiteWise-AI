# GCP go-live checklist

The first launch of CiteWise on Google Cloud, in order. Tick each step before starting the next. [Deployment](deployment.md) explains the architecture, costs and troubleshooting.

| Setting | Value |
|---|---|
| GCP project ID | `project-ce08fcd3-1de7-4397-9f1` |
| GCP project number | `466845409633` |
| Region | `us-east4` (close to the Pinecone index in AWS `us-east-1`) |
| GitHub repository | `programmer-vk/CiteWise-AI` |
| Deploy branch | `master` |
| App URL | `https://citewise-ui-466845409633.us-east4.run.app` |
| API URL | `https://citewise-api-466845409633.us-east4.run.app` |

Your `gcloud` default Cloud Run region is `asia-south1`, so keep `--region us-east4` on every command below.

Use **Git Bash** for the commands, from the project folder.

## 1. Decide about the resumes in the public repository

- [ ] Decide what to do with `data/resumes/`. All 2,484 resume PDFs are publicly downloadable from the GitHub repository today, and [docs/development.md](development.md) warns against this.

If they contain real people's details, make the repository private (**Settings → General → Danger Zone**) before anything else. Removing them from the latest commit isn't enough, because they stay in Git history. A public mirror or fork may also already hold them.

## 2. Set spending limits

The app is public and each question costs money, so set these before it goes live.

- [ ] Create a Google Cloud budget with email alerts: **Billing → Budgets & alerts → Create budget**. A budget only alerts; it doesn't stop spending.
- [ ] Set a monthly limit in the OpenAI dashboard.
- [ ] Check the usage limits on your Pinecone and Tavily plans.

## 3. Push the code and get CI green

The workflows and deployment files are not on GitHub yet. Review the changes first.

```bash
git status
git check-ignore -v .env        # must print a .gitignore rule; if it prints nothing, STOP
git add .
git commit -m "Add CI/CD and Google Cloud deployment"
git push origin master
```

- [ ] In GitHub **Actions**, the **CI** run passes both **Tests** and **Docker image**.

**Deploy** is skipped at this point. That's expected, because `GCP_PROJECT_ID` isn't set yet.

## 4. Create the Google Cloud resources

This starts billing, mainly for Cloud SQL (about $10–12 a month). It takes about 15 minutes.

```bash
gcloud auth login
gcloud config set project project-ce08fcd3-1de7-4397-9f1
PROJECT_ID=project-ce08fcd3-1de7-4397-9f1 \
GITHUB_REPO=programmer-vk/CiteWise-AI \
REGION=us-east4 \
bash deploy/gcp/bootstrap.sh
```

API keys are copied from `.env` into Secret Manager without being printed. When asked, enter a password for the first admin: at least 10 characters, and save it in your password manager.

- [ ] The script ends with `Done. Next steps:`.

The script is safe to run again if it stops partway.

For more than a few people using the app at once, add `SQL_TIER=db-g1-small` to the command above. The app can open up to 40 database connections, but `db-f1-micro` allows about 25. It costs more, so check the [pricing calculator](https://cloud.google.com/products/calculator).

## 5. Upload the documents and search data

About 135 MB goes to the private bucket.

```bash
PROJECT_ID=project-ce08fcd3-1de7-4397-9f1 bash deploy/gcp/sync-data.sh
```

- [ ] The script ends with `Done:` and the bucket's size.

## 6. Connect GitHub to Google Cloud

In the repository, open **Settings → Secrets and variables → Actions → Variables** and add these three. They are identifiers, so no secrets go into GitHub.

| Variable | Value |
|---|---|
| `GCP_PROJECT_ID` | `project-ce08fcd3-1de7-4397-9f1` |
| `GCP_PROJECT_NUMBER` | `466845409633` |
| `GCP_REGION` | `us-east4` |

- [ ] All three variables are saved, with exact spelling.

## 7. Deploy

Open **Actions → Deploy → Run workflow**, choose `master`, leave the input empty and run it. It takes about 10–15 minutes.

- [ ] The run is green. Its summary page shows the app and API URLs.

A readiness warning in this run is fine; step 8 clears it. From now on, every push to `master` that passes CI deploys automatically.

## 8. Create the admin and index the documents

Replace `you@example.com` with your email.

```bash
gcloud run jobs execute citewise-task --region us-east4 --wait \
  --args=-m,scripts.create_admin,--username,admin,--email,you@example.com,--password-env,ADMIN_PASSWORD

gcloud run jobs execute citewise-task --region us-east4 --wait \
  --args=-m,scripts.ingest,--all
```

Ingestion reuses the uploaded chunk cache, so it re-embeds rather than re-parses. That costs about $0.07 in OpenAI usage for the sample documents.

- [ ] Both jobs finish successfully.
- [ ] Every check shows `"ok": true` at <https://citewise-api-466845409633.us-east4.run.app/api/v1/health/ready>.

## 9. Test the live app

Open <https://citewise-ui-466845409633.us-east4.run.app>. The first load after an idle period takes about 10–20 seconds.

- [ ] Sign in as `admin`.
- [ ] Ask a question and check that the answer cites a source.
- [ ] Upload a small file on the Ingestion page and ask about it.
- [ ] Sign up as a new user in a private window, then approve the request as admin.
- [ ] Sign in as that user and confirm they see only the categories their role allows.

## 10. Lock it down

- [ ] Change the admin password on the Account page.
- [ ] Remove the bootstrap password, then run **Deploy** again so the job stops referencing it:
  ```bash
  gcloud secrets delete citewise-admin-password
  ```
- [ ] Protect `master`: **Settings → Branches → Add rule**, then require the **Tests** and **Docker image** checks.
- [ ] Optional: add yourself as a required reviewer under **Settings → Environments → production**, so each deployment waits for your approval.
- [ ] Optional: set `API_DOCS_ENABLED` to `"false"` in [api.env.yaml](../deploy/gcp/api.env.yaml) to hide the public API schema.
- [ ] Optional: add the variable `API_MIN_INSTANCES=1` to avoid cold starts. This costs about $100 or more a month.
- [ ] Optional: connect your own domain under **Cloud Run → Manage custom domains**.

## Known limits

- **Sign-in limits are shared.** All UI users count as one client for the sign-in, sign-up and refresh limits, so a burst of real users can trigger a `429`. The limits are raised to allow for this, and they can be changed in [api.env.yaml](../deploy/gcp/api.env.yaml).
- **Don't deploy during an ingestion.** A deployment restarts the API and marks running ingestion jobs as failed. Use the `citewise-task` job for large ingestions.
- **Only one API instance runs.** Rate limits and the ingestion worker live in that one process. Expect a limit on how many people it can serve; adding instances needs code changes.
- **Dependencies aren't pinned.** [requirements.txt](../requirements.txt) uses `>=`, so a rebuild can pick up newer packages than the ones CI tested. Pin exact versions before relying on this in serious production.

## If something goes wrong

- **A step fails:** check [Troubleshooting](deployment.md#troubleshooting).
- **A bad deployment:** open **Cloud Run → citewise-api → Revisions** and route 100% of traffic to the previous revision. Do the same for `citewise-ui`.
- **Logs:** `gcloud run services logs read citewise-api --region us-east4 --limit 100`
