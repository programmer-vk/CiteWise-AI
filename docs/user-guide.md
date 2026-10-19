# User guide

This guide walks through the web app (http://localhost:8501) for each kind of user. Every screen you see depends on your **role**: the app shows only the pages your permissions allow, and the server enforces the same rules on every request.

**Contents:**
- [Roles at a glance](#roles-at-a-glance)
- [Everyone: account basics](#everyone-account-basics)
- [Specialists: chat](#specialists-asking-questions)
- [Specialists: documents](#specialists-managing-your-documents)
- [Administrators](#administrators)
- [Tips for good answers](#tips-for-good-answers)
- [FAQ](#faq)

---

## Roles at a glance

| Role | Can read | Can do |
|---|---|---|
| `hr_specialist` | Resumes (`cv`) | Chat, search, upload and manage files in `cv` |
| `banking_specialist` | ZX Bank (`banking`) | The same, for `banking` |
| `automotive_specialist`, `education_specialist`, `aviation_specialist`, `technical_specialist` | Their category | The same, for their category |
| `admin` | Everything, including future categories | Everything: users, roles, categories, full re-indexing, audit log |

Admins can create more roles, for example a `mechanical_specialist` for a new category, or a read-only role with `chat` and `search` but no uploads. A user can hold several roles; their access is the combination.

**Permissions used by the app:**

| Permission | Unlocks |
|---|---|
| `chat`, `search` | Chat and search |
| `ingest` | Upload, preview, ingest |
| `manage_files` | Re-ingest or delete files |
| `manage_categories` | Create and edit categories |
| `manage_users` | Approve sign-ups, edit users |
| `manage_roles` | Edit roles |
| `run_reindex` | Full re-indexing runs |
| `view_audit` | The audit log |

---

## Everyone: account basics

### Signing up

Open **Sign up**, choose a username, email and password (at least 10 characters, not containing your username or email), and pick the **role** you need. Add a short reason to help the administrator decide.

![Sign-up form](images/02-sign-up.png)

### Waiting for approval

You can sign in straight away, but until an administrator approves your request you see this page and no documents. Click **Check again** after you've been told you're approved.

![Access pending](images/03-access-pending.png)

### Signing in and out

Sign in with your username or email. **Sign out** is in the left sidebar. After 5 wrong passwords in a row the account locks for 15 minutes; an administrator can unlock it sooner.

![Sign in](images/01-sign-in.png)

Reloading the browser tab signs you out; your conversations are kept.

### Your account

**Account** shows your roles, categories and permissions. From here you can:

- **Change your password.** This signs you out on every device.
- **Create API keys** for scripts and integrations. A key is shown **once**, and can be limited to some of your categories and given an expiry date. Revoke keys you no longer use.

![Account page](images/10-account.png)

---

## Specialists: asking questions

### The chat page

The **Chat** page offers example questions for your categories, and lists your past conversations in the sidebar.

![Chat home](images/04-chat-home.png)

Type a question and press Enter. You see progress steps (*Understood as… · Re-ranked 30 candidates → top 8 passages · 2 relevant passages*), then the answer streams in.

![A cited answer](images/05-chat-answer.png)

### Checking the sources

Every fact in an answer carries a citation such as `[1]` or `[2]`. Open **Sources** under the answer to see, for each citation:

- the document title and section;
- the category, the file path and the **page or slide** numbers;
- a **relevance** score from the re-ranker, and the passage itself.

![Sources](images/06-chat-sources.png)

If the documents don't contain the answer, the assistant says so rather than guessing, and no sources are shown.

### Follow-up questions

The conversation keeps its context, so you can ask *"and what are the eligibility rules?"* or *"which of them also know SQL?"* without repeating yourself. Long conversations are summarised automatically, so they keep working.

### What you can't ask

- **Other categories.** A question about documents outside your access gets a clear reply listing what you *can* access, and nothing is searched.

  ![No access](images/06b-chat-no-access.png)

- **Off-topic questions** (general knowledge, chit-chat) and **attempts to override the assistant's instructions** get a short refusal.

### Asking about your own files (attachments)

You can attach a file to a conversation and ask about it, on its own or together with your documents. For example: *"Does the plan in the attached memo match ZX Bank's Agriculture Loan rules?"*

1. Click the **+** in the message box and choose a file (PDF, DOCX, PPTX, HTML or Markdown, up to 10 MB). Type your question, or send the file on its own.

   ![Attaching a file](images/18a-chat-attach-file.png)

2. The file appears in a strip at the top of the conversation. Every answer in this conversation now uses it **and** your documents, and cites both.

   ![Answer using an attached file](images/18-chat-attachment-answer.png)

3. Under **Sources**, passages from your file carry an **attached** label; the others come from the knowledge base.

   ![Sources with an attached file](images/19-chat-attachment-sources.png)

**Good to know:**

- **Private to the conversation.** An attached file is visible only to you, in that conversation. It is *not* added to the knowledge base, and nobody else's search can find it. To share a document with your team, upload it under **Ingestion** instead.
- **Small files are read whole**, so *"summarise this"* works. Larger files are searched for the passages relevant to each question.
- **Up to 5 files per conversation.** Remove one with **✕** in the strip. Deleting the conversation deletes its attachments too.
- **Your access still applies.** Attaching a file never opens up other categories: a banking specialist who attaches a CV can ask about that CV, but still can't search the resume collection.

### Web search

If an administrator has configured it, **Allow web search** lets the assistant search the web when your documents don't have the answer. Web sources are labelled `[W1]` with their URL. Resume questions **never** go to the web.

### Managing conversations

The sidebar lists your conversations, newest first, each titled after its first question. Use the **⋯** menu to rename or delete one. Conversations are private: nobody else, not even an administrator, can open them.

---

## Specialists: managing your documents

The **Ingestion** page appears if your role can upload or manage files. Its tabs depend on your permissions.

### Uploading documents

1. On **Upload & ingest**, choose the category; you can only choose your own.
2. Add one or more files: PDF, DOCX, PPTX, HTML or Markdown, up to 25 MB each and 20 per upload.
3. Click **Preview chunks** to see exactly how each file will be split, before anything is stored or paid for. Each chunk shows its token count, type and the context header added to it.
4. Click **Ingest into Pinecone.** A progress bar follows the job, and the report shows files, chunks and the embedding cost.

![Upload and preview](images/07-ingestion-preview.png)

Uploading a file with the same name as an existing one **replaces** it; its old vectors are removed. Files are checked before saving: a renamed `.exe`, or a "PDF" that isn't really one, is rejected.

### Index status

**Index status** shows files, chunks and tokens per category, for your categories only.

![Index status for a specialist](images/08-index-status-specialist.png)

### Managing files

**Manage files** lists every ingested file in your categories. Filter by category, status or name, then select a row to:

- **Re-ingest** it (for example after editing the file);
- **Delete it from the index**, optionally deleting the file from the data folder too.

![Manage files](images/09-manage-files.png)

The **Jobs** tab lists your recent ingestion jobs and their results.

---

## Administrators

Administrators see everything above for every category, plus the **Admin** page and extra ingestion tools.

### Approving sign-up requests

**Admin → Sign-up requests** lists pending requests with the user's reason. Pick the roles to grant (the requested one is pre-selected), add an optional note, and click **Approve** or **Reject**. Approval takes effect at the user's next page load.

![Sign-up requests](images/11-admin-signup-requests.png)

### Managing users

**Users** lists everyone with status, roles and last sign-in. Select a user to:

- **change their roles** (the new set replaces the old);
- **disable** them, which signs them out everywhere at once, or **re-activate** them;
- **unlock** an account locked after failed sign-ins.

You can also **create a user** directly, already active, with roles.

![Users](images/12-admin-users.png)

### Managing roles

**Roles** shows each role's categories, permissions, whether it's offered on the sign-up form, and how many users hold it. Select a role to edit it; changes apply to everyone holding it immediately. The built-in `admin` role can't be changed or deleted.

![Roles](images/13-admin-roles.png)

### Adding a new category and its specialists

For example, to add mechanical manuals:

1. **Ingestion → Upload & ingest → Category → "+ New category".** Enter a slug (`mechanical`), a folder name (`Mechanical`) and a description. The description matters: the chat uses it to decide which category a question is about.
2. **Admin → Roles → Create a role.** Name it `mechanical_specialist`, give it `chat`, `search`, `ingest` and `manage_files` on `mechanical`, and tick **Offer on the sign-up form**.
3. Upload the manuals into `mechanical`. People can now request the new role when they sign up.

### Index status and full runs

As an administrator, **Index status** also shows the total number of vectors in Pinecone.

![Index status for an admin](images/15-index-status-admin.png)

**Full run** processes the whole data folder, or chosen categories, as a background job:

| Option | Effect |
|---|---|
| **Dry run** (on by default) | Loads and chunks only, and reports counts and cost; nothing is written |
| **Force re-embed** | Re-embeds files even if unchanged |
| **Prune** | Removes vectors of files deleted from the data folder |
| **Refit BM25** | Rebuilds keyword statistics and re-ingests everything; use after adding a lot of new material |

![Full run](images/16-full-run.png)

### Audit log

**Audit log** records sign-ups, approvals, role and user changes, category changes, API keys, uploads, runs and deletions: who did it, when, from which IP, and the details. Filter by action (`signup` matches every sign-up event) and date.

![Audit log](images/14-admin-audit-log.png)

### Safety rules

- You can't grant a role, or edit a user, with more access than you have yourself.
- You can't change your own status or roles; another administrator must.
- A role that users still hold can't be deleted.

---

## Tips for good answers

- **Be specific:** *"What is the interest rate on ZX Bank's agriculture loan?"* beats *"rates?"*.
- **Name the subject** when it's ambiguous: the deck, product or company.
- **For resumes, ask for skills and roles:** *"candidates with 5+ years of Java and AWS"*.
- **Check the sources** for anything you'll act on; the relevance score shows how closely each passage matched.
- **Start a new chat** for an unrelated topic, so the earlier context doesn't steer the search.

## FAQ

**Why can't I see the Chat page?** Your account is pending, or your roles don't include `chat`. Ask an administrator.

**I was given a new role, but nothing changed.** Reload the page; roles are checked on every page load.

**Can an administrator read my conversations?** No. Conversations are visible only to their owner.

**The answer says the documents don't cover my question, but I know they do.** Rephrase with the document's own wording, or ask an administrator to check that the file is ingested (**Manage files**, status `done`).

**I uploaded a file but chat doesn't find it.** Check the job finished (**Jobs** tab, status `succeeded`) and the file shows in **Manage files**. Scanned PDFs need Tesseract installed on the server.

**I attached a file but the answer ignores it.** Check it appears in the strip above the conversation. Then ask about it explicitly ("in the attached file…"). For a large file, use words that appear in the part you mean. Scanned files without a text layer can't be read unless the server has OCR.

**Is there an API?** Yes. See the [API reference](api.md). Create a key under **Account → API keys**.
