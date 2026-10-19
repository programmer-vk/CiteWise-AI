import time
from datetime import datetime

import streamlit as st

from app.api_client import ApiError
from app.shared import api, call, can, md, show_error, state

NEW_CATEGORY = "+ New category"
STAGES = {
    "queued": "Waiting for the previous job to finish",
    "starting": "Starting",
    "discover": "Finding files",
    "prepare": "Loading and chunking",
    "fit_sparse": "Fitting BM25",
    "embed_upsert": "Embedding and upserting",
    "prune": "Pruning",
    "done": "Done",
}
SUPPORTED = ["pdf", "html", "htm", "docx", "pptx", "md"]

client = api()


def follow_job(job: dict) -> dict | None:
    """Poll a job until it finishes, with a progress bar."""
    bar = st.progress(0.0, text=STAGES["queued"])
    while job["status"] in ("queued", "running"):
        time.sleep(1)
        job = call(client.job, job["id"])
        if job is None:
            return None
        fraction = min(job["done"] / job["total"], 1.0) if job["total"] else 0.0
        counts = f": {job['done']:,}/{job['total']:,}" if job["total"] else ""
        bar.progress(fraction, text=f"{STAGES.get(job['stage'], job['stage'])}{counts}")
    bar.empty()
    return job


def show_report(job: dict | None) -> None:
    if job is None:
        return
    if job["status"] == "failed":
        st.error(f"Job {job['id']} failed: {job['error']}")
        return
    report = job["report"] or {}
    cols = st.columns(4)
    cols[0].metric("Files ingested", report.get("ingested_files", 0))
    cols[1].metric("Chunks", f"{report.get('chunks', 0):,}")
    cols[2].metric("Vectors upserted", f"{report.get('upserted', 0):,}")
    cols[3].metric("Embedding cost", f"${report.get('est_cost_usd', 0):.4f}")
    if report.get("dry_run"):
        st.info(f"Dry run: {report.get('discovered', 0)} files would be processed. Nothing was written.")
    if report.get("unchanged"):
        st.info(f"{report['unchanged']} file(s) unchanged since the last ingestion were skipped.")
    for path, error in report.get("failed", []):
        st.error(f"{path}: {error}")
    for path, warning in report.get("warnings", []):
        st.warning(f"{path}: {warning}")
    if report.get("failed_count", 0) > len(report.get("failed", [])):
        st.caption(f"{report['failed_count']} failures in total; the first {len(report['failed'])} are shown.")
    if not report.get("failed_count") and not report.get("dry_run"):
        st.success(f"Done in {report.get('elapsed_s', 0):.0f}s. The new content is searchable in Chat.")


def run_and_show(start, *args, **kwargs) -> None:
    job = call(start, *args, **kwargs)
    if job:
        st.caption(f"Job {job['id']} started.")
        show_report(follow_job(job))


tab_names = (["Upload & ingest"] if can("ingest") else []) + ["Index status"] + \
            (["Manage files"] if can("manage_files") else []) + (["Full run"] if can("run_reindex") else []) + ["Jobs"]
tabs = dict(zip(tab_names, st.tabs(tab_names)))

# ---------- upload ----------
if "Upload & ingest" in tabs:
    with tabs["Upload & ingest"]:
        categories = call(client.categories) or []
        options = [c["slug"] for c in categories] + ([NEW_CATEGORY] if can("manage_categories") else [])
        described = {c["slug"]: c for c in categories}
        if "pending_category" in state:  # a widget's value can only be set before it is drawn
            state.category_choice = state.pop("pending_category")
        choice = st.selectbox("Category", options, key="category_choice",
                              format_func=lambda s: s if s == NEW_CATEGORY else f"{s} — {described[s]['description']}")

        if choice == NEW_CATEGORY:
            with st.form("new_category"):
                slug = st.text_input("Slug", placeholder="e.g. healthcare", help="Lowercase; used in filters and citations")
                folder = st.text_input("Folder under data/", placeholder="e.g. Medora Hospitals")
                description = st.text_input("Description", placeholder="What these documents are about")
                if st.form_submit_button("Create category", type="primary"):
                    created = call(client.create_category, slug=slug.strip(), folders=[folder.strip()],
                                   description=description)
                    if created:
                        state.pending_category = created["slug"]
                        st.toast(f"Created '{created['slug']}'. Give a role access to it on the Admin page.")
                        st.rerun()
        elif choice:
            category = described[choice]
            st.caption(f"Files are saved to `data/{category['folders'][0]}/` and then embedded into Pinecone. "
                       "Re-uploading a file with the same name replaces its old version in the index.")
            files = st.file_uploader("Files", accept_multiple_files=True, type=SUPPORTED)
            preview_col, ingest_col = st.columns(2)
            preview = preview_col.button("Preview chunks", icon=":material/visibility:", disabled=not files,
                                         width="stretch")
            ingest = ingest_col.button("Ingest into Pinecone", icon=":material/cloud_upload:", type="primary",
                                       disabled=not files, width="stretch")

            if preview and files:
                for f in files:
                    with st.spinner(f"Chunking {f.name}..."):
                        result = call(client.preview, choice, f.name, f.getvalue(), error_prefix=f"{f.name}: ")
                    if result is None:
                        continue
                    label = f"{f.name}: {result['chunk_count']} chunks, {result['token_count']:,} tokens"
                    with st.expander(label, expanded=len(files) == 1):
                        if result["error"]:
                            st.error(result["error"])
                        for warning in result["warnings"]:
                            st.warning(warning)
                        for chunk in result["chunks"]:
                            st.markdown(f"**{chunk['id'].split(':')[-1]}** · {chunk['token_count']} tokens · "
                                        f"{chunk['chunk_type']} · {md(chunk['context'])}")
                            st.text(chunk["text"])

            if ingest and files:
                run_and_show(client.upload, choice, [(f.name, f.getvalue()) for f in files])

# ---------- status ----------
with tabs["Index status"]:
    st.button("Refresh", icon=":material/refresh:", key="refresh_stats")
    stats = call(client.index_stats)
    if stats:
        totals = stats["totals"]
        cols = st.columns(4)
        pinecone = stats["pinecone"]
        cols[0].metric("Vectors in Pinecone", f"{pinecone['total_vectors']:,}" if pinecone and pinecone["available"]
                       else ("unavailable" if pinecone else "—"),
                       help=None if pinecone else "Index-wide numbers are shown to users who see every category")
        cols[1].metric("Files ingested", f"{totals['files']:,}")
        cols[2].metric("Chunks recorded", f"{totals['chunks']:,}")
        fitted = stats["bm25_fitted_at"]
        cols[3].metric("BM25 fitted", datetime.fromisoformat(fitted).strftime("%Y-%m-%d") if fitted else "no")
        st.caption(f"{stats['embedding_model']} @ {stats['embedding_dimensions']}D + BM25")
        st.dataframe(
            [{"Category": c["category"], "Files": c["files"], "Failed": c["failed_files"], "Chunks": c["chunks"],
              "Tokens": c["tokens"], "Last ingested": (c["last_ingested_at"] or "")[:16].replace("T", " ")}
             for c in stats["categories"]],
            hide_index=True, width="stretch",
        )

# ---------- manage ----------
if "Manage files" in tabs:
    with tabs["Manage files"]:
        filter_col, status_col, search_col = st.columns([0.3, 0.2, 0.5])
        my_categories = [c["slug"] for c in (call(client.categories) or [])]
        chosen = filter_col.selectbox("Category", ["(all)"] + my_categories)
        chosen_status = status_col.selectbox("Status", ["(any)", "done", "failed"])
        query = search_col.text_input("Search file names", placeholder="e.g. loan")
        page = call(client.files, category=None if chosen == "(all)" else chosen, limit=500,
                    status=None if chosen_status == "(any)" else chosen_status, q=query or None) or \
            {"items": [], "total": 0}
        records = page["items"]
        table = st.dataframe(
            [{"File": r["rel_path"], "Category": r["category"], "Status": r["status"], "Chunks": r["chunk_count"],
              "Tokens": r["token_count"], "Updated": (r["updated_at"] or "")[:16].replace("T", " "),
              "Error": r["error"] or ""} for r in records],
            hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="manage_table",
        )
        shown = f"{len(records):,} of {page['total']:,}" if page["total"] > len(records) else f"{len(records):,}"
        st.caption(f"{shown} files. Select a row to re-ingest or delete it.")

        selected_rows = table.selection.rows if table and table.selection else []
        if selected_rows:
            record = records[selected_rows[0]]
            st.markdown(f"**{md(record['rel_path'])}** · {record['chunk_count']} chunks")
            reingest_col, delete_col = st.columns(2)
            if reingest_col.button("Re-ingest", icon=":material/sync:", width="stretch"):
                run_and_show(client.reingest, record["rel_path"])
            with delete_col.popover("Delete from index", icon=":material/delete:", width="stretch"):
                remove_file = st.checkbox("Also delete the file from the data folder")
                if st.button("Confirm delete", type="primary", key="confirm_delete"):
                    try:
                        result = client.delete_file(record["rel_path"], remove_from_disk=remove_file)
                    except ApiError as exc:
                        show_error(exc)
                    else:
                        st.toast(f"Removed {result['vectors_deleted']} vectors for {record['rel_path']}.",
                                 icon=":material/delete:")
                        st.rerun()

# ---------- full run ----------
if "Full run" in tabs:
    with tabs["Full run"]:
        st.caption("Process the whole data folder (or some categories). Unchanged files are skipped unless forced.")
        with st.form("full_run"):
            all_categories = [c["slug"] for c in (call(client.categories) or [])]
            chosen = st.multiselect("Categories", all_categories, placeholder="All categories")
            cols = st.columns(4)
            force = cols[0].checkbox("Force re-embed", help="Re-embed files even if unchanged")
            prune = cols[1].checkbox("Prune", help="Remove vectors of files that no longer exist on disk")
            refit = cols[2].checkbox("Refit BM25", help="Refit keyword statistics and re-ingest everything")
            dry_run = cols[3].checkbox("Dry run", value=True, help="Only load and chunk; report counts and cost")
            if st.form_submit_button("Start", type="primary"):
                run_and_show(client.run_ingestion, categories=chosen or None, force=force, prune=prune,
                             refit_sparse=refit, dry_run=dry_run)

# ---------- jobs ----------
with tabs["Jobs"]:
    st.button("Refresh", icon=":material/refresh:", key="refresh_jobs")
    jobs = (call(client.jobs, limit=50) or {"items": []})["items"]
    if not jobs:
        st.caption("No jobs yet.")
    st.dataframe(
        [{"Job": j["id"], "Type": j["type"], "Status": j["status"], "Stage": STAGES.get(j["stage"], j["stage"]),
          "Progress": f"{j['done']:,}/{j['total']:,}" if j["total"] else "",
          "Files": (j["report"] or {}).get("ingested_files", ""),
          "Started": (j["started_at"] or "")[:19].replace("T", " "), "Error": j["error"] or ""} for j in jobs],
        hide_index=True, width="stretch",
    )
