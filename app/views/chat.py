import streamlit as st

from app.api_client import ApiError
from app.shared import api, call, md, me, render_sources, show_error, state

EXAMPLES = {
    "aviation": "How many business class seats does CloudWay 24's A350 have?",
    "banking": "What loans does ZX Bank offer for farmers?",
    "cv": "Find candidates with Python and machine learning experience",
    "education": "When is the last day to withdraw from a course in spring 2025?",
    "automotive": "Which Aventro Motors models are electric?",
    "technical": "How do I authenticate with the Velvera Technologies API?",
}

ATTACHMENT_TYPES = ["pdf", "docx", "pptx", "html", "htm", "md"]

client = api()
user = me()
state.setdefault("thread_id", None)
options = state.get("chat_options") or call(client.chat_options) or {"web_search_available": False}
state.chat_options = options


def open_thread(thread_id: str | None) -> None:
    state.thread_id = thread_id


def ask_example(question: str) -> None:
    state.pending_prompt = question


# ---------- sidebar: new chat, web toggle, history ----------
with st.sidebar:
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=open_thread, args=(None,))
    web = options["web_search_available"]
    allow_web = st.toggle(
        "Allow web search", value=web, disabled=not web,
        help=("Searches the web (Tavily) when the documents don't have the answer. Never used for resume questions."
              if web else "Web search isn't configured on the server (TAVILY_API_KEY)."),
    )

    st.caption("History")
    conversations = call(client.conversations) or []
    if not conversations:
        st.caption("No conversations yet.")
    for conv in conversations:
        current = conv["id"] == state.thread_id
        title_col, menu_col = st.columns([0.8, 0.2], vertical_alignment="center")
        title_col.button(
            conv["title"], key=f"open_{conv['id']}", type="primary" if current else "tertiary",
            width="stretch", on_click=open_thread, args=(conv["id"],),
            help=f"{conv['message_count']} messages · updated {(conv['updated_at'] or '')[:16].replace('T', ' ')}",
        )
        with menu_col.popover(":material/more_horiz:", width="stretch"):
            new_title = st.text_input("Rename", value=conv["title"], key=f"title_{conv['id']}")
            if st.button("Save name", key=f"rename_{conv['id']}", width="stretch"):
                if call(client.rename_conversation, conv["id"], new_title) is not None:
                    st.rerun()
            if st.button("Delete conversation", key=f"delete_{conv['id']}", type="primary",
                         icon=":material/delete:", width="stretch"):
                try:
                    client.delete_conversation(conv["id"])
                except ApiError as exc:
                    show_error(exc)
                else:
                    if current:
                        state.thread_id = None
                    st.rerun()

# ---------- main: history + input ----------
history, attachments = [], []
if state.thread_id:
    try:
        detail = client.conversation(state.thread_id)
        history, attachments = detail["messages"], detail.get("attachments", [])
    except ApiError as exc:
        if exc.status == 404:  # deleted elsewhere
            state.thread_id = None
        else:
            show_error(exc)

if not history:
    st.markdown("### Ask your documents")
    categories = ", ".join(user["categories"]) if not user["all_categories"] else "every category"
    st.caption(f"Answers come from the documents you can access ({categories}) and cite their sources. "
               "Follow-up questions keep the context. Attach a file with :material/attach_file: to ask about "
               "it too.")
    examples = [q for slug, q in EXAMPLES.items() if user["all_categories"] or slug in user["categories"]]
    cols = st.columns(2)
    for i, example in enumerate(examples):
        cols[i % 2].button(example, key=f"example_{i}", width="stretch", on_click=ask_example, args=(example,))

if attachments:
    with st.container(border=True):
        st.caption(":material/attach_file: Attached to this conversation (only you can see them; answers use them "
                   "along with your documents)")
        cols = st.columns(min(len(attachments), 3))
        for i, attachment in enumerate(attachments):
            with cols[i % len(cols)]:
                name_col, remove_col = st.columns([0.82, 0.18], vertical_alignment="center")
                parts = attachment["chunk_count"]
                name_col.markdown(f"**{md(attachment['filename'])}** · {parts} part{'s' if parts != 1 else ''}")
                if remove_col.button(":material/close:", key=f"detach_{attachment['id']}",
                                     help=f"Remove {attachment['filename']}"):
                    call(client.remove_attachment, state.thread_id, attachment["id"])
                    st.rerun()

for turn in history:
    with st.chat_message(turn["role"]):
        st.markdown(md(turn["content"]))
        if turn.get("cached_from"):
            st.caption(f":material/bolt: Answered instantly from the cache: same question as "
                       f"“{md(turn['cached_from'])}” asked earlier.")
        render_sources(turn["sources"])


def ensure_conversation() -> str | None:
    if not state.thread_id:
        created = call(client.create_conversation)
        if created is None:
            return None
        state.thread_id = created["id"]
    return state.thread_id


submitted = st.chat_input("Ask a question about your documents, or attach a file", accept_file="multiple",
                          file_type=ATTACHMENT_TYPES)
if submitted is not None and not isinstance(submitted, str):
    prompt, files = (submitted.text or "").strip(), list(submitted.files or [])
else:
    prompt, files = submitted or state.pop("pending_prompt", None), []

if files:
    if ensure_conversation() is None:
        st.stop()
    attached = []
    for f in files:
        with st.spinner(f"Reading and indexing {f.name}..."):
            result = call(client.attach, state.thread_id, f.name, f.getvalue(), error_prefix=f"{f.name}: ")
        if result:
            attached.append(result["filename"])
    if attached:
        st.toast(f"Attached {', '.join(attached)}", icon=":material/attach_file:")
    if not prompt:
        st.rerun()  # show the attachments; the next question will use them

if prompt:
    if ensure_conversation() is None:
        st.stop()
    with st.chat_message("user"):
        st.markdown(md(prompt))
        if files:
            st.caption(":material/attach_file: " + ", ".join(md(f.name) for f in files))
    with st.chat_message("assistant"):
        status = st.status("Understanding the question...", expanded=False)
        answer_box = st.empty()
        answer, final = "", None
        try:
            for event, data in client.ask_stream(state.thread_id, prompt, allow_web=allow_web):
                if event == "status":
                    status.write(md(data["text"]))
                    status.update(label=md(data["text"]))
                elif event == "token":
                    answer += data["text"]
                    answer_box.markdown(md(answer) + " ▌")
                elif event == "error":
                    status.update(label="Something went wrong", state="error")
                    st.error(f"{data['message']} (request id {data.get('request_id')})")
                elif event == "done":
                    final = data
        except ApiError as exc:
            status.update(label="Not sent", state="error")
            show_error(exc)
        except Exception as exc:  # noqa: BLE001 - e.g. the connection dropped; the answer is still saved
            status.update(label="Connection lost", state="error")
            st.error(f"The connection to the API was lost ({type(exc).__name__}). The answer is still saved; "
                     "reopen the conversation in a moment.")
        if final:
            answer_box.markdown(md(final["answer"]))
            status.update(label="Answered", state="complete")
            render_sources(final["sources"])
    if final:
        st.rerun()  # refresh the sidebar (new conversation title, ordering)
