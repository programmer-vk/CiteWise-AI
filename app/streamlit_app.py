"""CiteWise web app: a client of the API (start it first with `python -m scripts.run_api`).

    streamlit run app/streamlit_app.py

The pages shown depend on who is signed in: sign-in / sign-up, a pending page, or Chat, Ingestion, Quality
and Admin according to the user's permissions. Hiding a page is only convenience; the API enforces
every permission itself.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import streamlit as st  # noqa: E402

from app import session_cookie  # noqa: E402
from app.api_client import ApiError  # noqa: E402
from app.shared import api, can, sign_out, state  # noqa: E402
from config.settings import get_settings  # noqa: E402

INGEST_PERMISSIONS = ("ingest", "manage_files", "run_reindex")
ADMIN_PERMISSIONS = ("manage_users", "manage_roles", "view_audit")

st.set_page_config(page_title="CiteWise", page_icon=str(ROOT / "app" / "static" / "favicon.png"), layout="wide",
                   menu_items={"Get help": None, "Report a bug": None, "About": "CiteWise: answers with citations."})

client = api()
session_cookie.restore(client)  # a reload opens a new session: sign in again from the cookie
state.me = None
if client.signed_in:
    try:
        state.me = client.me()  # every rerun, so approvals and role changes show up at once
    except ApiError as exc:
        client.tokens.clear()
        if exc.status == 403:  # disabled or rejected account
            state.notice = exc.message
    except httpx.HTTPError:
        st.error(f"Can't reach the API at {get_settings().api_base_url}. Start it with `python -m scripts.run_api`.")
        st.stop()

session_cookie.sync(client)  # keep the cookie in step with the (rotating) refresh token

user = state.me
if user is None:
    pages = [st.Page("views/login.py", title="Sign in", icon=":material/login:", default=True),
             st.Page("views/signup.py", title="Sign up", icon=":material/person_add:")]
elif user["status"] != "active":
    pages = [st.Page("views/pending.py", title="Access pending", icon=":material/hourglass_top:", default=True),
             st.Page("views/account.py", title="Account", icon=":material/account_circle:")]
else:
    pages = []
    if can("chat"):
        pages.append(st.Page("views/chat.py", title="Chat", icon=":material/chat:"))
    if any(can(p) for p in INGEST_PERMISSIONS):
        pages.append(st.Page("views/ingestion.py", title="Ingestion", icon=":material/upload_file:"))
    if can("view_evaluation"):
        pages.append(st.Page("views/quality.py", title="Quality", icon=":material/fact_check:"))
    if any(can(p) for p in ADMIN_PERMISSIONS):
        pages.append(st.Page("views/admin.py", title="Admin", icon=":material/admin_panel_settings:"))
    if not pages:
        pages.append(st.Page("views/pending.py", title="No access yet", icon=":material/hourglass_top:"))
    pages.append(st.Page("views/account.py", title="Account", icon=":material/account_circle:"))

STATIC = ROOT / "app" / "static"
st.logo(str(STATIC / "logo.png"), size="large", icon_image=str(STATIC / "favicon.png"))  # above the page menu
# No framework chrome: the developer menu (its About names the framework), the running indicator and the
# coloured strip at the top. The sidebar's open/close control stays, so the menu works on phones.
st.html("""<style>
  [data-testid="stMainMenu"], [data-testid="stStatusWidget"], [data-testid="stDecoration"],
  [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"] { display: none !important; }
  footer { visibility: hidden; }
</style>""")

if user:
    with st.sidebar:
        roles = ", ".join(user["roles"]) or "no roles yet"
        st.caption(f"Signed in as **{user['username']}** · {roles}")
        st.button("Sign out", icon=":material/logout:", on_click=sign_out, width="stretch")

st.navigation(pages, position="sidebar").run()
