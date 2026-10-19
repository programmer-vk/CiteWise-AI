import streamlit as st

from app.shared import api, show_error, state
from app.api_client import ApiError

left, center, right = st.columns([1, 1.2, 1])
with center:
    st.markdown("## :material/fact_check: CiteWise")
    st.caption("Ask your documents. Every answer cited.")
    st.markdown("### Sign in")
    st.caption("Ask questions about the documents your role gives you access to.")
    if "notice" in state:
        st.warning(state.pop("notice"))
    if "signed_up" in state:
        st.success(state.pop("signed_up"))

    with st.form("login"):
        username = st.text_input("Username or email", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")

    if submitted:
        if not username or not password:
            st.error("Enter your username and password.")
        else:
            try:
                api().login(username.strip(), password)
            except ApiError as exc:
                st.error(exc.message)
            except Exception as exc:  # noqa: BLE001 - e.g. the API isn't running
                show_error(exc)
            else:
                st.rerun()

    st.page_link("views/signup.py", label="No account yet? Sign up", icon=":material/person_add:")
