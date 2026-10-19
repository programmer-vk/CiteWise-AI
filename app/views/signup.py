import streamlit as st

from app.api_client import ApiError
from app.shared import api, call, state

left, center, right = st.columns([1, 1.2, 1])
with center:
    st.markdown("## :material/fact_check: CiteWise")
    st.markdown("### Create an account")
    st.caption("Choose the role you need. An administrator reviews the request; until then you can sign in "
               "but see no documents.")

    roles = call(api().signup_roles) or []
    if not roles:
        st.info("No roles are open for sign-up right now. Ask an administrator for an account.")
        st.stop()

    with st.form("signup"):
        username = st.text_input("Username", help="3-32 characters: letters, digits, '.', '_' or '-'",
                                 autocomplete="username")
        email = st.text_input("Email", autocomplete="email")
        full_name = st.text_input("Full name")
        password = st.text_input("Password", type="password", help="At least 10 characters; not your username "
                                 "or email", autocomplete="new-password")
        confirm = st.text_input("Repeat password", type="password", autocomplete="new-password")
        role = st.selectbox("Role", roles, format_func=lambda r: f"{r['description'] or r['name']} "
                            f"({', '.join(r['categories'])})")
        reason = st.text_area("Why do you need this access? (optional)", max_chars=1000)
        submitted = st.form_submit_button("Request access", type="primary", width="stretch")

    if submitted:
        if password != confirm:
            st.error("The passwords don't match.")
        else:
            try:
                result = api().signup(username=username.strip(), email=email.strip(), full_name=full_name,
                                      password=password, requested_role=role["name"], reason=reason)
            except ApiError as exc:
                st.error(exc.message)
            else:
                state.signed_up = (f"Account **{result['username']}** created. "
                                   + ("You can sign in now." if result["status"] == "active" else
                                      "Sign in to follow your request; an administrator will approve it."))
                st.switch_page("views/login.py")

    st.page_link("views/login.py", label="Already have an account? Sign in", icon=":material/login:")
