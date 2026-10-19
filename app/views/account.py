import streamlit as st

from app.api_client import ApiError
from app.shared import api, call, me, state

client = api()
user = me()

st.markdown("### Your account")
cols = st.columns(3)
cols[0].metric("Username", user["username"])
cols[1].metric("Status", user["status"])
cols[2].metric("Roles", ", ".join(user["roles"]) or "none")
st.caption(f"{user['email']} · categories: "
           f"{'all' if user['all_categories'] else ', '.join(user['categories']) or 'none'} · "
           f"permissions: {', '.join(user['permissions']) or 'none'}")

with st.expander("Change password", icon=":material/password:"):
    with st.form("change_password", clear_on_submit=True):
        current = st.text_input("Current password", type="password", autocomplete="current-password")
        new = st.text_input("New password", type="password", help="At least 10 characters",
                            autocomplete="new-password")
        repeat = st.text_input("Repeat new password", type="password", autocomplete="new-password")
        if st.form_submit_button("Change password", type="primary"):
            if new != repeat:
                st.error("The new passwords don't match.")
            else:
                try:
                    client.change_password(current, new)
                except ApiError as exc:
                    st.error(exc.message)
                else:
                    state.notice = "Password changed. Every session was signed out; sign in with the new password."
                    state.pop("me", None)
                    st.rerun()

if user["status"] == "active":
    with st.expander("API keys (for scripts)", icon=":material/key:"):
        st.caption("Send a key in the `X-API-Key` header. It has your access, or less if you limit its categories.")
        if "created_api_key" in state:  # not the form's key: Streamlit owns widget/form keys in session state
            st.success("Copy this key now; it won't be shown again.")
            st.code(state.pop("created_api_key"), language=None)
        keys = call(client.api_keys) or []
        for key in keys:
            if key["revoked_at"]:
                continue
            key_col, revoke_col = st.columns([0.8, 0.2], vertical_alignment="center")
            limits = ", ".join(key["categories"]) if key["categories"] else "all your categories"
            key_col.markdown(f"**{key['name']}** · `rag_{key['prefix']}_…` · {limits} · last used "
                             f"{(key['last_used_at'] or 'never')[:16].replace('T', ' ')}")
            if revoke_col.button("Revoke", key=f"revoke_{key['id']}", width="stretch"):
                call(client.revoke_api_key, key["id"])
                st.rerun()
        with st.form("api_key_form", clear_on_submit=True):
            name = st.text_input("Name", placeholder="e.g. nightly report")
            limit = st.multiselect("Limit to categories (optional)", user["categories"])
            days = st.number_input("Expires after (days, 0 = never)", min_value=0, max_value=365, value=90)
            if st.form_submit_button("Create key"):
                created = call(client.create_api_key, name.strip() or "key", limit or None, days or None)
                if created:
                    state.created_api_key = created["key"]
                    st.rerun()
