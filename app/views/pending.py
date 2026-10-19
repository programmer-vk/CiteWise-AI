import streamlit as st

from app.shared import me

user = me()
left, center, right = st.columns([1, 1.6, 1])
with center:
    if user["status"] == "pending":
        st.markdown("### Your access request is pending")
        requested = f" for **{user['pending_request']}**" if user.get("pending_request") else ""
        st.info(f"An administrator will review your request{requested}. Until then you can't search or chat. "
                "This page updates when you reload it.")
    else:
        st.markdown("### No document access yet")
        st.info("Your account is active, but your roles don't include chat, search or ingestion. "
                "Ask an administrator to add a role.")
    st.button("Check again", icon=":material/refresh:")
