import json
from datetime import datetime, time, timezone

import streamlit as st

from app.api_client import ApiError
from app.shared import api, call, can, me, show_error

PERMISSIONS = ["chat", "search", "ingest", "manage_files", "manage_categories", "manage_users", "manage_roles",
               "run_reindex", "view_audit"]

client = api()
user = me()

tab_names = (["Sign-up requests", "Users"] if can("manage_users") else []) + \
            (["Roles"] if can("manage_roles") else []) + (["Audit log"] if can("view_audit") else [])
tabs = dict(zip(tab_names, st.tabs(tab_names)))


def role_names() -> list[str]:
    """Roles an admin can pick. Without manage_roles, only the ones offered at sign-up are listed."""
    if can("manage_roles"):
        return [r["name"] for r in call(client.roles) or []]
    return [r["name"] for r in call(client.signup_roles) or []]


def short(ts: str | None) -> str:
    return (ts or "")[:16].replace("T", " ")


# ---------- sign-up requests ----------
if "Sign-up requests" in tabs:
    with tabs["Sign-up requests"]:
        status = st.segmented_control("Show", ["pending", "approved", "rejected", "all"], default="pending",
                                      key="request_status") or "pending"
        requests = call(client.signup_requests, status) or []
        if not requests:
            st.caption("No requests." if status != "pending" else "No requests are waiting.")
        names = role_names() if status == "pending" and requests else []
        for req in requests:
            with st.container(border=True):
                st.markdown(f"**{req['username']}** · {req['email']}" + (f" · {req['full_name']}" if req["full_name"] else ""))
                st.caption(f"Requested **{req['requested_role'] or '(deleted role)'}** on {short(req['created_at'])}"
                           + (f" · {req['status']} {short(req['reviewed_at'])}" if req["status"] != "pending" else ""))
                if req["reason"]:
                    st.markdown(f"> {req['reason']}")
                if req["review_note"]:
                    st.caption(f"Note: {req['review_note']}")
                if req["status"] != "pending":
                    continue
                default = [req["requested_role"]] if req["requested_role"] in names else []
                roles = st.multiselect("Roles to grant", names, default=default, key=f"roles_{req['id']}")
                note = st.text_input("Note (optional)", key=f"note_{req['id']}")
                approve_col, reject_col = st.columns(2)
                if approve_col.button("Approve", key=f"approve_{req['id']}", type="primary", width="stretch",
                                      disabled=not roles):
                    if call(client.approve, req["id"], roles, note):
                        st.toast(f"Approved {req['username']}.")
                        st.rerun()
                if reject_col.button("Reject", key=f"reject_{req['id']}", width="stretch"):
                    if call(client.reject, req["id"], note):
                        st.toast(f"Rejected {req['username']}.")
                        st.rerun()

# ---------- users ----------
if "Users" in tabs:
    with tabs["Users"]:
        status_col, search_col = st.columns([0.3, 0.7])
        status = status_col.selectbox("Status", ["(any)", "active", "pending", "disabled", "rejected"])
        query = search_col.text_input("Search", placeholder="username, email or name")
        page = call(client.users, status=None if status == "(any)" else status, q=query or None, limit=200) or \
            {"items": [], "total": 0}
        users = page["items"]
        table = st.dataframe(
            [{"Username": u["username"], "Email": u["email"], "Name": u["full_name"], "Status": u["status"],
              "Roles": ", ".join(u["roles"]), "Last sign-in": short(u["last_login_at"]),
              "Locked": "yes" if u["locked_until"] else ""} for u in users],
            hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="users_table",
        )
        st.caption(f"{len(users)} of {page['total']} users. Select one to edit.")

        selected = table.selection.rows if table and table.selection else []
        if selected:
            target = call(client.user, users[selected[0]]["id"])
            if target:
                names = sorted(set(role_names()) | set(target["roles"]))
                with st.form(f"edit_user_{target['id']}"):
                    st.markdown(f"**{target['username']}** · categories: "
                                f"{'all' if target['all_categories'] else ', '.join(target['categories']) or 'none'}"
                                f" · {target['active_api_keys']} API key(s)")
                    full_name = st.text_input("Full name", value=target["full_name"])
                    is_self = target["id"] == user["id"]
                    new_status = st.selectbox("Status", ["active", "disabled"], disabled=is_self,
                                              index=0 if target["status"] != "disabled" else 1,
                                              help="You can't change your own status" if is_self else
                                              "Activating a pending account also approves its request")
                    roles = st.multiselect("Roles", names, default=target["roles"], disabled=is_self)
                    unlock = st.checkbox("Unlock (clear failed sign-ins)", disabled=not target["locked_until"])
                    if st.form_submit_button("Save", type="primary"):
                        changes = {"full_name": full_name, "unlock": unlock}
                        if not is_self:
                            if new_status != target["status"]:
                                changes["status"] = new_status
                            if sorted(roles) != sorted(target["roles"]):
                                changes["roles"] = roles
                        if call(client.update_user, target["id"], **changes):
                            st.toast(f"Saved {target['username']}.")
                            st.rerun()

        with st.expander("Create a user", icon=":material/person_add:"):
            with st.form("create_user", clear_on_submit=True):
                username = st.text_input("Username")
                email = st.text_input("Email")
                full_name = st.text_input("Full name")
                password = st.text_input("Initial password", type="password", help="At least 10 characters")
                roles = st.multiselect("Roles", role_names())
                if st.form_submit_button("Create", type="primary"):
                    created = call(client.create_user, username=username.strip(), email=email.strip(),
                                   full_name=full_name, password=password, roles=roles)
                    if created:
                        st.toast(f"Created {created['username']}.")
                        st.rerun()

# ---------- roles ----------
if "Roles" in tabs:
    with tabs["Roles"]:
        roles = call(client.roles) or []
        categories = [c["slug"] for c in call(client.categories) or []]
        table = st.dataframe(
            [{"Role": r["name"], "Description": r["description"],
              "Categories": "all" if r["all_categories"] else ", ".join(r["categories"]),
              "Permissions": ", ".join(r["permissions"]), "On sign-up form": "yes" if r["requestable"] else "",
              "Users": r["users"], "System": "yes" if r["is_system"] else ""} for r in roles],
            hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="roles_table",
        )
        st.caption("Select a role to edit it. Changes apply to everyone holding it immediately.")

        selected = table.selection.rows if table and table.selection else []
        if selected:
            role = roles[selected[0]]
            with st.form(f"edit_role_{role['id']}"):
                st.markdown(f"**{role['name']}**" + (" · system role: only the description can change"
                                                     if role["is_system"] else ""))
                description = st.text_input("Description", value=role["description"])
                permissions = st.multiselect("Permissions", PERMISSIONS, default=role["permissions"],
                                             disabled=role["is_system"])
                role_categories = st.multiselect("Categories", sorted(set(categories) | set(role["categories"])),
                                                 default=role["categories"], disabled=role["is_system"])
                requestable = st.checkbox("Offer on the sign-up form", value=role["requestable"],
                                          disabled=role["is_system"])
                save_col, delete_col = st.columns(2)
                save = save_col.form_submit_button("Save", type="primary", width="stretch")
                delete = delete_col.form_submit_button("Delete role", width="stretch",
                                                       disabled=role["is_system"] or role["users"] > 0,
                                                       help="Only roles nobody holds can be deleted")
            if save:
                changes = {"description": description}
                if not role["is_system"]:
                    changes |= {"permissions": permissions, "categories": role_categories, "requestable": requestable}
                if call(client.update_role, role["id"], **changes):
                    st.toast(f"Saved {role['name']}.")
                    st.rerun()
            if delete:
                try:
                    client.delete_role(role["id"])
                except ApiError as exc:
                    show_error(exc)
                else:
                    st.toast(f"Deleted {role['name']}.")
                    st.rerun()

        with st.expander("Create a role", icon=":material/add:"):
            st.caption("For example a specialist for a new category: chat, search, ingest and manage_files on it.")
            with st.form("create_role", clear_on_submit=True):
                name = st.text_input("Name", placeholder="mechanical_specialist")
                description = st.text_input("Description", placeholder="Mechanical specialist: machine manuals")
                permissions = st.multiselect("Permissions", PERMISSIONS, default=["chat", "search"])
                role_categories = st.multiselect("Categories", categories)
                requestable = st.checkbox("Offer on the sign-up form")
                if st.form_submit_button("Create", type="primary"):
                    created = call(client.create_role, name=name.strip(), description=description,
                                   permissions=permissions, categories=role_categories, requestable=requestable)
                    if created:
                        st.toast(f"Created {created['name']}.")
                        st.rerun()

# ---------- audit ----------
if "Audit log" in tabs:
    with tabs["Audit log"]:
        action_col, since_col, until_col = st.columns(3)
        action = action_col.text_input("Action", placeholder="e.g. signup, role, ingest.uploaded")
        since = since_col.date_input("From", value=None)
        until = until_col.date_input("Until (inclusive)", value=None)
        page_number = st.number_input("Page", min_value=1, value=1, step=1)
        filters = {"action": action.strip() or None, "limit": 100, "offset": (page_number - 1) * 100}
        if since:
            filters["since"] = datetime.combine(since, time.min, tzinfo=timezone.utc).isoformat()
        if until:
            filters["until"] = datetime.combine(until, time.max, tzinfo=timezone.utc).isoformat()
        page = call(client.audit, **filters) or {"items": [], "total": 0}
        st.dataframe(
            [{"When": short(e["created_at"]), "Who": e["username"] or "", "Action": e["action"], "Target": e["target"],
              "Details": json.dumps(e["details"], ensure_ascii=False) if e["details"] else "", "IP": e["ip"]}
             for e in page["items"]],
            hide_index=True, width="stretch",
        )
        st.caption(f"{page['total']} events")
