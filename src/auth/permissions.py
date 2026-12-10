from enum import StrEnum


class Permission(StrEnum):
    CHAT = "chat"
    SEARCH = "search"
    INGEST = "ingest"                        # upload / preview / ingest, within the role's categories
    MANAGE_FILES = "manage_files"            # re-ingest / delete files, within the role's categories
    MANAGE_CATEGORIES = "manage_categories"
    MANAGE_USERS = "manage_users"            # approve sign-ups, assign roles, disable accounts
    MANAGE_ROLES = "manage_roles"
    RUN_REINDEX = "run_reindex"              # full re-index, BM25 refit, prune
    VIEW_AUDIT = "view_audit"
    VIEW_EVALUATION = "view_evaluation"      # the Quality page: evaluation results and usage costs
    RUN_EVALUATION = "run_evaluation"        # start or resume evaluation runs (spends API credit)


ALL_PERMISSIONS = frozenset(Permission)
SPECIALIST_PERMISSIONS = frozenset({Permission.CHAT, Permission.SEARCH, Permission.INGEST, Permission.MANAGE_FILES})
