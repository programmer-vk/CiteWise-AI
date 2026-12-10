"""evaluation permissions for admin and demo roles

Revision ID: 64290aa0bcc0
Revises: 798181b20f93
Create Date: 2026-12-10 17:03:44.231170

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '64290aa0bcc0'
down_revision: Union[str, Sequence[str], None] = '798181b20f93'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


# Seeded roles are never changed by scripts/seed_roles.py once they exist, so roles created before these
# permissions existed get them here: admin can view and run evaluations; the read-only demo role can view.
GRANTS = {"admin": ("view_evaluation", "run_evaluation"), "demo": ("view_evaluation",)}


def upgrade() -> None:
    """Grant the evaluation permissions to the existing admin and demo roles."""
    conn = op.get_bind()
    for role, permissions in GRANTS.items():
        role_id = conn.execute(sa.text("SELECT id FROM roles WHERE name = :name"), {"name": role}).scalar()
        if role_id is None:
            continue
        for permission in permissions:
            exists = conn.execute(sa.text("SELECT 1 FROM role_permissions WHERE role_id = :r AND permission = :p"),
                                  {"r": role_id, "p": permission}).scalar()
            if not exists:
                conn.execute(sa.text("INSERT INTO role_permissions (role_id, permission) VALUES (:r, :p)"),
                             {"r": role_id, "p": permission})


def downgrade() -> None:
    """Remove the evaluation permissions from every role."""
    op.execute("DELETE FROM role_permissions WHERE permission IN ('view_evaluation', 'run_evaluation')")
