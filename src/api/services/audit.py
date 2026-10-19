from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import AuditLog


def audit(db: AsyncSession, action: str, *, actor_id: int | None = None, target: str = "",
          details: dict | None = None, ip: str = "") -> None:
    """Record an audit event in the current transaction (the caller commits)."""
    db.add(AuditLog(user_id=actor_id, action=action, target=target[:255], details=details or {}, ip=ip[:64]))
