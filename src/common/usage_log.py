"""Record what each billable action cost (usage_events), and summarise spending for the Usage & cost page.

kind: "chat" (one row per chat turn), "eval" (answering an evaluation question), "eval_judge" (the paid
judge calls of one evaluation session), "ingest". Free judge calls are stored with zero cost.
Recording never breaks the action it measures: failures are logged and ignored.
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.engine import Engine

from src.common.logger import get_logger
from src.common.pricing import Pricing, UnknownPrice, Usage, get_pricing

log = get_logger(__name__)


def usage_cost(usage: Usage, pricing: Pricing | None = None) -> float:
    try:
        return usage.cost(pricing or get_pricing())
    except UnknownPrice as exc:  # a model missing from pricing.yaml must not lose the record
        log.warning("Usage recorded without a cost: %s", exc)
        return 0.0


class UsageLog:
    def __init__(self, engine: Engine | None = None, pricing: Pricing | None = None):
        self._engine = engine
        self.pricing = pricing

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            from src.db.engine import get_engine

            self._engine = get_engine()
        return self._engine

    def record(self, kind: str, usage: Usage, *, user_id: int | None = None, thread_id: str | None = None) -> float:
        """Store one event; returns its cost in USD (0.0 when nothing could be stored)."""
        if not usage.tokens and not usage.units:
            return 0.0
        from src.db.engine import session_scope
        from src.db.models import UsageEvent

        cost = usage_cost(usage, self.pricing)
        try:
            with session_scope(self.engine) as session:
                session.add(UsageEvent(kind=kind, user_id=user_id, thread_id=thread_id, usage=usage.to_dict(),
                                       cost_usd=round(cost, 8)))
        except Exception as exc:  # noqa: BLE001 - never fail a chat turn because accounting failed
            log.warning("Could not record %s usage: %s", kind, exc)
        return cost

    def summary(self, days: int = 30, include_users: bool = False) -> dict:
        """Spending over the last `days`: totals, per day and kind, per model, and (optionally) per user."""
        from src.db.engine import session_scope
        from src.db.models import UsageEvent, User

        since = datetime.now(timezone.utc) - timedelta(days=days)
        per_day: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        per_model: dict[str, dict[str, float]] = defaultdict(lambda: {"input": 0, "output": 0, "cost_usd": 0.0})
        per_kind: dict[str, dict[str, float]] = defaultdict(lambda: {"events": 0, "cost_usd": 0.0})
        per_user: dict[str, float] = defaultdict(float)
        pricing = self.pricing or get_pricing()
        with session_scope(self.engine) as session:
            rows = session.execute(
                select(UsageEvent, User.username).outerjoin(User, User.id == UsageEvent.user_id)
                .where(UsageEvent.created_at >= since)).all()
            for event, username in rows:
                created = event.created_at if event.created_at.tzinfo else event.created_at.replace(tzinfo=timezone.utc)
                per_day[created.date().isoformat()][event.kind] += event.cost_usd
                per_kind[event.kind]["events"] += 1
                per_kind[event.kind]["cost_usd"] += event.cost_usd
                if include_users and event.user_id is not None:
                    per_user[username or f"user {event.user_id}"] += event.cost_usd
                usage = Usage.from_dict(event.usage)
                for model, tokens in usage.tokens.items():
                    entry = per_model[model]
                    entry["input"] += tokens.get("input", 0)
                    entry["output"] += tokens.get("output", 0)
                    if model not in usage.free_models:
                        try:
                            entry["cost_usd"] += pricing.tokens_cost(model, tokens.get("input", 0),
                                                                     tokens.get("output", 0))
                        except UnknownPrice:
                            pass

        total = sum(k["cost_usd"] for k in per_kind.values())
        chat = per_kind.get("chat", {"events": 0, "cost_usd": 0.0})
        result = {
            "days": days,
            "total_usd": round(total, 6),
            "projected_month_usd": round(total / days * 30, 4) if days else None,
            "chat_turns": int(chat["events"]),
            "cost_per_chat_turn_usd": round(chat["cost_usd"] / chat["events"], 6) if chat["events"] else None,
            "by_kind": {k: {"events": int(v["events"]), "cost_usd": round(v["cost_usd"], 6)}
                        for k, v in sorted(per_kind.items())},
            "by_day": [{"day": day, **{k: round(v, 6) for k, v in kinds.items()}}
                       for day, kinds in sorted(per_day.items())],
            "by_model": {m: {"input_tokens": int(v["input"]), "output_tokens": int(v["output"]),
                             "cost_usd": round(v["cost_usd"], 6)}
                         for m, v in sorted(per_model.items(), key=lambda kv: -kv[1]["cost_usd"])},
        }
        if include_users:
            result["by_user"] = {u: round(c, 6) for u, c in sorted(per_user.items(), key=lambda kv: -kv[1])}
        return result
