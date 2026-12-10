"""USD cost of token usage and billed units, from config/pricing.yaml."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock

import yaml

from config import PROJECT_ROOT

PRICING_FILE = PROJECT_ROOT / "config" / "pricing.yaml"


class UnknownPrice(KeyError):
    pass


@dataclass(frozen=True)
class Pricing:
    models: dict[str, dict[str, float]]
    units: dict[str, float]

    def model_price(self, model: str) -> dict[str, float]:
        """Price per 1M tokens; `gpt-4.1-mini-2025-04-14` matches `gpt-4.1-mini`, not `gpt-4.1`."""
        name = model.lower().split("/")[-1]
        matches = [key for key in self.models if name == key or name.startswith(key + "-")]
        if not matches:
            raise UnknownPrice(f"No price for model {model!r}: add it to {PRICING_FILE.name}")
        return self.models[max(matches, key=len)]

    def tokens_cost(self, model: str, input_tokens: int, output_tokens: int = 0) -> float:
        price = self.model_price(model)
        return (input_tokens * price["input"] + output_tokens * price.get("output", 0)) / 1_000_000

    def unit_cost(self, unit: str, count: int = 1) -> float:
        if unit not in self.units:
            raise UnknownPrice(f"No price for unit {unit!r}: add it to {PRICING_FILE.name}")
        return self.units[unit] * count


def load_pricing(path: Path = PRICING_FILE) -> Pricing:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Pricing(models=data.get("models") or {}, units=data.get("units") or {})


@lru_cache(maxsize=1)
def get_pricing() -> Pricing:
    return load_pricing()


@dataclass
class Usage:
    """Tokens per model and billed units, accumulated thread-safely. `free` models cost nothing."""

    tokens: dict[str, dict[str, int]] = field(default_factory=dict)  # model -> {input, output, calls}
    units: dict[str, int] = field(default_factory=dict)
    free_models: set[str] = field(default_factory=set)
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    def add_tokens(self, model: str, input_tokens: int, output_tokens: int, free: bool = False) -> None:
        with self._lock:
            entry = self.tokens.setdefault(model, {"input": 0, "output": 0, "calls": 0})
            entry["input"] += int(input_tokens or 0)
            entry["output"] += int(output_tokens or 0)
            entry["calls"] += 1
            if free:
                self.free_models.add(model)

    def add_unit(self, unit: str, count: int = 1) -> None:
        with self._lock:
            self.units[unit] = self.units.get(unit, 0) + count

    def merge(self, other: "Usage") -> None:
        for model, entry in other.tokens.items():
            with self._lock:
                mine = self.tokens.setdefault(model, {"input": 0, "output": 0, "calls": 0})
                for key in mine:
                    mine[key] += entry.get(key, 0)
                if model in other.free_models:
                    self.free_models.add(model)
        for unit, count in other.units.items():
            self.add_unit(unit, count)

    def cost(self, pricing: Pricing | None = None) -> float:
        pricing = pricing or get_pricing()
        total = sum(pricing.tokens_cost(model, e["input"], e["output"])
                    for model, e in self.tokens.items() if model not in self.free_models)
        return total + sum(pricing.unit_cost(unit, n) for unit, n in self.units.items())

    def to_dict(self) -> dict:
        return {"tokens": self.tokens, "units": self.units, "free_models": sorted(self.free_models)}

    @classmethod
    def from_dict(cls, data: dict | None) -> "Usage":
        data = data or {}
        return cls(tokens={k: dict(v) for k, v in (data.get("tokens") or {}).items()},
                   units=dict(data.get("units") or {}), free_models=set(data.get("free_models") or []))
