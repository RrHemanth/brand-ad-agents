import contextvars
import json
import time
from pathlib import Path

import yaml

PRICES = yaml.safe_load((Path(__file__).parent / "prices.yaml").read_text())
_current_node = contextvars.ContextVar("node", default="(outside graph)")


class Tracer:
    def __init__(self):
        self.events: list[dict] = []

    def node(self, name: str, fn):
        """Wrap a LangGraph node: time it, and tag API calls made inside it with its name."""
        def wrapped(state):
            token = _current_node.set(name)
            start = time.perf_counter()
            try:
                return fn(state)
            finally:
                self.events.append({"type": "node", "node": name, "seconds": round(time.perf_counter() - start, 3)})
                _current_node.reset(token)
        return wrapped

    def record_call(self, model: str, usage, seconds: float) -> None:
        self.events.append({"type": "llm", "node": _current_node.get(), "model": model,
                            "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                            "seconds": round(seconds, 3)})

    @staticmethod
    def cost(e: dict) -> float:
        p = PRICES.get(e["model"]) or {}
        return e["input_tokens"] / 1e6 * p.get("input", 0) + e["output_tokens"] / 1e6 * p.get("output", 0)

    def summary(self) -> dict:
        rows: dict[str, dict] = {}
        for e in self.events:
            r = rows.setdefault(e["node"], {"runs": 0, "seconds": 0.0, "calls": 0, "tokens_in": 0,
                                            "tokens_out": 0, "cost": 0.0})
            if e["type"] == "node":
                r["runs"] += 1
                r["seconds"] += e["seconds"]
            else:
                r["calls"] += 1
                r["tokens_in"] += e["input_tokens"]
                r["tokens_out"] += e["output_tokens"]
                r["cost"] += self.cost(e)
        return rows

    def print_summary(self) -> None:
        rows = self.summary()
        print(f"\n{'node':<11}{'runs':>5}{'seconds':>9}{'calls':>7}{'tokens in':>11}{'tokens out':>12}{'cost $':>10}")
        for node, r in rows.items():
            print(f"{node:<11}{r['runs']:>5}{r['seconds']:>9.1f}{r['calls']:>7}{r['tokens_in']:>11,}"
                  f"{r['tokens_out']:>12,}{r['cost']:>10.4f}")
        total = {k: sum(r[k] for r in rows.values()) for k in ("seconds", "calls", "tokens_in", "tokens_out", "cost")}
        print(f"{'TOTAL':<11}{'':>5}{total['seconds']:>9.1f}{total['calls']:>7}{total['tokens_in']:>11,}"
              f"{total['tokens_out']:>12,}{total['cost']:>10.4f}")
        if not any(PRICES.get(e["model"], {}).get("input") for e in self.events if e["type"] == "llm"):
            print("(costs are 0: fill in src/brandads/prices.yaml)")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"events": self.events, "summary": self.summary()}, indent=2))


class _TracedMessages:
    def __init__(self, messages, tracer: Tracer):
        self._messages, self._tracer = messages, tracer

    def create(self, **kwargs):
        start = time.perf_counter()
        msg = self._messages.create(**kwargs)
        self._tracer.record_call(kwargs.get("model", "?"), msg.usage, time.perf_counter() - start)
        return msg


class TracedClient:
    """Drop-in replacement for anthropic.Anthropic that records every messages.create call."""

    def __init__(self, client, tracer: Tracer):
        self._client = client
        self.messages = _TracedMessages(client.messages, tracer)

    def __getattr__(self, name):
        return getattr(self._client, name)