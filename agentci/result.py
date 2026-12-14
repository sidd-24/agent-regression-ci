"""What a target returns. Targets may return an AgentResult, a plain dict with the same keys, or a string."""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass
class AgentResult:
    output: Any                                    # final answer: text or JSON-like data
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float | None = None                # measured by the runner when not given
    context: Any = None                            # retrieved documents, for groundedness checks

    def view(self) -> dict:
        """The document that assertion paths are resolved against."""
        return {
            "output": self.output,
            "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in self.tool_calls],
            "usage": {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                      "tokens": self.input_tokens + self.output_tokens, "cost_usd": self.cost_usd},
            "latency_ms": self.latency_ms,
            "context": self.context,
        }


def coerce(value: Any) -> AgentResult:
    if isinstance(value, AgentResult):
        return value
    if isinstance(value, dict) and "output" in value:
        calls = [c if isinstance(c, ToolCall) else ToolCall(c["name"], dict(c.get("arguments") or {}))
                 for c in value.get("tool_calls") or []]
        return AgentResult(output=value["output"], tool_calls=calls,
                           input_tokens=int(value.get("input_tokens", 0)), output_tokens=int(value.get("output_tokens", 0)),
                           cost_usd=float(value.get("cost_usd", 0.0)), latency_ms=value.get("latency_ms"),
                           context=value.get("context"))
    return AgentResult(output=value)


_MISSING = object()


def get_path(document: Any, path: str | None) -> Any:
    """Dotted path with list indices: 'output.proposal.lines[0].sku'. Raises KeyError if absent."""
    if not path:
        return document
    current = document
    for part in path.replace("]", "").replace("[", ".").split("."):
        if part == "":
            continue
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                raise KeyError(path)
        elif isinstance(current, dict):
            current = current.get(part, _MISSING)
            if current is _MISSING:
                raise KeyError(path)
        else:
            raise KeyError(path)
    return current
