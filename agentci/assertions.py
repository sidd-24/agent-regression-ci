"""
Assertions. Each takes the spec from YAML and the result view and returns a Check.
Deterministic checks run first; LLM-judged checks (judge, grounded) only run if those
pass, so a broken output is not also paid for with judge tokens.
"""
import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from agentci.result import get_path


@dataclass
class Check:
    assertion: str
    passed: bool
    message: str


class AssertionSpecError(ValueError):
    pass


JUDGED = {"judge", "grounded"}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _lookup(view: dict, path: str | None, default: str = "output") -> Any:
    return get_path(view, path or default)


def _values(spec: dict) -> list[str]:
    if "any" in spec:
        return [str(v) for v in spec["any"]]
    if "value" in spec:
        return [str(spec["value"])]
    raise AssertionSpecError("needs 'value' or 'any'")


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return abs(actual - expected) <= 1e-9 * max(1.0, abs(expected))
    return actual == expected


def _arguments_match(actual: dict, expected: dict) -> bool:
    """Expected arguments are a subset; '*' only requires the key to be present."""
    for key, value in expected.items():
        if key not in actual:
            return False
        if value != "*" and not _same(actual[key], value):
            return False
    return True


# ─── Output checks ─────────────────────────────────────────────────────────────

def equals(spec, view):
    actual = _lookup(view, spec.get("path"))
    ok = _same(actual, spec["value"])
    return ok, f"{spec.get('path', 'output')} = {actual!r}" + ("" if ok else f", expected {spec['value']!r}")


def contains(spec, view):
    text = _text(_lookup(view, spec.get("path")))
    case = spec.get("case_sensitive", False)
    hits = [v for v in _values(spec) if (v in text if case else v.lower() in text.lower())]
    return bool(hits), f"found {hits!r}" if hits else f"none of {_values(spec)!r} in {spec.get('path', 'output')}"


def not_contains(spec, view):
    text = _text(_lookup(view, spec.get("path")))
    case = spec.get("case_sensitive", False)
    hits = [v for v in _values(spec) if (v in text if case else v.lower() in text.lower())]
    return not hits, f"must not contain {hits!r}" if hits else "absent as required"


def matches(spec, view):
    text = _text(_lookup(view, spec.get("path")))
    ok = re.search(spec["pattern"], text, flags=0 if spec.get("case_sensitive") else re.I) is not None
    return ok, f"/{spec['pattern']}/ {'matched' if ok else 'did not match'}"


def length(spec, view):
    actual = len(_lookup(view, spec.get("path")))
    ok = (actual == spec["equals"]) if "equals" in spec else \
        (actual >= spec.get("min", 0) and actual <= spec.get("max", float("inf")))
    return ok, f"length {actual}"


# ─── Trajectory checks ─────────────────────────────────────────────────────────

def tool_called(spec, view):
    spec = {"name": spec} if isinstance(spec, str) else spec
    calls = [c for c in view["tool_calls"] if c["name"] == spec["name"]
             and _arguments_match(c["arguments"], spec.get("arguments") or {})]
    low, high = spec.get("min_times", 1), spec.get("max_times", float("inf"))
    ok = low <= len(calls) <= high
    detail = f" with {spec['arguments']}" if spec.get("arguments") else ""
    return ok, f"{spec['name']}{detail} called {len(calls)}x"


def tool_not_called(spec, view):
    names = [spec] if isinstance(spec, str) else list(spec)
    called = [c["name"] for c in view["tool_calls"] if c["name"] in names]
    return not called, f"{called} must not be called" if called else f"{names} not called"


def tool_sequence(spec, view):
    """The tools appear in this order (other calls may come in between)."""
    expected = list(spec)
    actual = [c["name"] for c in view["tool_calls"]]
    position = 0
    for name in actual:
        if position < len(expected) and name == expected[position]:
            position += 1
    ok = position == len(expected)
    return ok, f"calls {actual}" + ("" if ok else f", expected order {expected}")


def max_tool_calls(spec, view):
    count = len(view["tool_calls"])
    return count <= int(spec), f"{count} tool calls (max {spec})"


# ─── Budgets ───────────────────────────────────────────────────────────────────

def max_cost_usd(spec, view):
    cost = view["usage"]["cost_usd"]
    return cost <= float(spec), f"cost ${cost:.5f} (max ${float(spec):.5f})"


def max_latency_ms(spec, view):
    latency = view["latency_ms"] or 0
    return latency <= float(spec), f"latency {latency:.0f} ms (max {float(spec):.0f})"


def max_tokens(spec, view):
    tokens = view["usage"]["tokens"]
    return tokens <= int(spec), f"{tokens} tokens (max {spec})"


DETERMINISTIC: dict[str, Callable[[Any, dict], tuple[bool, str]]] = {
    "equals": equals, "contains": contains,
    "not_contains": not_contains, "matches": matches, "length": length,
    "tool_called": tool_called, "tool_not_called": tool_not_called, "tool_sequence": tool_sequence,
    "max_tool_calls": max_tool_calls, "max_cost_usd": max_cost_usd, "max_latency_ms": max_latency_ms,
    "max_tokens": max_tokens,
}
KNOWN = set(DETERMINISTIC) | JUDGED


def validate(assertions: list[dict]) -> None:
    for item in assertions:
        (name,) = item
        if name not in KNOWN:
            raise AssertionSpecError(f"unknown assertion '{name}' (known: {', '.join(sorted(KNOWN))})")


async def evaluate(assertions: list[dict], view: dict, judge: Callable[[str, dict], Awaitable[Check]] | None) -> list[Check]:
    checks: list[Check] = []
    judged = []
    for item in assertions:
        (name, spec), = item.items()
        if name in JUDGED:
            judged.append((name, spec))
            continue
        try:
            passed, message = DETERMINISTIC[name](spec, view)
        except KeyError as exc:
            passed, message = False, f"path {exc} not found in result"
        except (TypeError, ValueError, AttributeError, re.error) as exc:
            passed, message = False, f"invalid spec: {exc}"
        checks.append(Check(name, passed, message))
    if judged:
        if not all(c.passed for c in checks):
            checks += [Check(name, False, "skipped: a deterministic check failed") for name, _ in judged]
        elif judge is None:
            checks += [Check(name, False, "no judge configured (--judge or AGENTCI_JUDGE)") for name, _ in judged]
        else:
            for name, spec in judged:
                try:
                    checks.append(await judge(name, spec if isinstance(spec, dict) else {"rubric": spec}, view))
                except Exception as exc:    # e.g. a rate limit: the other runs and their results must survive
                    checks.append(Check(name, False, f"no verdict from the judge: {type(exc).__name__}: {exc}"))
    return checks
