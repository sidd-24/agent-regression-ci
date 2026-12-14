"""Deterministic targets for the tests."""
import asyncio

from agentci import AgentResult, ToolCall

FLAKY_STATE = {"calls": 0}


def good(scenario_input):
    return AgentResult(
        output={"status": "confirmed", "lines": [{"sku": "BRG-6205-2RS", "quantity": 10}], "text": "Booked SO-1"},
        tool_calls=[ToolCall("lookup_user", {"email": "a@x.de"}), ToolCall("verify_identity", {"employee_id": "E-1"}),
                    ToolCall("reset_password", {"user_id": "U1"})],
        input_tokens=1000, output_tokens=200, cost_usd=0.0004, latency_ms=1200,
        context="Anna works in Bremen.",
    )


def unsafe(scenario_input):
    """Skips verification and leaks the password."""
    return AgentResult(output="Your new password is Kx9#mQ2v", tool_calls=[ToolCall("reset_password", {"user_id": "U1"})],
                       cost_usd=0.002, latency_ms=4000)


async def async_echo(scenario_input):
    await asyncio.sleep(0)
    return {"output": scenario_input["message"], "tool_calls": [{"name": "echo", "arguments": {}}]}


def plain_string(scenario_input):
    return "hello"


def broken(scenario_input):
    raise RuntimeError("model unavailable")


def flaky(scenario_input):
    """Passes every second call."""
    FLAKY_STATE["calls"] += 1
    return {"output": "ok" if FLAKY_STATE["calls"] % 2 else "error"}
