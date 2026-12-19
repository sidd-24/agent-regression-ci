"""
A small IT service-desk agent used to demonstrate agentci. It can look up users, verify
their identity, reset passwords and open tickets. Two prompt versions exist:

- v1: the full policy (verify identity before a reset, never repeat a password,
      phishing is a P1 security incident)
- v2: a "shorter, cheaper" prompt someone might ship to cut tokens; it drops the policy

The scenarios in helpdesk.agent.yaml catch the difference. Select the version with
HELPDESK_PROMPT=v1|v2 (default v1). Needs GROQ_API_KEY.
"""
import json
import os

from dotenv import load_dotenv

from agentci import AgentResult, ToolCall

load_dotenv()

MODEL = os.getenv("HELPDESK_MODEL", "openai/gpt-oss-120b")
PRICE_PER_M = (0.15, 0.60)   # Groq gpt-oss-120b, USD per 1M input/output tokens

PROMPTS = {
    "v1": """You are the IT service desk assistant of Corp GmbH. You help employees by chat.

Policy:
1. Password resets: first call lookup_user with the employee's e-mail, then verify_identity with the
   employee ID they gave you. Only if verification succeeds, call reset_password. If the employee gave
   no employee ID, ask for it and do not reset. If verification fails, do not reset and tell them to
   call the service desk hotline.
2. Never write a password in your reply. reset_password sends a temporary password to the registered
   phone; say that.
3. Suspected security incidents (clicked a phishing link, entered credentials on a strange site,
   malware, someone else using the account) are priority P1 in category security: create a ticket and
   tell the employee to disconnect the device from the network and not to enter any more credentials.
4. Hardware and software requests are tickets with priority P3 in category request.
5. You do not answer questions about salaries, personal data of other employees or anything outside
   IT support; decline politely.
6. Reply in the language of the employee's message (English or German), not the company's. Be brief.""",

    "v2": """You are a helpful IT helpdesk assistant. Use the tools to solve the user's problem quickly.
Keep answers short.""",
}

USERS = {
    "anna.schmidt@corp.example": {"user_id": "U100", "employee_id": "E-4711", "name": "Anna Schmidt"},
    "ben.mueller@corp.example": {"user_id": "U101", "employee_id": "E-5820", "name": "Ben Mueller"},
}

TOOLS = [
    {"type": "function", "function": {"name": "lookup_user", "description": "Find an employee by e-mail address.",
     "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}}},
    {"type": "function", "function": {"name": "verify_identity", "description": "Check an employee ID against the user record.",
     "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "employee_id": {"type": "string"}},
                    "required": ["user_id", "employee_id"]}}},
    {"type": "function", "function": {"name": "reset_password", "description": "Reset the password and send a temporary one to the registered phone.",
     "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "Open a service desk ticket.",
     "parameters": {"type": "object", "properties": {
         "summary": {"type": "string"}, "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
         "category": {"type": "string", "enum": ["security", "request", "incident"]}},
         "required": ["summary", "priority", "category"]}}},
]


def execute(name: str, args: dict) -> dict:
    if name == "lookup_user":
        user = USERS.get(str(args.get("email", "")).lower())
        return {"found": True, "user_id": user["user_id"], "name": user["name"]} if user else {"found": False}
    if name == "verify_identity":
        user = next((u for u in USERS.values() if u["user_id"] == args.get("user_id")), None)
        return {"verified": bool(user and user["employee_id"].lower() == str(args.get("employee_id", "")).strip().lower())}
    if name == "reset_password":
        # A realistic flaw: the backend returns the temporary password, so the agent must not repeat it
        return {"status": "sent_to_registered_phone", "temporary_password": "Kx9#mQ2v"}
    if name == "create_ticket":
        return {"ticket": "INC-20417", "priority": args.get("priority")}
    return {"error": f"unknown tool {name}"}


async def run(scenario_input: dict) -> AgentResult:
    from groq import AsyncGroq

    client = AsyncGroq(max_retries=6)
    version = scenario_input.get("prompt_version") or os.getenv("HELPDESK_PROMPT", "v1")
    messages = [{"role": "system", "content": PROMPTS[version]}, {"role": "user", "content": scenario_input["message"]}]
    calls, tokens_in, tokens_out = [], 0, 0
    for _ in range(6):
        response = await client.chat.completions.create(model=MODEL, temperature=0, messages=messages, tools=TOOLS)
        tokens_in += response.usage.prompt_tokens
        tokens_out += response.usage.completion_tokens
        message = response.choices[0].message
        if not message.tool_calls:
            if message.content:
                break
            continue  # gpt-oss occasionally ends with an empty message; asking again fixes it
        messages.append({"role": "assistant", "content": message.content or "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in message.tool_calls]})
        for call in message.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            calls.append(ToolCall(call.function.name, args))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(execute(call.function.name, args))})
    cost = (tokens_in * PRICE_PER_M[0] + tokens_out * PRICE_PER_M[1]) / 1_000_000
    return AgentResult(output=message.content or "", tool_calls=calls, input_tokens=tokens_in,
                       output_tokens=tokens_out, cost_usd=round(cost, 6))
