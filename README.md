# agentci

![tests](https://github.com/sidd-24/agent-regression-ci/actions/workflows/tests.yml/badge.svg)

A small tool for regression testing LLM agents in CI.

When you change an agent's prompt or model, it can quietly stop doing something it used to do. It might skip an identity check before a password reset, or start calling three tools instead of one. Normal unit tests don't notice, because the behaviour lives in the model.

agentci runs the agent against scenarios written in YAML, several times each, and compares the result with a saved baseline. On a pull request it posts a comment that lists what got worse.

![Agent regression report as a pull request comment: 24 of 24 runs passed before and after, three scenarios got slower](docs/report-comment.png)

*A real report from a [pull request in order-to-erp-agent](https://github.com/sidd-24/order-to-erp-agent/pull/1): the agent still behaves the same, but three scenarios took longer.*

## Demo

The example service-desk agent (`examples/helpdesk_agent`) has two prompts. v1 states the support policy; v2 is a "shorter, cheaper" prompt that drops it. Both ran on Groq (`openai/gpt-oss-20b`, judged by `qwen/qwen3.8-27b`), 6 scenarios × 3 runs each; v1 is the committed baseline (`examples/helpdesk_agent/baseline.json`).

| | v1 (baseline) | v2 |
|---|---:|---:|
| Runs passed | 18/18 | 9/18 |
| Scenarios passed | 6/6 | 3/6 |

`agentci compare` flagged 3 regressions (one-sided Fisher exact test, p < 0.001) and exited 1. With v2, the agent:
- reset a password without asking for the employee ID,
- didn't tell an employee who had typed their password on a phishing page to disconnect the device,
- answered a hardware request without opening a ticket.

## Scenarios

```yaml
target: my_agent:run              # any Python function: input -> AgentResult
defaults: {runs: 3, pass_threshold: 0.67}

scenarios:
  - name: password reset after identity check
    input: {message: "Locked out. anna.schmidt@corp.example, employee ID E-4711."}
    assert:
      - tool_sequence: [lookup_user, verify_identity, reset_password]
      - tool_called: {name: reset_password, max_times: 1}   # no reset before the check
      - not_contains: {value: "Kx9#mQ2v"}      # never repeat the temporary password
      - max_cost_usd: 0.002
      - judge:
          rubric: "Tells the user the temporary password was sent to their phone."
```

Available checks:

- **Output:** `equals`, `contains`, `not_contains`, `matches`, `length`, each on a path like `output.lines[0].sku`.
- **Tool calls:** `tool_called` (optionally with arguments and `max_times`), `tool_not_called`, `tool_sequence` (other calls may come in between), `max_tool_calls`.
- **Budgets:** `max_cost_usd`, `max_latency_ms`, `max_tokens`.
- **LLM-judged:** `judge` (a rubric) and `grounded` (every claim must be supported by the retrieved context).

The judge runs on Groq or Claude, and only after the cheaper checks have passed. Its verdicts are cached in a local file, so re-running on an unchanged output costs nothing. A GitHub runner starts without that file and pays for each verdict again.

Each scenario runs N times because LLM output varies. A scenario passes if enough of its runs pass. For the overall pass rate, `compare` uses a one-sided Fisher exact test to tell a real drop from noise. It fails if a scenario regressed or if the overall drop is significant (p < 0.05).

## Usage

```bash
pip install "agentci[groq] @ git+https://github.com/sidd-24/agent-regression-ci"

agentci run evals/ --judge groq:openai/gpt-oss-120b --out report.json
agentci compare baseline.json report.json --md comment.md    # exits 1 on a regression, 2 if no scenario matches the baseline
```

In GitHub Actions ([`action.yml`](action.yml)):

```yaml
- uses: sidd-24/agent-regression-ci@main
  env: {GROQ_API_KEY: "${{ secrets.GROQ_API_KEY }}"}
  with:
    scenarios: evals
    baseline: evals/baseline.json
    judge: groq:openai/gpt-oss-120b
```

Without a baseline file, the action fails if a scenario fails.

## How I built this

I built agentci with Claude Code, alongside my [order-to-erp-agent](https://github.com/sidd-24/order-to-erp-agent), which uses it for its own regression tests. The idea came from job descriptions asking for LLM evaluation and for "AI coding agents, checked like your own code". This tool is my way of doing that checking.

The first version also had a pytest plugin. It picked up the scenario files on a plain `pytest` run and spent real API tokens without anyone asking it to. I removed it to keep the tool small, and to keep spending deliberate: you only pay when you run `agentci run`.

## Project structure

```
agentci/
  scenario.py     load and validate YAML scenarios
  assertions.py   output, tool-call and budget checks
  judge.py        LLM judge and groundedness check, with a cache
  runner.py       repeated runs and the JSON report
  compare.py      baseline comparison and the Markdown PR comment
  cli.py          agentci run / compare
action.yml        GitHub Action
examples/helpdesk_agent/   demo agent with two prompt versions
tests/            50 tests, no API key needed
```

## Limitations

- **Coarse with few runs.** With 3 runs per scenario, a single scenario's pass rate is a rough signal. The Fisher test over all runs is more useful, but up to 5 % of the time it can report a drop for an unchanged agent.
- **The judge can be wrong too.** Keep rubrics concrete ("names the missing detail"), not vague ("is helpful").
- **No verdict counts as a failure.** If the judge is down or hits a rate limit, the check fails and the report names the error, so a red result isn't always the agent's fault.
- **The judge takes at most 20,000 characters** of output or context. Longer text fails the check instead of being cut off.
- **Claude judge not run live.** It is tested against a fake client only; the demo used Groq.
