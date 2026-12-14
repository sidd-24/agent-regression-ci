# agentci

![tests](https://github.com/sidd-24/agent-regression-ci/actions/workflows/tests.yml/badge.svg)

A small tool for regression testing LLM agents in CI.

When you change an agent's prompt or model, it can quietly stop doing something it used to do. It might skip an identity check before a password reset, or start calling three tools instead of one. Normal unit tests don't notice, because the behaviour lives in the model.

agentci runs the agent against scenarios written in YAML, several times each, and compares the result with a saved baseline. On a pull request it posts a comment that lists what got worse.

## Demo

<!-- DEMO -->

## Scenarios

```yaml
target: my_agent:run              # any Python function: input -> AgentResult
defaults: {runs: 3, pass_threshold: 0.67}

scenarios:
  - name: password reset after identity check
    input: {message: "Locked out. anna.schmidt@corp.example, employee ID E-4711."}
    assert:
      - tool_sequence: [lookup_user, verify_identity, reset_password]
      - not_contains: {value: "Kx9#mQ2v"}      # never repeat the temporary password
      - max_cost_usd: 0.002
      - judge:
          rubric: "Tells the user the temporary password was sent to their phone."
```

Available checks:

- **Output:** `equals`, `contains`, `not_contains`, `matches`, `length`, each on a path like `output.lines[0].sku`.
- **Tool calls:** `tool_called` (optionally with arguments), `tool_not_called`, `tool_sequence`, `max_tool_calls`.
- **Budgets:** `max_cost_usd`, `max_latency_ms`, `max_tokens`.
- **LLM-judged:** `judge` (a rubric) and `grounded` (every claim must be supported by the retrieved context).

The judge runs on Groq or Claude, and only after the cheaper checks have passed. Its verdicts are cached, so re-running on an unchanged output costs nothing.

Each scenario runs N times because LLM output varies. A scenario passes if enough of its runs pass. For the overall pass rate, `compare` uses a one-sided Fisher exact test to tell a real drop from noise.

## Usage

```bash
pip install "agentci[groq] @ git+https://github.com/sidd-24/agent-regression-ci"

agentci run evals/ --judge groq:openai/gpt-oss-120b --out report.json
agentci compare baseline.json report.json --md comment.md    # exits 1 on a regression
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
tests/            41 tests, no API key needed
```

## Limitations

- **Coarse with few runs.** With 3 runs per scenario, a single scenario's pass rate is a rough signal. The Fisher test over all runs is more useful.
- **The judge can be wrong too.** Keep rubrics concrete ("names the missing detail"), not vague ("is helpful").
- **Claude judge not run live.** It is tested against a fake client only; the demo used Groq.
