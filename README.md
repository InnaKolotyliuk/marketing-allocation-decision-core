# Delve Deeper Budget Allocator

AI-assisted marketing budget allocation system.

The project combines:

- deterministic allocation rules for budget, min-spend, no-scale, platform concentration, and validation
- an LLM strategy interpreter that turns a natural-language strategy brief into a bounded `StrategyConfig`
- a LangGraph workflow
- an evaluation harness against the provided historical cases

The design principle is: **the LLM interprets strategy; deterministic code controls money spent.**

## How To Review This Project


1. Read this README for the architecture and design trade-offs.
2. Run the full workflow:

```bash
uv run python main.py
```

3. Inspect the generated recommendation:

```text
outputs/allocation_plan.json
```

4. Debug the graph and allocator step by step:

```bash
uv run python -m src.debug_workflow --trace-allocator
```

5. Run the historical eval and safety tests:

```bash
uv run pytest
```

## Architecture

The full workflow is:

```text
campaigns.json + strategy_brief.txt
  -> interpret_strategy
  -> apply_strategy_budget
  -> score_campaigns
  -> allocate_budget
  -> validate_allocation
  -> build_final_output
```

Key files:

- `src/strategy_interpreter.py`: calls the OpenAI API and extracts structured strategy guidance.
- `src/graph.py`: LangGraph workflow nodes and edges.
- `src/allocator.py`: deterministic allocation engine.
- `src/scoring.py`: campaign scoring, classification, and base action rules.
- `src/rules.py`: shared business constraints and validation helpers.
- `src/evaluator.py`: historical-case evaluation harness.
- `src/debug_workflow.py`: step-by-step graph and allocator trace for demos/debugging.

## Safety Model

The strategy brief can influence allocation through structured fields only.

Supported LLM-derived controls include:

- CPA no-scale threshold
- declining-trend no-scale rule
- min viable spend enforcement
- soft strategic priorities
- explicit weekly budget override

Budget override has an extra deterministic guardrail. A budget from the brief is only used when the text explicitly states that the amount is weekly, such as:

```text
We have exactly $95,000 to deploy this week.
```

Monthly, daily, quarterly, annual, lifetime, or ambiguous budget language is ignored so a non-weekly budget is not accidentally poured into one weekly allocation.

## Setup

Install dependencies:

```bash
uv sync
```

Create a local `.env` file for the full LLM workflow:

```bash
cp .env.example .env
```

Then fill in:

```text
OPENAI_API_KEY=...
```

Optional:

```bash
OPENAI_MODEL=gpt-5.4-mini
```

`.env` is ignored by git.

## Run The Full Workflow

```bash
uv run python main.py
```

Equivalent:

```bash
uv run python -m src.main
```

This reads:

- `data/campaigns.json`
- `data/strategy_brief.txt`

And writes:

- `outputs/allocation_plan.json`
- `outputs/eval_results.json`

## Debug The Graph

Run the current input through the full LLM + graph workflow:

```bash
uv run python -m src.debug_workflow --trace-allocator
```

Run an editable custom input from the top of `src/debug_workflow.py`:

```bash
uv run python -m src.debug_workflow --custom --trace-allocator
```

Run a provided historical eval case through the graph:

```bash
uv run python -m src.debug_workflow --historical-case case_3_platform_concentration --trace-allocator
```

The debug output shows every graph node plus allocator stages:

```text
draft_spends
constrained_spends
rebalanced_spends
final_spends_after_platform_cap
```

## Run Evaluation

Historical eval cases are stored in:

```text
data/historical_eval_cases.json
```

Run tests:

```bash
uv run pytest
```

The focused tests verify:

- historical allocation/action/risk behavior
- weekly budget extraction safety
- graph budget override behavior

Run lint:

```bash
uv run ruff check .
```

## Current Historical Eval Performance

The historical eval harness reports:

- allocation accuracy: `1.0`
- action accuracy: `1.0`
- risk flag recall: `1.0`
- all total budgets valid: `true`

## Design Trade-Offs

Platform concentration is the main intentional trade-off.

The prompt allows a system to present a concentrated primary recommendation plus a diversified alternative when concentration risk is high. This implementation treats the 55% single-platform limit as a primary business constraint when budget can be moved safely. That choice is driven by the provided historical platform-concentration case, where the expected output enforces the 55% cap in the primary allocation.

If the business wanted concentration to remain acceptable when the data strongly supports it, this could be made configurable:

- hard cap mode: enforce the 55% platform limit in the primary allocation
- advisory mode: allow concentration, flag the risk, and provide a diversified alternative

The current code favors hard cap mode because it better matches the historical evaluation cases and the risk-management principle.

Another trade-off is explainability versus simplicity. The graph exposes scoring, budget override, allocation, and validation as separate steps even though some scoring is recomputed inside the allocator. This makes the workflow easier to inspect during review and debugging.
