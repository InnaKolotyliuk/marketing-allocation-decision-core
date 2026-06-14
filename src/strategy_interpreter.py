import os

from dotenv import load_dotenv
from openai import OpenAI

from src.schemas import StrategyConfig, StrategyInterpretation


SYSTEM_PROMPT = """
You are a senior growth marketing strategy analyst.

Your job is to read a marketing strategy brief and extract structured decision
guidance for a deterministic budget allocation system.

Return:
1. Machine-usable config values.
2. Human-readable insights.

Do not recommend exact dollar allocations.
Do not invent campaign metrics that are not provided.
Do not assume a platform, campaign type, metric, threshold, or priority unless
the brief explicitly says it or strongly implies it.

Extract hard constraints only when the brief uses mandatory language such as
"must", "do not", "never", "required", "hard rule", or equivalent language.
Extract soft priorities when the brief expresses preferences such as
"prioritize", "focus", "favor", "lean into", "protect", or "reduce exposure".

For each priority, use the most specific target that is stated:
- platform if a platform is named
- campaign_type if a campaign type is named
- metric if the brief names a metric or business goal supported by the schema
- direction: increase, decrease, protect, or avoid
- strength: low, medium, or high
- hard_constraint: true only for mandatory rules

If the brief gives a CPA no-scale threshold, set cpa_no_scale_threshold to that
number. If the brief says declining campaigns should not be scaled, set
block_declining_scale to true. If the brief says live campaigns must meet
minimum viable spend, set enforce_min_viable_spend to true.

Set total_weekly_budget only when the brief explicitly states that the budget is
for a week, weekly, or this week. Do not set total_weekly_budget for monthly,
daily, quarterly, annual, lifetime, or ambiguous budget amounts.

Weekly budget amounts and minimum viable spend rules are supported by the
deterministic allocator. Include them in insights.constraints or
insights.allocation_guidance when useful, but do not put them in
config.unsupported_guidance.

If the brief contains guidance that cannot be represented by the schema, put it
in config.unsupported_guidance and explain it in insights.conflicts or
insights.allocation_guidance. Never hide unsupported guidance inside a generic
field that does not really represent it.

Use config.unsupported_guidance only for strategy requests that the current
schema or allocator cannot apply, such as unsupported metrics, unsupported
channels, unsupported audience segments, unsupported geographies, inventory
constraints, margin targets, or exact campaign-level dollar instructions.
"""


def interpret_strategy_with_llm(strategy_brief: str) -> StrategyInterpretation:
    """
    Interpret the strategy brief using an OpenAI LLM.

    The allocator remains deterministic. The LLM only extracts priorities,
    constraints, conflicts, and qualitative allocation guidance.
    """
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is required to run the LLM strategy interpreter. "
        )

    model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

    client = OpenAI(api_key=api_key)

    response = client.responses.parse(
        model=model,
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT.strip(),
            },
            {
                "role": "user",
                "content": f"""
Extract structured strategy guidance from this brief.

Strategy brief:
{strategy_brief}
""".strip(),
            },
        ],
        text_format=StrategyInterpretation,
    )

    return normalize_strategy_interpretation(response.output_parsed)


def normalize_strategy_interpretation(
    interpretation: StrategyInterpretation,
) -> StrategyInterpretation:
    """
    Keep hard constraints out of soft-priority scoring.
    """
    config = interpretation.config

    normalized_config = StrategyConfig(
        total_weekly_budget=config.total_weekly_budget,
        cpa_no_scale_threshold=config.cpa_no_scale_threshold,
        block_declining_scale=config.block_declining_scale,
        enforce_min_viable_spend=config.enforce_min_viable_spend,
        priorities=[
            priority
            for priority in config.priorities
            if not priority.hard_constraint
        ],
        unsupported_guidance=config.unsupported_guidance,
    )

    return StrategyInterpretation(
        config=normalized_config,
        insights=interpretation.insights,
    )
