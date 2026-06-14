from src.schemas import (
    StrategyConfig,
    StrategyInsights,
    StrategyInterpretation,
    StrategyPriority,
)
from src.strategy_interpreter import normalize_strategy_interpretation


def test_normalization_preserves_llm_extracted_weekly_budget() -> None:
    interpretation = StrategyInterpretation(
        config=StrategyConfig(total_weekly_budget=95000),
        insights=StrategyInsights(
            priorities=[],
            constraints=["Weekly budget is explicitly $95,000."],
            conflicts=[],
            allocation_guidance=[],
        ),
    )

    normalized = normalize_strategy_interpretation(interpretation)

    assert normalized.config.total_weekly_budget == 95000


def test_normalization_removes_hard_constraints_from_soft_priorities() -> None:
    soft_priority = StrategyPriority(
        platform="TikTok",
        campaign_type="prospecting",
        metric=None,
        direction="increase",
        strength="high",
        hard_constraint=False,
        reason="TikTok prospecting is strategically important.",
    )
    hard_priority = StrategyPriority(
        platform=None,
        campaign_type=None,
        metric="cpa",
        direction="avoid",
        strength="high",
        hard_constraint=True,
        reason="Do not scale campaigns above the CPA threshold.",
    )
    interpretation = StrategyInterpretation(
        config=StrategyConfig(priorities=[soft_priority, hard_priority]),
        insights=StrategyInsights(
            priorities=[],
            constraints=[],
            conflicts=[],
            allocation_guidance=[],
        ),
    )

    normalized = normalize_strategy_interpretation(interpretation)

    assert normalized.config.priorities == [soft_priority]
