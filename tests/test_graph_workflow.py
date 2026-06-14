from src.graph import apply_strategy_budget_node
from src.schemas import (
    Campaign,
    CampaignInput,
    StrategyConfig,
    StrategyInsights,
    StrategyInterpretation,
)


def test_apply_strategy_budget_node_overrides_total_weekly_budget() -> None:
    campaign_input = CampaignInput(
        total_weekly_budget=85000,
        campaigns=[
            Campaign(
                campaign_id="campaign_1",
                platform="Meta",
                current_weekly_spend=10000,
                roas=3.0,
                **{"4_week_roas_trend": "flat"},
                audience_saturation_signal=0.4,
                platform_level_budget_cap=100000,
                min_viable_spend=5000,
            )
        ],
    )
    strategy_interpretation = StrategyInterpretation(
        config=StrategyConfig(total_weekly_budget=95000),
        insights=StrategyInsights(
            priorities=[],
            constraints=[],
            conflicts=[],
            allocation_guidance=[],
        ),
    )

    update = apply_strategy_budget_node(
        {
            "campaign_input": campaign_input,
            "strategy_interpretation": strategy_interpretation,
        }
    )

    assert update["budget_override_applied"] is True
    assert update["campaign_input"].total_weekly_budget == 95000
    assert campaign_input.total_weekly_budget == 85000


def test_apply_strategy_budget_node_keeps_input_budget_when_no_safe_override() -> None:
    campaign_input = CampaignInput(total_weekly_budget=85000, campaigns=[])
    strategy_interpretation = StrategyInterpretation(
        config=StrategyConfig(total_weekly_budget=None),
        insights=StrategyInsights(
            priorities=[],
            constraints=[],
            conflicts=[],
            allocation_guidance=[],
        ),
    )

    update = apply_strategy_budget_node(
        {
            "campaign_input": campaign_input,
            "strategy_interpretation": strategy_interpretation,
        }
    )

    assert update == {"budget_override_applied": False}
