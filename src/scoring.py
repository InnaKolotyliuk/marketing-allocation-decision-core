from typing import Literal

from src.rules import (
    can_scale,
    has_cpa_no_scale_risk,
    has_declining_no_scale_risk,
    has_high_saturation,
)
from src.schemas import Action, Campaign, StrategyConfig, StrategyPriority


BusinessBucket = Literal[
    "efficient_but_risky_winner",
    "scalable_growth_candidate",
    "strategic_but_constrained_experiment",
    "weak_or_inefficient",
    "stable_support",
]


def classify_campaign(
    campaign: Campaign,
    strategy_config: StrategyConfig | None = None,
) -> BusinessBucket:
    """
    Classify a campaign into an explainable business bucket.

    This is not the final action. It is a business interpretation layer.
    """

    if campaign.roas >= 3.5 and campaign.roas_trend == "declining":
        return "efficient_but_risky_winner"

    if (
        campaign.roas >= 3.0
        and campaign.roas_trend == "rising"
        and (
            campaign.cpa is None
            or campaign.cpa <= get_cpa_threshold(strategy_config)
        )
        and campaign.audience_saturation_signal <= 0.6
    ):
        return "scalable_growth_candidate"

    if campaign.platform == "TikTok" and campaign.campaign_type == "prospecting":
        return "strategic_but_constrained_experiment"

    if (
        campaign.roas < 1.5
        or (campaign.cpa is not None and campaign.cpa >= 75)
    ):
        return "weak_or_inefficient"

    return "stable_support"


def score_campaign(
    campaign: Campaign,
    strategy_config: StrategyConfig | None = None,
) -> float:
    """
    Produce an explainable heuristic score.

    The score is used to prioritize budget after hard constraints.
    It is not a prediction model.
    """

    if strategy_config is None:
        strategy_config = StrategyConfig()

    score = campaign.roas

    # Trend adjustment
    if campaign.roas_trend == "rising":
        score *= 1.25
    elif campaign.roas_trend == "flat":
        score *= 1.0
    elif campaign.roas_trend == "declining":
        score *= 0.65

    # Saturation adjustment: high saturation reduces marginal opportunity.
    score *= 1 - (0.5 * campaign.audience_saturation_signal)

    # CPA adjustment
    if campaign.cpa is not None:
        if campaign.cpa <= strategy_config.cpa_no_scale_threshold:
            score *= 1.10
        else:
            score *= 0.60

    # Strategy priorities are generic and deterministic. The LLM may extract
    # priorities, but these fixed multipliers define their numeric effect.
    score *= strategy_priority_multiplier(campaign, strategy_config)

    return round(score, 4)


def recommend_base_direction(
    campaign: Campaign,
    strategy_config: StrategyConfig | None = None,
) -> Action:
    """
    Recommend a base action before final budget allocation.

    The allocator will later convert this into dollars and enforce exact totals.
    """

    if strategy_config is None:
        strategy_config = StrategyConfig()

    bucket = classify_campaign(campaign, strategy_config)

    if bucket == "weak_or_inefficient":
        return "pause"

    if not can_scale(campaign, strategy_config):
        if (
            has_declining_no_scale_risk(campaign, strategy_config)
            and has_high_saturation(campaign)
        ):
            return "reduce"

        if has_declining_no_scale_risk(campaign, strategy_config) and campaign.roas >= 3.5:
            return "hold"

        if has_cpa_no_scale_risk(campaign, strategy_config):
            return "reduce"

        return "reduce"

    if bucket == "scalable_growth_candidate":
        return "scale"

    if bucket == "efficient_but_risky_winner":
        return "hold"

    if bucket == "strategic_but_constrained_experiment":
        # Can only happen if hard constraints allow scale.
        return "scale"

    if campaign.roas >= 4.0 and not has_high_saturation(campaign):
        return "scale"

    if (
        campaign.roas >= 2.0
        and campaign.roas_trend == "rising"
        and campaign.audience_saturation_signal <= 0.6
    ):
        return "scale"

    return "hold"


def get_cpa_threshold(strategy_config: StrategyConfig | None = None) -> float:
    if strategy_config is None:
        return StrategyConfig().cpa_no_scale_threshold

    return strategy_config.cpa_no_scale_threshold


def strategy_priority_multiplier(
    campaign: Campaign,
    strategy_config: StrategyConfig,
) -> float:
    multiplier = 1.0

    for priority in strategy_config.priorities:
        if not priority_matches_campaign(priority, campaign, strategy_config):
            continue

        multiplier *= priority_effect_multiplier(priority)

    return multiplier


def priority_effect_multiplier(priority: StrategyPriority) -> float:
    positive = {
        "low": 1.05,
        "medium": 1.15,
        "high": 1.35,
    }
    negative = {
        "low": 0.95,
        "medium": 0.85,
        "high": 0.70,
    }

    if priority.direction in {"increase", "protect"}:
        return positive[priority.strength]

    return negative[priority.strength]


def priority_matches_campaign(
    priority: StrategyPriority,
    campaign: Campaign,
    strategy_config: StrategyConfig,
) -> bool:
    if priority.platform is not None and priority.platform != campaign.platform:
        return False

    if priority.campaign_type is not None and priority.campaign_type != campaign.campaign_type:
        return False

    if priority.metric is None:
        return True

    return metric_priority_matches_campaign(priority, campaign, strategy_config)


def metric_priority_matches_campaign(
    priority: StrategyPriority,
    campaign: Campaign,
    strategy_config: StrategyConfig,
) -> bool:
    direction = priority.direction

    if priority.metric == "roas":
        if direction in {"increase", "protect"}:
            return campaign.roas >= 3.0
        return campaign.roas < 1.5

    if priority.metric == "cpa":
        if campaign.cpa is None:
            return False
        if direction in {"increase", "protect"}:
            return campaign.cpa <= strategy_config.cpa_no_scale_threshold
        return campaign.cpa > strategy_config.cpa_no_scale_threshold

    if priority.metric == "conversion_volume":
        if campaign.conversion_volume is None:
            return False
        if direction in {"increase", "protect"}:
            return campaign.conversion_volume >= 100
        return campaign.conversion_volume < 50

    if priority.metric == "saturation":
        if direction in {"increase", "protect"}:
            return campaign.audience_saturation_signal <= 0.6
        return campaign.audience_saturation_signal >= 0.85

    if priority.metric == "new_customer_acquisition":
        return campaign.campaign_type == "prospecting"

    if priority.metric == "retention":
        return campaign.campaign_type == "retargeting"

    if priority.metric == "brand_awareness":
        return campaign.campaign_type == "brand"

    return False
