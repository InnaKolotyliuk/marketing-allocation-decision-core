from collections import defaultdict

from src.schemas import Action, Campaign, RiskFlag, StrategyConfig


PLATFORM_CONCENTRATION_LIMIT = 0.55
VOLATILITY_ROAS_THRESHOLD = 3.5
HIGH_SATURATION_THRESHOLD = 0.85
CPA_NO_SCALE_THRESHOLD = 50.0


def infer_action(current_spend: int, recommended_spend: int) -> Action:
    """Derive the action label from current vs recommended spend."""
    if recommended_spend == 0:
        return "pause"
    if recommended_spend > current_spend:
        return "scale"
    if recommended_spend < current_spend:
        return "reduce"
    return "hold"


def calculate_hhi(spends: list[int], total_budget: int) -> float:
    """
    Calculate Herfindahl-Hirschman Index over campaign budget shares.

    Higher HHI means more concentrated budget.
    """
    if total_budget <= 0:
        raise ValueError("total_budget must be positive")

    return sum((spend / total_budget) ** 2 for spend in spends)


def calculate_platform_totals(campaigns: list[Campaign], spends_by_campaign: dict[str, int]) -> dict[str, int]:
    """Calculate total recommended spend per platform."""
    totals: dict[str, int] = defaultdict(int)

    for campaign in campaigns:
        totals[campaign.platform] += spends_by_campaign.get(campaign.campaign_id, 0)

    return dict(totals)


def is_below_min_viable(spend: int, min_viable_spend: int) -> bool:
    """A live campaign must not be funded below its minimum viable spend."""
    return 0 < spend < min_viable_spend


def is_currently_below_min_viable(campaign: Campaign) -> bool:
    """Detect whether the input state already has a below-min-spend issue."""
    return is_below_min_viable(
        campaign.current_weekly_spend,
        campaign.min_viable_spend,
    )


def has_high_roas_declining_trend(campaign: Campaign) -> bool:
    """Volatility risk: strong historical ROAS but deteriorating trend."""
    return (
        campaign.roas >= VOLATILITY_ROAS_THRESHOLD
        and campaign.roas_trend == "declining"
    )


def has_high_saturation(campaign: Campaign) -> bool:
    """High saturation means weaker marginal scaling potential."""
    return campaign.audience_saturation_signal >= HIGH_SATURATION_THRESHOLD


def has_cpa_no_scale_risk(
    campaign: Campaign,
    strategy_config: StrategyConfig | None = None,
) -> bool:
    """Campaigns with CPA above threshold should not be scaled."""
    threshold = (
        strategy_config.cpa_no_scale_threshold
        if strategy_config is not None
        else CPA_NO_SCALE_THRESHOLD
    )
    return campaign.cpa is not None and campaign.cpa > threshold


def has_declining_no_scale_risk(
    campaign: Campaign,
    strategy_config: StrategyConfig | None = None,
) -> bool:
    """Declining campaigns should not be scaled."""
    if strategy_config is not None and not strategy_config.block_declining_scale:
        return False

    return campaign.roas_trend == "declining"


def can_scale(
    campaign: Campaign,
    strategy_config: StrategyConfig | None = None,
) -> bool:
    """
    Whether this campaign is eligible for increased spend.

    Hard no-scale rules:
    - CPA above configured threshold
    - declining ROAS trend, when configured as blocked
    """
    if has_cpa_no_scale_risk(campaign, strategy_config):
        return False

    if has_declining_no_scale_risk(campaign, strategy_config):
        return False

    return True


def detect_base_risk_flags(campaign: Campaign) -> list[RiskFlag]:
    """
    Detect campaign-level risks before platform totals are known.

    platform_concentration is added later after allocation/platform totals.
    """
    risk_flags: list[RiskFlag] = []

    if has_high_roas_declining_trend(campaign):
        risk_flags.append("volatility")

    if is_currently_below_min_viable(campaign):
        risk_flags.append("below_min_spend")

    return risk_flags


def add_platform_concentration_risk(
    risk_flags: list[RiskFlag],
    platform_total: int,
    total_budget: int,
) -> list[RiskFlag]:
    """Add platform concentration risk when platform spend is above 55%."""
    if total_budget <= 0:
        raise ValueError("total_budget must be positive")

    platform_share = platform_total / total_budget

    if platform_share >= PLATFORM_CONCENTRATION_LIMIT:
        if "platform_concentration" not in risk_flags:
            return [*risk_flags, "platform_concentration"]

    return risk_flags


def violates_min_viable_constraint(
    campaign: Campaign,
    recommended_spend: int,
    strategy_config: StrategyConfig | None = None,
) -> bool:
    """Final allocation is invalid if live spend is below min viable spend."""
    if strategy_config is not None and not strategy_config.enforce_min_viable_spend:
        return False

    return is_below_min_viable(recommended_spend, campaign.min_viable_spend)


def violates_no_scale_constraint(
    campaign: Campaign,
    recommended_spend: int,
    strategy_config: StrategyConfig | None = None,
) -> bool:
    """Final allocation is invalid if a no-scale campaign receives more than current spend."""
    return (
        not can_scale(campaign, strategy_config)
        and recommended_spend > campaign.current_weekly_spend
    )


def validate_campaign_allocation(
    campaign: Campaign,
    recommended_spend: int,
    strategy_config: StrategyConfig | None = None,
) -> list[str]:
    """
    Return validation errors for a single campaign allocation.

    Empty list means valid.
    """
    errors: list[str] = []

    if recommended_spend < 0:
        errors.append("recommended_spend cannot be negative")

    if violates_min_viable_constraint(campaign, recommended_spend, strategy_config):
        errors.append(
            f"recommended_spend {recommended_spend} is below min viable spend "
            f"{campaign.min_viable_spend}"
        )

    if violates_no_scale_constraint(campaign, recommended_spend, strategy_config):
        errors.append(
            "campaign cannot be scaled because it violates a configured no-scale rule"
        )

    return errors


def validate_total_budget(spends: list[int], total_budget: int) -> list[str]:
    """Validate that recommended spends sum exactly to total budget."""
    allocated = sum(spends)

    if allocated != total_budget:
        return [f"total allocated {allocated} does not equal budget {total_budget}"]

    return []
