from src.rules import (
    add_platform_concentration_risk,
    calculate_hhi,
    calculate_platform_totals,
    can_scale,
    detect_base_risk_flags,
    infer_action,
    validate_campaign_allocation,
    validate_total_budget,
)
from src.schemas import Allocation, AllocationPlan, Campaign, CampaignInput, Summary, StrategyConfig
from src.scoring import (
    classify_campaign,
    priority_matches_campaign,
    recommend_base_direction,
    score_campaign,
)


PLATFORM_CONCENTRATION_LIMIT = 0.55
HHI_WARNING_THRESHOLD = 0.25


def allocate_budget(
    campaign_input: CampaignInput,
    strategy_config: StrategyConfig | None = None,
) -> AllocationPlan:
    """
    Build a deterministic baseline allocation plan.

    This allocator intentionally keeps numbers rule-based and auditable.
    LLM reasoning can later be added for explanations, but final dollars
    should remain validated by deterministic code.
    """
    if strategy_config is None:
        strategy_config = StrategyConfig()

    total_budget = campaign_input.total_weekly_budget
    campaigns = campaign_input.campaigns

    draft_spends = build_draft_spends(campaigns, strategy_config)
    constrained_spends = enforce_campaign_constraints(
        campaigns,
        draft_spends,
        strategy_config,
    )
    rebalanced_spends = rebalance_to_total_budget(
        campaigns=campaigns,
        spends=constrained_spends,
        total_budget=total_budget,
        strategy_config=strategy_config,
    )

    final_spends = enforce_platform_concentration_limit_when_possible(
        campaigns=campaigns,
        spends=rebalanced_spends,
        total_budget=total_budget,
        strategy_config=strategy_config,
    )

    validation_errors = validate_plan(campaigns, final_spends, total_budget, strategy_config)
    if validation_errors:
        raise ValueError("Invalid allocation plan:\n" + "\n".join(validation_errors))

    return build_allocation_plan(
        campaigns=campaigns,
        spends=final_spends,
        total_budget=total_budget,
        strategy_config=strategy_config,
    )


def enforce_platform_concentration_limit_when_possible(
    campaigns: list[Campaign],
    spends: dict[str, int],
    total_budget: int,
    strategy_config: StrategyConfig,
) -> dict[str, int]:
    """
    Apply the platform cap as a primary constraint when budget can be moved.

    Some inputs have no viable recipient outside the concentrated platform. In
    those cases, preserving total budget and min-viable constraints is preferable
    to forcing spend into a weak paused campaign only to satisfy diversification.
    """
    try:
        capped_spends = enforce_platform_concentration_limit(
            campaigns=campaigns,
            spends=spends,
            total_budget=total_budget,
            strategy_config=strategy_config,
        )
    except ValueError:
        return spends

    validation_errors = validate_plan(
        campaigns=campaigns,
        spends=capped_spends,
        total_budget=total_budget,
        strategy_config=strategy_config,
    )

    if validation_errors:
        return spends

    return capped_spends


def build_draft_spends(
    campaigns: list[Campaign],
    strategy_config: StrategyConfig | None = None,
) -> dict[str, int]:
    spends: dict[str, int] = {}

    if strategy_config is None:
        strategy_config = StrategyConfig()

    for campaign in campaigns:
        direction = recommend_base_direction(campaign, strategy_config)
        current = campaign.current_weekly_spend

        if direction == "pause":
            spend = 0
        elif direction == "reduce":
            spend = round_to_nearest_250(current * 0.75)
        elif direction == "hold":
            spend = current
        elif direction == "scale":
            scale_multiplier = get_scale_multiplier(campaign, strategy_config)
            spend = round_to_nearest_250(current * scale_multiplier)
        else:
            raise ValueError(f"Unknown direction: {direction}")

        spends[campaign.campaign_id] = int(spend)

    return spends


def get_scale_multiplier(
    campaign: Campaign,
    strategy_config: StrategyConfig,
) -> float:
    """
    Convert LLM-derived strategic priorities into deterministic scale multipliers.

    The LLM does not decide dollars directly. It only adjusts controlled
    parameters that are still validated by deterministic code.
    """
    multiplier = 1.25

    for priority in strategy_config.priorities:
        if not priority_matches_campaign(priority, campaign, strategy_config):
            continue

        if priority.direction in {"increase", "protect"}:
            multiplier = max(
                multiplier,
                {
                    "low": 1.30,
                    "medium": 1.40,
                    "high": 1.50,
                }[priority.strength],
            )
        else:
            multiplier = min(
                multiplier,
                {
                    "low": 1.15,
                    "medium": 1.05,
                    "high": 1.00,
                }[priority.strength],
            )

    return multiplier


def enforce_campaign_constraints(
    campaigns: list[Campaign],
    spends: dict[str, int],
    strategy_config: StrategyConfig,
) -> dict[str, int]:
    """
    Enforce per-campaign hard constraints:
    - if live, spend must be >= min viable spend
    - CPA > 50 or declining trend campaigns cannot be scaled
    """
    constrained = dict(spends)

    for campaign in campaigns:
        campaign_id = campaign.campaign_id
        proposed = constrained[campaign_id]

        if not can_scale(campaign, strategy_config):
            proposed = min(proposed, campaign.current_weekly_spend)

        if (
            strategy_config.enforce_min_viable_spend
            and 0 < proposed < campaign.min_viable_spend
        ):
            if (
                score_campaign(campaign, strategy_config) >= 2.0
                and can_scale_or_hold_at_min(campaign, strategy_config)
            ):
                proposed = campaign.min_viable_spend
            else:
                proposed = 0

        constrained[campaign_id] = int(proposed)

    return constrained


def enforce_platform_concentration_limit(
    campaigns: list[Campaign],
    spends: dict[str, int],
    total_budget: int,
    strategy_config: StrategyConfig,
) -> dict[str, int]:
    """
    Ensure no platform exceeds 55% of total budget.
    """
    capped_spends = dict(spends)
    platform_cap = int(total_budget * PLATFORM_CONCENTRATION_LIMIT)

    platform_totals = calculate_platform_totals(campaigns, capped_spends)

    for platform, platform_total in platform_totals.items():
        if platform_total <= platform_cap:
            continue

        excess = platform_total - platform_cap

        reduce_platform_spend_proportionally(
            platform=platform,
            campaigns=campaigns,
            spends=capped_spends,
            target_platform_total=platform_cap,
            strategy_config=strategy_config,
        )

        add_budget_outside_platform(
            campaigns=campaigns,
            spends=capped_spends,
            amount_to_add=excess,
            excluded_platform=platform,
            strategy_config=strategy_config,
        )

    return capped_spends


def reduce_platform_spend_proportionally(
    platform: str,
    campaigns: list[Campaign],
    spends: dict[str, int],
    target_platform_total: int,
    strategy_config: StrategyConfig,
) -> None:
    platform_campaigns = [
        campaign
        for campaign in campaigns
        if campaign.platform == platform and spends[campaign.campaign_id] > 0
    ]

    if not platform_campaigns:
        return

    locked_spends: dict[str, int] = {}
    adjustable_campaigns = list(platform_campaigns)
    remaining_target = target_platform_total

    while adjustable_campaigns:
        adjustable_total = sum(spends[campaign.campaign_id] for campaign in adjustable_campaigns)
        if adjustable_total <= 0:
            break

        next_adjustable: list[Campaign] = []
        proposed_spends: dict[str, int] = {}

        for campaign in adjustable_campaigns:
            share = spends[campaign.campaign_id] / adjustable_total
            proposed = round(remaining_target * share)

            if 0 < proposed < campaign.min_viable_spend:
                locked_spends[campaign.campaign_id] = campaign.min_viable_spend
                remaining_target -= campaign.min_viable_spend
            else:
                proposed_spends[campaign.campaign_id] = proposed
                next_adjustable.append(campaign)

        if len(next_adjustable) == len(adjustable_campaigns):
            for campaign_id, proposed in proposed_spends.items():
                spends[campaign_id] = proposed
            break

        adjustable_campaigns = next_adjustable

    for campaign_id, locked_spend in locked_spends.items():
        spends[campaign_id] = locked_spend

    platform_total = get_platform_total(platform, campaigns, spends)
    difference = target_platform_total - platform_total
    if difference == 0:
        return

    adjustment_candidates = sorted(
        [
            campaign
            for campaign in platform_campaigns
            if spends[campaign.campaign_id] > campaign.min_viable_spend
        ],
        key=lambda campaign: score_campaign(campaign, strategy_config),
        reverse=difference > 0,
    )

    if not adjustment_candidates:
        raise ValueError(f"Could not adjust platform cap rounding for {platform}")

    spends[adjustment_candidates[0].campaign_id] += difference


def add_budget_outside_platform(
    campaigns: list[Campaign],
    spends: dict[str, int],
    amount_to_add: int,
    excluded_platform: str,
    strategy_config: StrategyConfig,
) -> None:
    candidates = sorted(
        [
            c for c in campaigns
            if (
                c.platform != excluded_platform
                and can_scale(c, strategy_config)
                and (
                    spends[c.campaign_id] > 0
                    or score_campaign(c, strategy_config) >= 2.0
                )
            )
        ],
        key=lambda campaign: score_campaign(campaign, strategy_config),
        reverse=True,
    )

    if not candidates:
        raise ValueError("No eligible campaigns outside capped platform to receive budget")

    remaining = amount_to_add

    while remaining > 0:
        made_progress = False

        for campaign in candidates:
            if remaining <= 0:
                break

            step = calculate_add_step(
                campaign=campaign,
                current_spend=spends[campaign.campaign_id],
                remaining=remaining,
                strategy_config=strategy_config,
            )

            if step == 0:
                continue

            platform_total = get_platform_total(campaign.platform, campaigns, spends)
            if platform_total + step > campaign.platform_level_budget_cap:
                continue

            spends[campaign.campaign_id] += step
            remaining -= step
            made_progress = True

        if not made_progress:
            best = candidates[0]
            spends[best.campaign_id] += remaining
            remaining = 0


def can_scale_or_hold_at_min(
    campaign: Campaign,
    strategy_config: StrategyConfig,
) -> bool:
    if campaign.current_weekly_spend >= campaign.min_viable_spend:
        return True

    if not can_scale(campaign, strategy_config):
        return False

    return True


def rebalance_to_total_budget(
    campaigns: list[Campaign],
    spends: dict[str, int],
    total_budget: int,
    strategy_config: StrategyConfig,
) -> dict[str, int]:
    """
    Adjust spends so the total equals total_budget.

    If draft total is too high, reduce from low-priority campaigns.
    If draft total is too low, add to scalable high-priority campaigns.
    """
    balanced = dict(spends)

    difference = total_budget - sum(balanced.values())

    if difference > 0:
        add_budget(campaigns, balanced, difference, strategy_config)
    elif difference < 0:
        remove_budget(campaigns, balanced, abs(difference), strategy_config)

    return balanced


def add_budget(
    campaigns: list[Campaign],
    spends: dict[str, int],
    amount_to_add: int,
    strategy_config: StrategyConfig,
) -> None:
    """
    Add missing budget to campaigns that are allowed to scale,
    prioritizing high score and platform diversification.
    """
    candidates = sorted(
        [c for c in campaigns if can_scale(c, strategy_config)],
        key=lambda c: score_campaign(c, strategy_config),
        reverse=True,
    )
    if not candidates:
        raise ValueError("No scalable campaigns available to receive budget")

    remaining = amount_to_add

    while remaining > 0:
        made_progress = False

        for campaign in candidates:
            if remaining <= 0:
                break

            step = calculate_add_step(
                campaign=campaign,
                current_spend=spends[campaign.campaign_id],
                remaining=remaining,
                strategy_config=strategy_config,
            )

            if step == 0:
                continue

            platform_total = get_platform_total(campaign.platform, campaigns, spends)
            if platform_total + step > campaign.platform_level_budget_cap:
                continue

            spends[campaign.campaign_id] += step
            remaining -= step
            made_progress = True

        if not made_progress:
            best = candidates[0]
            spends[best.campaign_id] += remaining
            remaining = 0


def calculate_add_step(
    campaign: Campaign,
    current_spend: int,
    remaining: int,
    strategy_config: StrategyConfig,
) -> int:
    """
    Add budget without creating a live campaign below min viable spend.

    A paused campaign can only be reactivated if the allocator can fund it to
    its minimum viable spend in the same step.
    """
    if remaining <= 0:
        return 0

    if not strategy_config.enforce_min_viable_spend:
        return min(1000, remaining)

    if current_spend == 0:
        if remaining < campaign.min_viable_spend:
            return 0
        return campaign.min_viable_spend

    if current_spend < campaign.min_viable_spend:
        amount_to_min = campaign.min_viable_spend - current_spend
        if remaining < amount_to_min:
            return 0
        return amount_to_min

    return min(1000, remaining)


def remove_budget(
    campaigns: list[Campaign],
    spends: dict[str, int],
    amount_to_remove: int,
    strategy_config: StrategyConfig,
) -> None:
    """
    Remove excess budget from lower-priority campaigns first,
    while keeping live campaigns at or above min viable spend.
    """
    candidates = sorted(
        campaigns,
        key=lambda c: score_campaign(c, strategy_config),
    )

    remaining = amount_to_remove

    while remaining > 0:
        made_progress = False

        for campaign in candidates:
            if remaining <= 0:
                break

            current_recommended = spends[campaign.campaign_id]

            if current_recommended == 0:
                continue

            max_removable = current_recommended - campaign.min_viable_spend

            if classify_campaign(campaign, strategy_config) == "weak_or_inefficient":
                max_removable = current_recommended

            if max_removable <= 0:
                continue

            step = min(1000, remaining, max_removable)

            spends[campaign.campaign_id] -= step
            remaining -= step
            made_progress = True

            if 0 < spends[campaign.campaign_id] < campaign.min_viable_spend:
                if remaining >= spends[campaign.campaign_id]:
                    remaining -= spends[campaign.campaign_id]
                    spends[campaign.campaign_id] = 0
                else:
                    spends[campaign.campaign_id] = campaign.min_viable_spend

        if not made_progress:
            raise ValueError(
                f"Could not remove remaining budget {remaining} without violating constraints"
            )


def get_platform_total(
    platform: str,
    campaigns: list[Campaign],
    spends: dict[str, int],
) -> int:
    return sum(
        spends[campaign.campaign_id]
        for campaign in campaigns
        if campaign.platform == platform
    )


def build_allocation_plan(
    campaigns: list[Campaign],
    spends: dict[str, int],
    total_budget: int,
    strategy_config: StrategyConfig,
) -> AllocationPlan:
    platform_totals = calculate_platform_totals(campaigns, spends)
    concentration_score = calculate_hhi(list(spends.values()), total_budget)
    concentration_warning = concentration_score > HHI_WARNING_THRESHOLD
    allocations = build_allocations(
        campaigns,
        spends,
        platform_totals,
        total_budget,
        strategy_config,
    )

    summary = Summary(
        concentration_score=round(concentration_score, 4),
        concentration_warning=concentration_warning,
        alternative_diversified_allocation=None,
        total_allocated=sum(spends.values()),
        unresolved_conflicts=detect_unresolved_conflicts(campaigns, strategy_config),
        unsupported_strategy_guidance=strategy_config.unsupported_guidance,
    )

    return AllocationPlan(allocations=allocations, summary=summary)


def build_allocations(
    campaigns: list[Campaign],
    spends: dict[str, int],
    platform_totals: dict[str, int],
    total_budget: int,
    strategy_config: StrategyConfig,
) -> list[Allocation]:
    allocations: list[Allocation] = []

    for campaign in campaigns:
        recommended_spend = spends[campaign.campaign_id]
        action = infer_action(campaign.current_weekly_spend, recommended_spend)

        risk_flags = build_risk_flags_for_allocation(
            campaign=campaign,
            platform_total=platform_totals[campaign.platform],
            total_budget=total_budget,
        )

        allocations.append(
            Allocation(
                campaign_id=campaign.campaign_id,
                recommended_spend=recommended_spend,
                delta_vs_current=recommended_spend - campaign.current_weekly_spend,
                action=action,
                risk_flags=risk_flags,
                opportunity_cost_note=build_opportunity_cost_note(
                    campaign,
                    action,
                    strategy_config,
                ),
                rationale=build_rationale(
                    campaign,
                    action,
                    recommended_spend,
                    strategy_config,
                ),
            )
        )

    return allocations


def build_risk_flags_for_allocation(
    campaign: Campaign,
    platform_total: int,
    total_budget: int,
):
    flags = detect_base_risk_flags(campaign)
    flags = add_platform_concentration_risk(
        risk_flags=flags,
        platform_total=platform_total,
        total_budget=total_budget,
    )
    return flags


def build_opportunity_cost_note(
    campaign: Campaign,
    action: str,
    strategy_config: StrategyConfig,
) -> str:
    bucket = classify_campaign(campaign, strategy_config)

    if action == "scale":
        return (
            "Scaling this campaign uses budget that could otherwise preserve spend in "
            "higher historical ROAS campaigns, but the campaign has stronger marginal growth signals."
        )

    if action == "reduce":
        return (
            "Reducing this campaign frees budget for campaigns with better expected marginal return "
            "or lower risk."
        )

    if action == "pause":
        return (
            "Pausing this campaign frees budget for stronger alternatives and avoids underfunded "
            "or inefficient spend."
        )

    if bucket == "efficient_but_risky_winner":
        return (
            "Holding preserves strong current efficiency while avoiding additional spend into a "
            "declining or saturated campaign."
        )

    return (
        "Holding this campaign preserves stable performance while budget is reallocated to clearer "
        "growth opportunities."
    )


def build_rationale(
    campaign: Campaign,
    action: str,
    recommended_spend: int,
    strategy_config: StrategyConfig,
) -> str:
    bucket = classify_campaign(campaign, strategy_config)

    return (
        f"Campaign classified as {bucket}. "
        f"ROAS={campaign.roas}, trend={campaign.roas_trend}, CPA={campaign.cpa}, "
        f"saturation={campaign.audience_saturation_signal}. "
        f"Recommended action is {action} with spend {recommended_spend}."
    )


def detect_unresolved_conflicts(
    campaigns: list[Campaign],
    strategy_config: StrategyConfig,
) -> list[str]:
    conflicts: list[str] = []

    for priority in strategy_config.priorities:
        if priority.direction not in {"increase", "protect"}:
            continue

        matching_campaigns = [
            campaign
            for campaign in campaigns
            if priority_matches_campaign(priority, campaign, strategy_config)
        ]
        blocked_campaigns = [
            campaign
            for campaign in matching_campaigns
            if not can_scale(campaign, strategy_config)
        ]

        if blocked_campaigns:
            blocked_ids = ", ".join(
                campaign.campaign_id for campaign in blocked_campaigns
            )
            conflicts.append(
                f"Strategy priority '{priority.reason}' targets campaigns blocked "
                f"by no-scale rules: {blocked_ids}."
            )

    return conflicts


def validate_plan(
    campaigns: list[Campaign],
    spends: dict[str, int],
    total_budget: int,
    strategy_config: StrategyConfig | None = None,
) -> list[str]:
    errors: list[str] = []

    errors.extend(validate_total_budget(list(spends.values()), total_budget))

    campaign_by_id = {campaign.campaign_id: campaign for campaign in campaigns}

    for campaign_id, spend in spends.items():
        campaign = campaign_by_id[campaign_id]
        campaign_errors = validate_campaign_allocation(campaign, spend, strategy_config)
        for error in campaign_errors:
            errors.append(f"{campaign_id}: {error}")

    return errors


def round_to_nearest_250(value: float) -> int:
    return int(round(value / 250) * 250)
