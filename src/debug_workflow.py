import argparse
import json
from pathlib import Path
from typing import Any

import src.graph as graph_module
from src.allocator import (
    build_draft_spends,
    enforce_campaign_constraints,
    enforce_platform_concentration_limit_when_possible,
    rebalance_to_total_budget,
)
from src.evaluator import is_within_10_percent, load_eval_cases
from src.rules import calculate_platform_totals
from src.schemas import (
    AllocationPlan,
    CampaignInput,
    EvalCase,
    StrategyConfig,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


# Edit these values, then run the full LLM + graph workflow:
# uv run python -m src.debug_workflow --custom --trace-allocator
CUSTOM_CAMPAIGN_INPUT = {
    "total_weekly_budget": 85000,
    "campaigns": [
        {
            "campaign_id": "custom_meta_prospecting",
            "platform": "Meta",
            "campaign_type": "prospecting",
            "current_weekly_spend": 30000,
            "roas": 4.2,
            "4_week_roas_trend": "flat",
            "cpa": 38.0,
            "conversion_volume": 790,
            "audience_saturation_signal": 0.55,
            "platform_level_budget_cap": 60000,
            "min_viable_spend": 5000,
        },
        {
            "campaign_id": "custom_google_prospecting",
            "platform": "Google",
            "campaign_type": "prospecting",
            "current_weekly_spend": 25000,
            "roas": 3.2,
            "4_week_roas_trend": "rising",
            "cpa": 44.0,
            "conversion_volume": 568,
            "audience_saturation_signal": 0.25,
            "platform_level_budget_cap": 60000,
            "min_viable_spend": 5000,
        },
        {
            "campaign_id": "custom_tiktok_prospecting",
            "platform": "TikTok",
            "campaign_type": "prospecting",
            "current_weekly_spend": 3000,
            "roas": 2.1,
            "4_week_roas_trend": "rising",
            "cpa": 62.0,
            "conversion_volume": 48,
            "audience_saturation_signal": 0.15,
            "platform_level_budget_cap": 30000,
            "min_viable_spend": 5000,
        },
    ],
}

CUSTOM_STRATEGY_BRIEF = """
SUBJECT: Weekly Allocation Strategy - Q3 Push
FROM: VP of Growth

Hi Team,

We have exactly $85,000 to deploy this week. I need you to run the numbers and reallocate it based on the following rules.

First, efficiency is our top priority. Focus spend strictly on what's working. If a campaign is a top 3 performer by ROAS, I want you to aggressively consolidate budget into it to maximize short-term returns. Feed the winners.

Second, we are under-invested in upper-funnel growth on TikTok. TikTok prospecting is critical for Q4. I want us to heavily scale up our TikTok prospecting campaigns to capture new audiences, regardless of their current ROAS. 

Third, our CAC is getting out of control. As a hard rule across the board: do not scale up any campaign if its current CPA is over $50.00. We have to force the algorithms to be efficient.

Lastly, stop running campaigns on pennies. If a campaign is live, it must be funded at or above its minimum viable spend threshold. If it isn't, turn it off. Also, don't forget to manage our risk—if a campaign's trend is declining, I don't want us scaling it.

Looking forward to the allocation plan. Make sure you highlight the trade-offs we're making!
"""


def load_historical_case(case_id: str) -> EvalCase:
    eval_cases = load_eval_cases(DATA_DIR / "historical_eval_cases.json")

    for eval_case in eval_cases:
        if eval_case.eval_case_id == case_id:
            return eval_case

    known_ids = ", ".join(eval_case.eval_case_id for eval_case in eval_cases)
    raise ValueError(f"Unknown eval case '{case_id}'. Known case ids: {known_ids}")


def load_campaign_input(path: Path) -> CampaignInput:
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    return CampaignInput.model_validate(raw_data)


def print_graph_shape() -> None:
    print("GRAPH SHAPE")
    print("  START -> interpret_strategy")
    print("  interpret_strategy -> apply_strategy_budget")
    print("  apply_strategy_budget -> score_campaigns")
    print("  score_campaigns -> allocate_budget")
    print("  allocate_budget -> validate_allocation")
    print("  validate_allocation -> build_final_output when validation passes")
    print("  validate_allocation -> validation_failed when validation fails")
    print("  build_final_output -> END")
    print()


def print_campaign_input(campaign_input: CampaignInput) -> None:
    print("INPUT")
    print(f"  total_weekly_budget: {campaign_input.total_weekly_budget}")
    for campaign in campaign_input.campaigns:
        print(
            "  "
            f"{campaign.campaign_id}: platform={campaign.platform}, "
            f"type={campaign.campaign_type}, current={campaign.current_weekly_spend}, "
            f"roas={campaign.roas}, trend={campaign.roas_trend}, "
            f"cpa={campaign.cpa}, saturation={campaign.audience_saturation_signal}, "
            f"min_viable={campaign.min_viable_spend}"
        )
    print()


def print_spend_stage(
    label: str,
    campaign_input: CampaignInput,
    spends: dict[str, int],
) -> None:
    print(f"ALLOCATOR STAGE: {label}")
    print_json("  spends", spends)
    print(f"  total: {sum(spends.values())}")
    print_json(
        "  platform_totals",
        calculate_platform_totals(campaign_input.campaigns, spends),
    )
    print()


def trace_allocator_stages(
    campaign_input: CampaignInput,
    strategy_config: StrategyConfig,
) -> None:
    print("ALLOCATOR INTERNAL TRACE")
    print_json("  strategy_config", strategy_config.model_dump())

    draft_spends = build_draft_spends(
        campaigns=campaign_input.campaigns,
        strategy_config=strategy_config,
    )
    print_spend_stage("draft_spends", campaign_input, draft_spends)

    constrained_spends = enforce_campaign_constraints(
        campaigns=campaign_input.campaigns,
        spends=draft_spends,
        strategy_config=strategy_config,
    )
    print_spend_stage("constrained_spends", campaign_input, constrained_spends)

    rebalanced_spends = rebalance_to_total_budget(
        campaigns=campaign_input.campaigns,
        spends=constrained_spends,
        total_budget=campaign_input.total_weekly_budget,
        strategy_config=strategy_config,
    )
    print_spend_stage("rebalanced_spends", campaign_input, rebalanced_spends)

    final_spends = enforce_platform_concentration_limit_when_possible(
        campaigns=campaign_input.campaigns,
        spends=rebalanced_spends,
        total_budget=campaign_input.total_weekly_budget,
        strategy_config=strategy_config,
    )
    print_spend_stage("final_spends_after_platform_cap", campaign_input, final_spends)


def print_node_update(node_name: str, update: dict[str, Any]) -> None:
    print(f"NODE: {node_name}")

    if "strategy_interpretation" in update:
        interpretation = update["strategy_interpretation"]
        print_json("  strategy_config", interpretation.config.model_dump())
        print_json("  strategy_insights", interpretation.insights.model_dump())

    if "budget_override_applied" in update:
        print_json("  budget_override_applied", update["budget_override_applied"])

    if "campaign_input" in update:
        print(f"  active_total_weekly_budget: {update['campaign_input'].total_weekly_budget}")

    if "campaign_scores" in update:
        print_json("  campaign_scores", update["campaign_scores"])

    if "campaign_buckets" in update:
        print_json("  campaign_buckets", update["campaign_buckets"])

    if "base_directions" in update:
        print_json("  base_directions", update["base_directions"])

    if "allocation_plan" in update:
        print_allocation_plan(update["allocation_plan"])

    if "validation_errors" in update:
        print_json("  validation_errors", update["validation_errors"])

    if "final_output" in update:
        print("  final_output: built")

    print()


def print_allocation_plan(plan: AllocationPlan) -> None:
    print("  allocations:")
    for allocation in plan.allocations:
        print(
            "    "
            f"{allocation.campaign_id}: spend={allocation.recommended_spend}, "
            f"delta={allocation.delta_vs_current}, action={allocation.action}, "
            f"risks={allocation.risk_flags}"
        )

    print_json("  summary", plan.summary.model_dump())


def print_json(label: str, value: Any) -> None:
    rendered = json.dumps(value, indent=2, default=str)
    indented = rendered.replace("\n", "\n  ")
    print(f"{label}: {indented}")


def compare_to_expected(eval_case: EvalCase, plan: AllocationPlan) -> None:
    predictions_by_id = {
        allocation.campaign_id: allocation
        for allocation in plan.allocations
    }

    print("EXPECTED COMPARISON")
    for campaign_id, expected in eval_case.ground_truth_output.items():
        predicted = predictions_by_id[campaign_id]
        spend_match = is_within_10_percent(
            predicted=predicted.recommended_spend,
            target=expected.target_spend,
        )
        action_match = predicted.action == expected.action
        risk_match = set(expected.expected_risk_flags).issubset(predicted.risk_flags)

        print(
            "  "
            f"{campaign_id}: spend {predicted.recommended_spend} vs "
            f"{expected.target_spend} ({'ok' if spend_match else 'miss'}), "
            f"action {predicted.action} vs {expected.action} "
            f"({'ok' if action_match else 'miss'}), "
            f"risks {predicted.risk_flags} expected {expected.expected_risk_flags} "
            f"({'ok' if risk_match else 'miss'})"
        )
    print()


def run_graph_debug(
    campaign_input: CampaignInput,
    strategy_brief: str,
    trace_allocator: bool,
) -> AllocationPlan:
    graph = graph_module.build_decision_graph()
    state: dict[str, Any] = {
        "campaign_input": campaign_input,
        "strategy_brief": strategy_brief,
    }

    for event in graph.stream(state, stream_mode="updates"):
        for node_name, update in event.items():
            state.update(update)
            print_node_update(node_name, update)
            if node_name == "apply_strategy_budget" and trace_allocator:
                trace_allocator_stages(
                    campaign_input=state["campaign_input"],
                    strategy_config=state["strategy_interpretation"].config,
                )

    return state["allocation_plan"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trace the LangGraph allocation workflow step by step.",
    )
    parser.add_argument(
        "--historical-case",
        help="Run one case from data/historical_eval_cases.json, e.g. case_3_platform_concentration.",
    )
    parser.add_argument(
        "--custom",
        action="store_true",
        help="Run CUSTOM_CAMPAIGN_INPUT and CUSTOM_STRATEGY_BRIEF from this file.",
    )
    parser.add_argument(
        "--campaigns",
        type=Path,
        default=DATA_DIR / "campaigns.json",
        help="Campaign input JSON path for non-historical runs.",
    )
    parser.add_argument(
        "--strategy",
        type=Path,
        default=DATA_DIR / "strategy_brief.txt",
        help="Strategy brief path for non-historical runs.",
    )
    parser.add_argument(
        "--trace-allocator",
        action="store_true",
        help="Print internal allocator stages after strategy interpretation.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print_graph_shape()

    eval_case = None
    if args.custom:
        campaign_input = CampaignInput.model_validate(CUSTOM_CAMPAIGN_INPUT)
        strategy_brief = CUSTOM_STRATEGY_BRIEF
    elif args.historical_case:
        eval_case = load_historical_case(args.historical_case)
        campaign_input = CampaignInput(
            total_weekly_budget=eval_case.total_budget,
            campaigns=eval_case.input_campaigns,
        )
        strategy_brief = f"Historical eval case: {eval_case.description}"
    else:
        campaign_input = load_campaign_input(args.campaigns)
        strategy_brief = args.strategy.read_text(encoding="utf-8")

    print_campaign_input(campaign_input)

    plan = run_graph_debug(
        campaign_input=campaign_input,
        strategy_brief=strategy_brief,
        trace_allocator=args.trace_allocator,
    )

    if eval_case is not None:
        compare_to_expected(eval_case, plan)


if __name__ == "__main__":
    main()
