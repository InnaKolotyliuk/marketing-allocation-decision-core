from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.allocator import allocate_budget, validate_plan
from src.schemas import AllocationPlan, CampaignInput, StrategyInterpretation
from src.scoring import classify_campaign, recommend_base_direction, score_campaign
from src.strategy_interpreter import interpret_strategy_with_llm


class DecisionGraphState(TypedDict, total=False):
    campaign_input: CampaignInput
    strategy_brief: str
    strategy_interpretation: StrategyInterpretation
    budget_override_applied: bool
    campaign_scores: dict[str, float]
    campaign_buckets: dict[str, str]
    base_directions: dict[str, str]
    allocation_plan: AllocationPlan
    validation_errors: list[str]
    final_output: dict[str, Any]


def score_campaigns_node(state: DecisionGraphState) -> DecisionGraphState:
    campaign_input = state["campaign_input"]
    strategy_config = state["strategy_interpretation"].config

    campaign_scores = {
        campaign.campaign_id: score_campaign(campaign, strategy_config)
        for campaign in campaign_input.campaigns
    }

    campaign_buckets = {
        campaign.campaign_id: classify_campaign(campaign, strategy_config)
        for campaign in campaign_input.campaigns
    }

    base_directions = {
        campaign.campaign_id: recommend_base_direction(campaign, strategy_config)
        for campaign in campaign_input.campaigns
    }

    return {
        "campaign_scores": campaign_scores,
        "campaign_buckets": campaign_buckets,
        "base_directions": base_directions,
    }


def interpret_strategy_node(state: DecisionGraphState) -> DecisionGraphState:
    strategy_brief = state.get("strategy_brief", "")
    strategy_interpretation = interpret_strategy_with_llm(strategy_brief)

    return {"strategy_interpretation": strategy_interpretation}


def apply_strategy_budget_node(state: DecisionGraphState) -> DecisionGraphState:
    campaign_input = state["campaign_input"]
    strategy_config = state["strategy_interpretation"].config

    if strategy_config.total_weekly_budget is None:
        return {"budget_override_applied": False}

    updated_campaign_input = campaign_input.model_copy(
        update={"total_weekly_budget": strategy_config.total_weekly_budget},
    )

    return {
        "campaign_input": updated_campaign_input,
        "budget_override_applied": True,
    }


def allocate_budget_node(state: DecisionGraphState) -> DecisionGraphState:
    campaign_input = state["campaign_input"]
    strategy_interpretation = state["strategy_interpretation"]
    allocation_plan = allocate_budget(
        campaign_input=campaign_input,
        strategy_config=strategy_interpretation.config,
    )

    return {"allocation_plan": allocation_plan}


def validate_allocation_node(state: DecisionGraphState) -> DecisionGraphState:
    campaign_input = state["campaign_input"]
    allocation_plan = state["allocation_plan"]
    strategy_config = state["strategy_interpretation"].config

    spends = {
        allocation.campaign_id: allocation.recommended_spend
        for allocation in allocation_plan.allocations
    }

    validation_errors = validate_plan(
        campaigns=campaign_input.campaigns,
        spends=spends,
        total_budget=campaign_input.total_weekly_budget,
        strategy_config=strategy_config,
    )

    return {"validation_errors": validation_errors}


def build_final_output_node(state: DecisionGraphState) -> DecisionGraphState:
    allocation_plan = state["allocation_plan"]

    final_output = allocation_plan.model_dump()

    return {"final_output": final_output}


def route_after_validation(state: DecisionGraphState) -> str:
    validation_errors = state.get("validation_errors", [])

    if validation_errors:
        return "failed"

    return "passed"


def validation_failed_node(state: DecisionGraphState) -> DecisionGraphState:
    validation_errors = state.get("validation_errors", [])

    raise ValueError(
        "Allocation graph failed validation:\n" + "\n".join(validation_errors)
    )


def build_decision_graph():
    graph = StateGraph(DecisionGraphState)

    graph.add_node("score_campaigns", score_campaigns_node)
    graph.add_node("allocate_budget", allocate_budget_node)
    graph.add_node("validate_allocation", validate_allocation_node)
    graph.add_node("build_final_output", build_final_output_node)
    graph.add_node("validation_failed", validation_failed_node)

    graph.add_node("interpret_strategy", interpret_strategy_node)
    graph.add_node("apply_strategy_budget", apply_strategy_budget_node)

    graph.add_edge(START, "interpret_strategy")
    graph.add_edge("interpret_strategy", "apply_strategy_budget")
    graph.add_edge("apply_strategy_budget", "score_campaigns")
    graph.add_edge("score_campaigns", "allocate_budget")
    graph.add_edge("allocate_budget", "validate_allocation")

    graph.add_conditional_edges(
        "validate_allocation",
        route_after_validation,
        {
            "passed": "build_final_output",
            "failed": "validation_failed",
        },
    )

    graph.add_edge("build_final_output", END)
    graph.add_edge("validation_failed", END)

    return graph.compile()


def run_decision_graph(
    campaign_input: CampaignInput,
    strategy_brief: str = "",
) -> AllocationPlan:
    graph = build_decision_graph()

    result = graph.invoke(
        {
            "campaign_input": campaign_input,
            "strategy_brief": strategy_brief,
        }
    )

    return result["allocation_plan"]
