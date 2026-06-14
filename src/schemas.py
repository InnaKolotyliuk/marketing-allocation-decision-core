from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


Platform = Literal["Meta", "Google", "TikTok"]
CampaignType = Literal["prospecting", "retargeting", "brand"]
Trend = Literal["rising", "flat", "declining"]
Action = Literal["scale", "hold", "reduce", "pause"]
RiskFlag = Literal["volatility", "platform_concentration", "below_min_spend"]
StrategyDirection = Literal["increase", "decrease", "protect", "avoid"]
StrategyStrength = Literal["low", "medium", "high"]
StrategyMetric = Literal[
    "roas",
    "cpa",
    "conversion_volume",
    "saturation",
    "new_customer_acquisition",
    "retention",
    "margin",
    "brand_awareness",
]


class Campaign(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    campaign_id: str
    platform: Platform
    campaign_type: CampaignType = "prospecting"
    current_weekly_spend: int = Field(ge=0)
    roas: float = Field(ge=0)
    roas_trend: Trend = Field(alias="4_week_roas_trend")
    cpa: float | None = Field(default=None, ge=0)
    conversion_volume: int | None = Field(default=None, ge=0)
    audience_saturation_signal: float = Field(ge=0, le=1)
    platform_level_budget_cap: int = Field(ge=0)
    min_viable_spend: int = Field(ge=0)


class CampaignInput(BaseModel):
    total_weekly_budget: int = Field(gt=0)
    campaigns: list[Campaign]


class Allocation(BaseModel):
    campaign_id: str
    recommended_spend: int = Field(ge=0)
    delta_vs_current: int
    action: Action
    opportunity_cost_note: str
    risk_flags: list[RiskFlag]
    rationale: str


class StrategyPriority(BaseModel):
    """
    A soft or hard strategic instruction extracted from the brief.

    The LLM may describe what the business wants, but deterministic allocator
    code decides how strongly supported priorities affect scores and scale
    multipliers. Exact budget dollars never come from this model.
    """

    platform: Platform | None = None
    campaign_type: CampaignType | None = None
    metric: StrategyMetric | None = None
    direction: StrategyDirection
    strength: StrategyStrength = "medium"
    hard_constraint: bool = False
    reason: str


class StrategyConfig(BaseModel):
    total_weekly_budget: int | None = Field(default=None, gt=0)
    cpa_no_scale_threshold: float = 50.0
    block_declining_scale: bool = True
    enforce_min_viable_spend: bool = True
    priorities: list[StrategyPriority] = Field(default_factory=list)
    unsupported_guidance: list[str] = Field(default_factory=list)


class StrategyInsights(BaseModel):
    priorities: list[str]
    constraints: list[str]
    conflicts: list[str]
    allocation_guidance: list[str]


class StrategyInterpretation(BaseModel):
    config: StrategyConfig
    insights: StrategyInsights
    

class Summary(BaseModel):
    concentration_score: float = Field(ge=0)
    concentration_warning: bool
    alternative_diversified_allocation: list[Allocation] | None = None
    total_allocated: int
    unresolved_conflicts: list[str]
    unsupported_strategy_guidance: list[str] = Field(default_factory=list)


class AllocationPlan(BaseModel):
    allocations: list[Allocation]
    summary: Summary


class ExpectedCampaignOutput(BaseModel):
    action: Action
    target_spend: int = Field(ge=0)
    expected_risk_flags: list[RiskFlag]


class EvalCase(BaseModel):
    eval_case_id: str
    description: str
    total_budget: int = Field(gt=0)
    input_campaigns: list[Campaign]
    ground_truth_output: dict[str, ExpectedCampaignOutput]


class CampaignEvalResult(BaseModel):
    campaign_id: str
    predicted_spend: int
    target_spend: int
    spend_within_10pct: bool
    predicted_action: Action
    expected_action: Action
    action_match: bool
    predicted_risk_flags: list[RiskFlag]
    expected_risk_flags: list[RiskFlag]
    risk_flag_recall: float


class EvalCaseResult(BaseModel):
    eval_case_id: str
    total_budget_valid: bool
    allocation_accuracy: float
    action_accuracy: float
    average_risk_flag_recall: float
    campaign_results: list[CampaignEvalResult]


class EvalReport(BaseModel):
    cases: list[EvalCaseResult]
    average_allocation_accuracy: float
    average_action_accuracy: float
    average_risk_flag_recall: float
    all_total_budgets_valid: bool    
