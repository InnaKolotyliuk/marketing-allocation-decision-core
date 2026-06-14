import json
from pathlib import Path

from src.graph import run_decision_graph
from src.schemas import CampaignInput
from src.evaluator import run_eval


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"


def load_strategy_brief() -> str:
    path = DATA_DIR / "strategy_brief.txt"
    return path.read_text(encoding="utf-8")


def load_campaign_input() -> CampaignInput:
    path = DATA_DIR / "campaigns.json"
    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    return CampaignInput.model_validate(raw_data)


def main() -> None:
    campaign_input = load_campaign_input()
    strategy_brief = load_strategy_brief()
    allocation_plan = run_decision_graph(
        campaign_input=campaign_input,
        strategy_brief=strategy_brief,
    )

    OUTPUTS_DIR.mkdir(exist_ok=True)
    output_path = OUTPUTS_DIR / "allocation_plan.json"

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            allocation_plan.model_dump(by_alias=True),
            f,
            indent=2,
        )

    print(f"Loaded {len(campaign_input.campaigns)} campaigns")
    print(f"Total budget: {campaign_input.total_weekly_budget}")
    print(f"Allocated: {allocation_plan.summary.total_allocated}")
    print(f"Concentration score: {allocation_plan.summary.concentration_score}")
    print(f"Wrote: {output_path}")

    eval_report = run_eval(
        eval_path=DATA_DIR / "historical_eval_cases.json",
        output_path=OUTPUTS_DIR / "eval_results.json",
    )

    print("Eval:")
    print(f"  allocation accuracy: {eval_report.average_allocation_accuracy}")
    print(f"  action accuracy: {eval_report.average_action_accuracy}")
    print(f"  risk flag recall: {eval_report.average_risk_flag_recall}")
    print(f"  all total budgets valid: {eval_report.all_total_budgets_valid}")


if __name__ == "__main__":
    main()