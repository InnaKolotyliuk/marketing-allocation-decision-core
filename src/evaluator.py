import json
from pathlib import Path

from src.allocator import allocate_budget
from src.schemas import (
    CampaignEvalResult,
    CampaignInput,
    EvalCase,
    EvalCaseResult,
    EvalReport,
)


def load_eval_cases(path: Path) -> list[EvalCase]:
    raw_cases = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(raw_case) for raw_case in raw_cases]


def evaluate_cases(eval_cases: list[EvalCase]) -> EvalReport:
    case_results = [evaluate_case(eval_case) for eval_case in eval_cases]

    return EvalReport(
        cases=case_results,
        average_allocation_accuracy=average(
            case.allocation_accuracy for case in case_results
        ),
        average_action_accuracy=average(
            case.action_accuracy for case in case_results
        ),
        average_risk_flag_recall=average(
            case.average_risk_flag_recall for case in case_results
        ),
        all_total_budgets_valid=all(case.total_budget_valid for case in case_results),
    )


def evaluate_case(eval_case: EvalCase) -> EvalCaseResult:
    campaign_input = CampaignInput(
        total_weekly_budget=eval_case.total_budget,
        campaigns=eval_case.input_campaigns,
    )

    allocation_plan = allocate_budget(campaign_input)

    predictions_by_id = {
        allocation.campaign_id: allocation
        for allocation in allocation_plan.allocations
    }

    campaign_results: list[CampaignEvalResult] = []

    for campaign_id, expected in eval_case.ground_truth_output.items():
        predicted = predictions_by_id[campaign_id]

        spend_within_10pct = is_within_10_percent(
            predicted=recommended_spend_to_float(predicted.recommended_spend),
            target=recommended_spend_to_float(expected.target_spend),
        )

        action_match = predicted.action == expected.action

        risk_recall = calculate_risk_flag_recall(
            predicted_flags=set(predicted.risk_flags),
            expected_flags=set(expected.expected_risk_flags),
        )

        campaign_results.append(
            CampaignEvalResult(
                campaign_id=campaign_id,
                predicted_spend=predicted.recommended_spend,
                target_spend=expected.target_spend,
                spend_within_10pct=spend_within_10pct,
                predicted_action=predicted.action,
                expected_action=expected.action,
                action_match=action_match,
                predicted_risk_flags=predicted.risk_flags,
                expected_risk_flags=expected.expected_risk_flags,
                risk_flag_recall=risk_recall,
            )
        )

    return EvalCaseResult(
        eval_case_id=eval_case.eval_case_id,
        total_budget_valid=allocation_plan.summary.total_allocated == eval_case.total_budget,
        allocation_accuracy=average(
            result.spend_within_10pct for result in campaign_results
        ),
        action_accuracy=average(
            result.action_match for result in campaign_results
        ),
        average_risk_flag_recall=average(
            result.risk_flag_recall for result in campaign_results
        ),
        campaign_results=campaign_results,
    )


def is_within_10_percent(predicted: float, target: float) -> bool:
    if target == 0:
        return predicted == 0

    lower_bound = target * 0.9
    upper_bound = target * 1.1

    return lower_bound <= predicted <= upper_bound


def calculate_risk_flag_recall(
    predicted_flags: set[str],
    expected_flags: set[str],
) -> float:
    if not expected_flags:
        return 1.0

    return len(predicted_flags & expected_flags) / len(expected_flags)


def average(values) -> float:
    values = list(values)

    if not values:
        return 0.0

    return round(sum(float(value) for value in values) / len(values), 4)


def recommended_spend_to_float(value: int) -> float:
    return float(value)


def run_eval(eval_path: Path, output_path: Path) -> EvalReport:
    eval_cases = load_eval_cases(eval_path)
    report = evaluate_cases(eval_cases)

    output_path.parent.mkdir(exist_ok=True)

    output_path.write_text(
        json.dumps(report.model_dump(), indent=2),
        encoding="utf-8",
    )

    return report