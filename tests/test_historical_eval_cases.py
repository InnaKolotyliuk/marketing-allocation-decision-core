from pathlib import Path

from src.evaluator import evaluate_cases, load_eval_cases


ROOT = Path(__file__).resolve().parents[1]


def test_historical_eval_cases_match_expected_strategy_behavior() -> None:
    eval_cases = load_eval_cases(ROOT / "data" / "historical_eval_cases.json")

    report = evaluate_cases(eval_cases)

    assert report.all_total_budgets_valid
    assert report.average_allocation_accuracy == 1.0
    assert report.average_action_accuracy == 1.0
    assert report.average_risk_flag_recall == 1.0


def test_each_historical_campaign_matches_expected_action_spend_and_risks() -> None:
    eval_cases = load_eval_cases(ROOT / "data" / "historical_eval_cases.json")

    report = evaluate_cases(eval_cases)

    for case_result in report.cases:
        assert case_result.total_budget_valid, case_result.eval_case_id

        for campaign_result in case_result.campaign_results:
            assert campaign_result.spend_within_10pct, (
                case_result.eval_case_id,
                campaign_result.campaign_id,
                campaign_result.predicted_spend,
                campaign_result.target_spend,
            )
            assert campaign_result.action_match, (
                case_result.eval_case_id,
                campaign_result.campaign_id,
                campaign_result.predicted_action,
                campaign_result.expected_action,
            )
            assert set(campaign_result.expected_risk_flags).issubset(
                campaign_result.predicted_risk_flags
            ), (
                case_result.eval_case_id,
                campaign_result.campaign_id,
                campaign_result.predicted_risk_flags,
                campaign_result.expected_risk_flags,
            )
