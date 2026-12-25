import pytest

from lineguard.config import SimulatorConfig
from lineguard.tracking.evaluate import count_identity_switches, evaluate_scenario, scenarios


def test_identity_switches_on_a_hand_made_history() -> None:
    history = [{0: 10}, {0: 10, 1: 11}, {0: 10, 1: 12}, {1: 12, 2: 10}, {1: 12}]
    # part 1 changes from track 11 to 12; track 10 is reused for part 2
    assert count_identity_switches(history) == 2


def test_clean_history_has_no_switches() -> None:
    assert count_identity_switches([{0: 0}, {}, {0: 0, 1: 1}]) == 0


def test_scenarios_cover_nominal_drift_and_jitter() -> None:
    assert list(scenarios(200, seed=0)) == ["nominal", "full_drift", "max_jitter"]


def test_short_nominal_scenario_is_perfect() -> None:
    config: SimulatorConfig = scenarios(4, seed=0)["nominal"]
    result = evaluate_scenario("nominal", config)
    assert result.n_parts == 4
    assert result.triggered_ids == [0, 1, 2, 3]
    assert result.matched_gt_ids == [0, 1, 2, 3]
    assert result.identity_switches == 0
    assert result.quad_iou_min > 0.9
    assert result.angle_error_max_deg == pytest.approx(0.0, abs=0.5)
