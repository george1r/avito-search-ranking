import json

import numpy as np
import pytest

from src.forward_validation import PROTOCOL_PATH, choose, settings_grid


@pytest.fixture
def protocol():
    return json.loads(PROTOCOL_PATH.read_text())


@pytest.mark.parametrize("day", [2, 3])
def test_warmup_never_reads_validation_labels(day, protocol):
    def unavailable(fold):
        pytest.fail(f"Read an immature fold {fold} at day {day}")

    choice, mature = choose(day, protocol, unavailable)
    assert mature == []
    assert choice == protocol["default"]


def test_joint_choice_uses_day_two_only_at_start_of_day_four(protocol):
    calls = []
    winner = (256, 64, 0.25)

    def curve(day):
        calls.append(day)
        return {s: float(s == winner) for s in settings_grid(protocol)}

    choice, mature = choose(4, protocol, curve)
    assert calls == mature == [2]
    assert choice == dict(rank_rounds=256, point_rounds=64, rank_weight=0.25)


def test_future_origin_weights_inner_days_equally_and_breaks_ties(protocol):
    a, b = (64, 64, 0.5), (256, 128, 0.75)
    curves = {d: dict.fromkeys(settings_grid(protocol), 0.0) for d in [2, 3, 4]}
    curves[2][b] = 0.75
    for day in curves:
        curves[day][a] = 0.25
    choice, mature = choose(8, protocol, curves.__getitem__)
    assert mature == [2, 3, 4]
    assert choice == dict(rank_rounds=64, point_rounds=64, rank_weight=0.5)


def test_invalid_inner_score_cannot_select_a_model(protocol):
    curve = dict.fromkeys(settings_grid(protocol), 0.5)
    curve[(64, 64, 0.5)] = np.nan
    with pytest.raises(ValueError, match="Missing inner score"):
        choose(4, protocol, lambda day: curve)
