"""Guard the outcome-maturity boundary of the new selection policy."""
import numpy as np

from src.improvement_validation import choose_on_mature, mature_days, score


def small_protocol():
    return {"days": [2, 3, 4], "rounds": [64, 128], "rank_weights": [.5],
            "yeti_weights": [0, .1],
            "default": dict(family="bag", rank_rounds=128, point_rounds=128,
                            rank_weight=.5, yeti_rounds=128, yeti_weight=0)}


def test_full_day_embargo():
    assert mature_days(2, [2, 3, 4]) == []
    assert mature_days(3, [2, 3, 4]) == []
    assert mature_days(4, [2, 3, 4]) == [2]
    assert mature_days(8, [2, 3, 4]) == [2, 3, 4]


def test_no_mature_labels_uses_default_without_outcome_access():
    def forbidden(*args):
        raise AssertionError("No OOF outcome or prediction may be requested")
    protocol = small_protocol()
    for day in (2, 3):
        result = choose_on_mature(day, protocol, {}, forbidden, forbidden)
        assert result["selected"] == protocol["default"]
        assert result["tuning_days"] == []


def test_d4_only_reads_d2_and_ties_keep_strict_without_yeti():
    requested = []
    values = {name: np.ones((3, 2)) for name in ("cat_ir", "cat_weighted", "bag_cat_ir", "bag_cat_weighted", "yeti")}
    def source(day):
        requested.append(day)
        assert day == 2
        return values
    def metric(day):
        requested.append(day)
        assert day == 2
        return lambda scores: 0.3
    strict = dict(rank_rounds=128, point_rounds=64, rank_weight=.5)
    result = choose_on_mature(4, small_protocol(), strict, source, metric)
    assert requested == [2, 2]
    assert result["selected"]["family"] == "strict"
    assert result["selected"]["yeti_weight"] == 0
    assert result["selected"]["point_rounds"] == 64


def test_zero_weight_does_not_read_yeti_scores():
    protocol = small_protocol()
    values = {"bag_cat_ir": np.array([[2., 4.], [3., 5.]]),
              "bag_cat_weighted": np.array([[0., 2.], [1., 3.]])}
    result = score(values, protocol["default"], protocol)
    np.testing.assert_array_equal(result, [3., 4.])
