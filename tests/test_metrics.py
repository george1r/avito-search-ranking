import math
import numpy as np
import pytest
from src.metrics import RankingMetric


def reference(groups, items, y, scores, k):
    values = []
    for group in set(groups):
        idx = [i for i, g in enumerate(groups) if g == group]
        def gain(order):
            return sum(y[i] / math.log2(pos + 2) for pos, i in enumerate(order[:k]))
        ideal = gain(sorted(idx, key=lambda i: -y[i]))
        if ideal:
            values.append(gain(sorted(idx, key=lambda i: (-scores[i], items[i]))) / ideal)
    return sum(values) / len(values) if values else float("nan")


@pytest.mark.parametrize("y,s", [
    ([3,1,0],[3,1,0]), ([3,1,0],[0,1,3]), ([0,0],[1,0]),
    ([3],[0]), ([1,0,3,1],[0,2,1,3]), ([0]*10+[3],list(range(11,0,-1))),
    ([0,1,3],[1,1,1]), ([1,3,0,1,0,3],[1,1,0,2,0,2])])
def test_examples(y,s):
    items = ["2","10","001"] + [str(i) for i in range(3, len(y))]
    items = items[:len(y)]
    groups = ["q"] * len(y)
    actual = RankingMetric(groups, items, y)(s)
    expected = reference(groups, items, y, s, 10)
    np.testing.assert_allclose(actual, expected)


def test_tie_breaks_lexically_and_macro_weight():
    g = ["b","a","b","a","z","a"]; i = ["2","2","10","1","1","10"]
    y = [0,1,3,0,0,3]; s = [1]*6
    m = RankingMetric(g,i,y)
    assert list(np.array(i)[m.order(s)]) == ["1","10","2","10","2","1"]
    assert m(s) == pytest.approx(reference(g,i,y,s,10))


def test_random_against_independent_reference():
    rng = np.random.default_rng(42)
    for k in (1,3,5,10):
        g = rng.choice(list("abcdef"), 500)
        i = [str(x) for x in range(len(g))]
        y, s = rng.choice([0,1,3],len(g)), rng.integers(0,5,len(g))
        assert RankingMetric(g,i,y,k)(s) == pytest.approx(reference(g,i,y,s,k))
