import pytest

from src.eval.pairwise_judge import combine_orders, order_stats, sign_test_p, win_stats


@pytest.mark.parametrize(
    "v_xy,v_yx,expected",
    [
        ("A", "B", "X"),  # X wins in both orders
        ("B", "A", "Y"),
        ("A", "tie", "X"),
        ("tie", "A", "Y"),
        ("A", "A", "tie"),  # position bias: first answer wins both times -> no signal
        ("tie", "tie", "tie"),
    ],
)
def test_combine_orders(v_xy, v_yx, expected):
    assert combine_orders(v_xy, v_yx) == expected


def test_win_stats_counts_and_rate():
    w = win_stats(["X"] * 6 + ["tie"] * 2 + ["Y"] * 2, n_boot=500)
    assert (w["wins"], w["ties"], w["losses"]) == (6, 2, 2)
    assert w["win_rate"] == pytest.approx(0.7)
    assert w["ci95"][0] <= 0.7 <= w["ci95"][1]


def test_sign_test():
    assert sign_test_p(5, 0) == pytest.approx(0.0625)
    assert sign_test_p(3, 3) == pytest.approx(1.0)
    assert sign_test_p(0, 0) == 1.0


def test_order_stats():
    rows = [
        {"verdict_xy": {"winner": "A"}, "verdict_yx": {"winner": "B"}},  # consistent
        {"verdict_xy": {"winner": "A"}, "verdict_yx": {"winner": "A"}},  # first-position bias
    ]
    st = order_stats(rows)
    assert st["order_consistency"] == 0.5
    assert st["first_position_rate"] == 0.75
