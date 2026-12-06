import random

from src.data.preference import effective_score, select_pair


def s(total, critical=False, truncated=False, loop=False, invented=False):
    return {
        "text": "x",
        "truncated": truncated,
        "checks": {"no_loop": not loop, "no_invented_experience": not invented},
        "judge": {"scores": {"critical_error": critical}, "total": total},
    }


def pick(samples, min_gap=2, min_chosen=4, seed=0):
    return select_pair(samples, min_gap, min_chosen, random.Random(seed))


def test_best_vs_worst():
    assert pick([s(5), s(7), s(3), s(6)]) == (1, 2)


def test_critical_ranks_below_everything():
    assert effective_score(s(8, critical=True)) == -1
    assert pick([s(6), s(8, critical=True), s(5)]) == (0, 1)


def test_ineligible_chosen_is_skipped():
    # the top-scored sample loops / is truncated / claims experience -> next best becomes chosen
    for bad in (s(8, loop=True), s(8, truncated=True), s(8, invented=True)):
        assert pick([bad, s(6), s(2)]) == (1, 2)


def test_ineligible_sample_can_be_rejected():
    assert pick([s(7), s(3, loop=True), s(5)]) == (0, 1)


def test_drop_reasons():
    assert pick([s(6), s(5), s(5)]) == "gap_below_min"
    assert pick([s(3), s(1), s(0)]) == "chosen_below_min"
    assert pick([s(7, critical=True), s(2, truncated=True)]) == "no_eligible_chosen"
    assert pick([s(7)]) == "too_few_judged"


def test_ties_are_seeded_random():
    samples = [s(7), s(7), s(2), s(2)]
    picks = {pick(samples, seed=k) for k in range(30)}
    assert picks <= {(0, 2), (0, 3), (1, 2), (1, 3)} and len(picks) > 1
    assert pick(samples, seed=3) == pick(samples, seed=3)
