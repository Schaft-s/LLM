from src.hybrid_rag.search import fuse_rankings, route


def test_rrf_rewards_agreement():
    ranked, scores = fuse_rankings([["a", "b"], ["c", "b"]])
    assert ranked[0] == "b"
    assert scores["b"] > scores["a"]


def test_router_disambiguates_math_without_hiding_gardening():
    terms = ["root", "roots", "plant", "orchid"]
    assert not route("What is the square root of 81?", terms)
    assert route("The roots of my orchid are rotting", terms)
    assert route("Plant spacing: square root of area?", terms)
