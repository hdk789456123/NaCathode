from decimal import Decimal

from scripts.v14_followup import normalized, numbers, routes


def test_numbers_do_not_count_substrings():
    assert numbers("68.80, 167.5, 501 or 67.50.") == {
        Decimal("68.8"),
        Decimal("167.5"),
        501,
        Decimal("67.5"),
    }
    assert 67 not in numbers("67.50")
    assert normalized("AB–NM ") == normalized("ab-NM")


def test_routes_do_not_double_count_paper_in_graph_and_text():
    assert routes(
        [dict(doc=True, graph=True, hit=True), dict(doc=True, graph=False, hit=False)]
    ) == {"both": {"n": 1, "hits": 1}, "docs": {"n": 1, "hits": 0}}
