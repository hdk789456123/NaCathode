from types import SimpleNamespace

from backend.infrastructure.eval.v13_conditions import bind_conditions

QUERY = (
    'In "Example", what is the absolute difference in reported capacity retention for A '
    "between the measurement at 0.5C, after 50 cycles and the measurement at 1C, after 100 cycles?"
)


def record(mid, rate, cycles, value, **extra):
    meta = dict(
        retrieval_channel="graph_query",
        property="capacity_retention",
        unit="%",
        material_mention="A",
        source_title="Example",
        paper_id="p",
        page=3,
        measurement_id=mid,
        evidence_quote="reported",
        c_rate=rate,
        cycle_number=cycles,
        value=value,
    )
    return SimpleNamespace(metadata={**meta, **extra})


def test_difference_is_order_independent_and_in_percentage_points():
    first = record("a", 0.5, 50, 90.1)
    second = record("b", 1, 100, 80.5)
    answer = bind_conditions(QUERY, [second, first, first])
    assert answer["value"] == 9.6
    assert answer["unit"] == "percentage points"
    assert [r["id"] for r in answer["records"]] == ["a", "b"]


def test_never_pool_conditions_or_pick_among_conflicting_rows():
    first = record("a", 0.5, 50, 90.1)
    second = record("b", 1, 100, 80.5)
    assert bind_conditions(QUERY, [first, second, record("c", 1, 100, 33)])["status"] == "ambiguous"
    assert (
        bind_conditions(QUERY, [record("a", 1, 50, 90), record("b", 0.5, 100, 80)])["status"]
        == "missing"
    )
    for key, value in (
        ("unit", "mAh/g"),
        ("material_mention", "AB"),
        ("source_title", "Another"),
        ("page", None),
        ("evidence_quote", ""),
        ("retrieval_channel", "text"),
    ):
        assert (
            bind_conditions(QUERY, [first, record("b", 1, 100, 80, **{key: value})])["status"]
            == "missing"
        )
    assert (
        bind_conditions(QUERY, [first, record("b", 1, 100, 80, paper_id="q")])["status"]
        == "incompatible_sources"
    )
    assert bind_conditions(QUERY, [first, record("b", 1, 100, float("nan"))])["status"] == "missing"
