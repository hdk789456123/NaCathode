"""Check contamination and pairing errors without the A archives."""

from copy import deepcopy

import pytest

from scripts.check_v13_stage7_dev import check_pair


@pytest.fixture
def arms():
    rows = {}
    for group in ("Q2", "Q4", "Q5", "Q6"):
        graph = group in ("Q5", "Q6")
        channels = dict(dense=30, bm25=30, rrf=20, reranked=20)
        if group != "Q2":
            channels["sparse"] = 30
        rows[group] = dict(
            group=group,
            question_id="q",
            passed=True,
            channels=channels,
            ranked=list(range(20)),
            text_pages=[1],
            plan="quantitative_query",
            graph_query_attempted=graph,
            graph_rag=0,
            graph_evidence=[],
            sources=[dict(paper="p", method="template:source_record_lookup")] if graph else [],
            projection={"status": "bound"} if group == "Q6" else None,
        )
    check_pair(rows, "q", "p")
    return rows


@pytest.mark.parametrize("field", ["candidate_pages", "graph_query"])
def test_hidden_graph_channel_even_without_hits(arms, field):
    arms["Q4"]["channels"][field] = 0
    with pytest.raises(ValueError, match="graph channel"):
        check_pair(arms, "q", "p")


def test_wrong_source_on_both_arms(arms):
    with pytest.raises(ValueError, match="source mismatch"):
        check_pair(arms, "q", "another")


def test_wrong_question(arms):
    arms["Q2"]["question_id"] = "another"
    with pytest.raises(ValueError, match="wrong row"):
        check_pair(arms, "q", "p")


def test_unequal_evidence(arms):
    arms["Q6"]["text_pages"].append(2)
    with pytest.raises(ValueError, match="different graph inputs"):
        check_pair(arms, "q", "p")


def test_no_projection_in_control(arms):
    arms["Q5"] = deepcopy(arms["Q6"])
    arms["Q5"]["group"] = "Q5"
    with pytest.raises(ValueError, match="Q5 projection"):
        check_pair(arms, "q", "p")


def test_missing_arm(arms):
    del arms["Q6"]
    with pytest.raises(ValueError, match="missing arm"):
        check_pair(arms, "q", "p")
