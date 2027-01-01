"""Synthetic scored-input checks. No project references or model calls."""

from copy import deepcopy

import pytest

from backend.infrastructure.eval import v13_scored_inputs as scoring
from backend.infrastructure.eval.v13_stats import Unit

BINDING = {
    k: k.encode().hex().ljust(64, "0")[:64] for k in ("protocol", "roster", "reference", "scorer")
}


def documents():
    return {
        arm: dict(
            version="v1.3",
            dataset="synthetic",
            task="Q",
            scope="numeric_qa",
            kind="scored_counts",
            arm=arm,
            binding=dict(BINDING),
            items=[dict(key="q", status="success", hits=1, predictions=0)],
        )
        for arm in ("Q6", "Q4")
    }


def run(docs, task="Q"):
    return scoring.compare_scored(
        task, [Unit("q", ("p",))], docs, dataset="synthetic", binding=BINDING, seed=1
    )


def test_success_failure_and_absence_have_different_meanings():
    docs = documents()
    assert run(docs)["difference"] == 0
    docs["Q4"]["items"][0].update(status="failed", hits=0, error="timeout")
    r = run(docs)
    assert r["difference"] == 1 and r["failures"] == [0, 1] and r["references"] == 1
    docs["Q4"]["items"][0]["status"] = "unrun"
    with pytest.raises(ValueError, match="unrun"):
        run(docs)
    docs["Q4"]["items"] = []
    with pytest.raises(ValueError, match="unrun"):
        run(docs)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", "v1.1"),
        ("dataset", "other"),
        ("task", "E"),
        ("scope", "paper_retrieval"),
        ("kind", "retrieval_coverage"),
        ("arm", "S3"),
    ],
)
def test_reject_cross_version_or_wrong_scope(key, value):
    docs = documents()
    docs["Q4"][key] = value
    with pytest.raises(ValueError, match="metadata"):
        run(docs)


@pytest.mark.parametrize("key", list(BINDING))
def test_reject_mismatched_bound_input(key):
    docs = documents()
    docs["Q4"]["binding"][key] = "a" * 64
    with pytest.raises(ValueError, match="binding"):
        run(docs)


def test_reject_missing_binding_or_non_digest():
    with pytest.raises(ValueError, match="binding"):
        scoring.compare_scored(
            "Q", [Unit("q", ("p",))], documents(), dataset="synthetic", binding={}, seed=1
        )
    docs = documents()
    docs["Q4"]["binding"]["scorer"] = ""
    with pytest.raises(ValueError, match="binding"):
        run(docs)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "failed", "hits": 1, "error": "timeout"},
        {"status": "failed", "hits": 0},
        {"status": "success", "hits": True},
        {"status": "success", "hits": float("nan")},
        {"status": "success", "hits": 2},
    ],
)
def test_reject_invalid_count_or_failure(change):
    docs = documents()
    docs["Q4"]["items"][0].update(change)
    with pytest.raises(ValueError):
        run(docs)


def test_reject_duplicate_or_extra_items_and_legacy_arm():
    docs = documents()
    docs["Q4"]["items"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        run(docs)
    docs = documents()
    docs["Q4"]["items"].append(dict(key="x", status="success", hits=1, predictions=0))
    with pytest.raises(ValueError, match="unrun"):
        run(docs)
    docs = documents()
    docs["S3"] = docs.pop("Q4")
    with pytest.raises(ValueError, match="arm"):
        run(docs)


@pytest.mark.parametrize(
    "task,scope,arms", [("E", "full_paper", ("E1-PDF", "E1-MD")), ("G", "full_paper", ("G3", "G2"))]
)
def test_full_paper_task_requires_full_paper_scope(task, scope, arms):
    docs = {arm: deepcopy(doc) for arm, doc in zip(arms, documents().values(), strict=True)}
    for arm, doc in docs.items():
        doc.update(arm=arm, task=task, scope=scope)
        doc["items"][0].update(hits=0)
    assert run(docs, task)["difference"] == 0
    docs[arms[0]]["scope"] = "single_target"
    with pytest.raises(ValueError, match="metadata"):
        run(docs, task)


def test_question_credit_preserved():
    docs = documents()
    docs["Q4"]["items"][0]["hits"] = 0.5
    assert run(docs)["difference"] == 0.5
