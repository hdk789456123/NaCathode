from copy import deepcopy

import numpy as np
import pytest

from backend.infrastructure.eval import dev_v13 as dev
from scripts.run_v13_material_dev import summarize
from scripts.run_v13_vision_dev import metrics


def test_pool_seal_excludes_old_gold_and_shared_sources():
    a = dict(
        pool="A", reason="", paper_id="a", cluster="a", doi_key="d", title_key="t", pdf_sha256="s"
    )
    b = dict(
        pool="B", reason="", paper_id="b", cluster="b", doi_key="x", title_key="y", pdf_sha256="z"
    )
    assert set(dev.allowlist([a, b], set())) == {"a"}
    with pytest.raises(ValueError):
        dev.allowlist([a, b], {"a"})
    for k in ("cluster", "doi_key", "title_key", "pdf_sha256"):
        with pytest.raises(ValueError):
            dev.allowlist([a, dict(b, **{k: a[k]})], set())


def test_compositions_and_replicate_samples_stay_together():
    rows = [
        dict(id=str(i), paper="A", sample=s, elements=dev.composition(f))
        for i, (s, f) in enumerate(
            [
                ("x", "P2-Na2/3MnO2"),
                ("y", "Na0.67MnO2"),
                ("z", "Na2Mn3O6"),
                ("z", "NaMnO2"),
                ("other", "NaFeO2"),
            ]
        )
    ]
    groups = dev.composition_groups(rows)
    assert len(set(groups[:4])) == 1 and groups[4] != groups[0]
    assert dev.composition("NaxMnO2") is None


def test_feature_dictionary_is_training_only_and_does_not_use_targets():
    pytest.importorskip("xgboost")
    from scripts.run_v13_prediction_dev import training_inputs

    cond = dict.fromkeys(dev.FIELDS, None)
    data = [
        dict(elements={k: 1.0}, y=y, before=cond, after=cond, cell="half")
        for k, y in [("el_Fe", 220), ("el_V", 100)]
    ]
    x, cols = training_inputs(data, [0])["after"]["joint"]
    assert "el_V" not in cols and "y" not in cols and x[1, 0] == 0
    data[1]["y"] = -999
    np.testing.assert_equal(x, training_inputs(data, [0])["after"]["joint"][0])


def test_unmeasured_temperature_never_matches_a_numeric_stratum():
    cond = dict.fromkeys(dev.FIELDS, None)
    cond.update(c_rate=1, voltage_low_V=2, voltage_high_V=4, cycle_number=1, temperature_C=25)
    row = dict(
        id="1",
        paper="a",
        sample="s",
        material="x",
        page=1,
        property="specific_capacity",
        cell="half",
        family="layered_oxide",
        phase="P2",
        y=10,
        after=cond,
        changes={},
    )
    second = deepcopy(row)
    second["after"]["voltage_high_V"] = 4.3
    assert len(summarize([row, second], "voltage")["matched"]) == 1
    second["after"]["temperature_C"] = None
    second["changes"] = {"temperature_label": {"value": "room_temperature"}}
    assert not summarize([row, second], "voltage")["matched"]


def test_gallery_metrics_use_all_relevant_items_and_full_rank():
    scores = metrics(list("abcdef"), ["a", "f"])
    assert scores["recall1"] == scores["recall5"] == 0.5
    assert scores["mrr"] == 1 and 0 < scores["ndcg5"] < 1
    assert metrics(list("abcdef"), ["f"])["mrr"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        metrics(["a", "a"], ["a"])
    with pytest.raises(ValueError):
        metrics(["a"], ["x"])


def test_paper_rank_deduplicates_chunks_and_separates_graph_context():
    from scripts.score_v13_retrieval_dev import paper_score

    row = dict(
        ranked=[{"paper": p} for p in ("a", "a", "a", "b")],
        text_pages=[{"paper": "a"}],
        graph_evidence=[],
        sources=[{"paper": "b"}],
    )
    scores = paper_score(row, "b")
    assert scores["recall5"] == 1 and scores["mrr20"] == 0.5
    assert scores["text_context"] == 0 and scores["graph_context"] == 1
    assert scores["combined_context"] == 1
    assert not any(paper_score(row, "c").values())
