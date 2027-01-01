import csv
import io
import json

import pytest
from pydantic import ValidationError

from backend.application.export.service import ExportService
from backend.application.graph.service import GraphService
from backend.application.tasks.materials import (
    MODEL_DIR,
    ModelUnavailableError,
    PredictionRequest,
    ScreenRequest,
    predict,
    screen,
)
from backend.infrastructure.graph.catalog import Catalog


@pytest.fixture
def catalog(tmp_path):
    nodes = [
        dict(id="Material:m", _label="Material", label="NaCoO2", family="layered_oxide"),
        dict(
            id="Measurement:x",
            _label="Measurement",
            property="specific_capacity",
            value=112.5,
            unit="mAh/g",
            c_rate=1,
            paper_id="P0101",
            grounding_status="pass",
        ),
        dict(id="Evidence:e", _label="Evidence", chunk_id="c1"),
        dict(id="Publication:p", _label="Publication", title="Example"),
    ]
    edges = [
        dict(source="Material:m", target="Measurement:x", relation="HAS_MEASUREMENT"),
        dict(
            source="Measurement:x",
            target="Evidence:e",
            relation="SUPPORTED_BY",
            quote="112.5 mAh/g at 1C",
        ),
        dict(source="Evidence:e", target="Publication:p", relation="FROM"),
    ]
    for name, rows in [("nodes", nodes), ("edges", edges)]:
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return Catalog(tmp_path)


def test_bound_graph_service_and_exports(catalog, tmp_path):
    service = GraphService(catalog)
    view = service.get_graph_data(q="P0101")
    assert len(view.nodes) == 4 and len(view.links) == 3
    assert not service.get_graph_data(q="absent").nodes
    assert "SUPPORTED_BY" in service.export_graphml()
    export = ExportService(catalog)
    json_row = json.loads(b"".join(export.export_jsonl()))
    csv_row = next(csv.DictReader(io.StringIO("".join(export.export_csv()))))
    assert csv_row["id"] == json_row["id"] == "Measurement:x"
    assert json_row["material_ids"] == ["Material:m"]


def test_graph_reader_binds_only_valid_pairs(catalog):
    class Reader:
        measurement = "x"

        def read(self, query, params):
            assert "$q" in query and params == {"q": "p0101"}
            return [dict(material="m", measurement=self.measurement)]

    catalog.reader = Reader()
    assert catalog.get_graph_data(q="P0101").origin == "Neo4j"
    catalog.reader.measurement = "missing"
    assert catalog.get_graph_data(q="P0101").origin == "snapshot"


def test_screen_requires_matching_conditions_and_quoted_source(catalog):
    def counts(**kwargs):
        req = ScreenRequest(property="specific_capacity", materials=["NaCoO2", "NaCO2"], **kwargs)
        return [g["total"] for g in screen(catalog, req)["groups"]]

    assert counts(c_rate=1) == [1, 0]
    assert counts(c_rate=2) == [0, 0]
    assert counts(temperature_C=25) == [0, 0]
    assert counts(minimum=113) == [0, 0]
    catalog.snapshot.outgoing["Measurement:x"][0].pop("quote")
    assert counts() == [0, 0]


def test_reading_candidates_count_distinct_papers(catalog):
    graph = catalog.snapshot
    graph.nodes["Material:m"]["formula"] = "NaCoO2"
    request = ScreenRequest(property="specific_capacity")
    graph.outgoing["Material:m"].append({"relation": "HAS_MEASUREMENT", "target": "Measurement:y"})
    graph.nodes["Measurement:y"] = dict(graph.nodes["Measurement:x"], id="Measurement:y")
    graph.outgoing["Measurement:y"] = graph.outgoing["Measurement:x"]
    assert not screen(catalog, request)["reading_candidates"]
    graph.nodes["Measurement:y"]["paper_id"] = "P2000"
    assert screen(catalog, request)["reading_candidates"] == [
        {"formula": "NaCoO2", "papers": 2, "examples": ["P0101", "P2000"]}
    ]


def test_prediction_checks_constraints_and_model_before_loading(tmp_path):
    with pytest.raises(ValidationError):
        ScreenRequest(property="specific_capacity", voltage_low_V=4, voltage_high_V=3)
    with pytest.raises(ValueError, match="循环次数"):
        predict(tmp_path, PredictionRequest(property="capacity_retention", formula="NaCoO2"))
    model = tmp_path / MODEL_DIR / "specific_capacity/model.pkl"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"invalid")
    with pytest.raises(ModelUnavailableError, match="尚未批准正式预测模型版本"):
        predict(tmp_path, PredictionRequest(property="specific_capacity", formula="NaCoO2"))
    (tmp_path / "config").mkdir()
    (tmp_path / "config/property-models.json").write_text("{}")
    with pytest.raises(ModelUnavailableError, match="预测模型版本与已验证版本不一致"):
        predict(tmp_path, PredictionRequest(property="specific_capacity", formula="NaCoO2"))


def test_snapshot_uses_neo4j_measurement_order_before_limit(catalog, monkeypatch):
    pairs = [("Material:m", f"Measurement:{i:02}") for i in reversed(range(20))]
    monkeypatch.setattr(catalog, "_local_pairs", lambda q: iter(pairs))
    selected, origin = catalog._pairs("")
    assert origin == "snapshot"
    assert selected == sorted(pairs)[:14]


def test_pdf_samples_sharing_composition_remain_separate(catalog):
    g = catalog.snapshot
    g.nodes["Material:m"]["mentions"] = ["NFM-950", "NFM-1000"]
    x = g.nodes["Measurement:x"]
    x.update(data_origin="pdf_model", material_mention="NFM-950", model_row=1)
    g.nodes["Measurement:y"] = dict(x, id="Measurement:y", material_mention="NFM-1000")
    g.outgoing["Material:m"].append(dict(relation="HAS_MEASUREMENT", target="Measurement:y"))
    g.outgoing["Measurement:y"] = g.outgoing["Measurement:x"]
    assert list(catalog._local_pairs("nfm-950")) == [("Material:m", "Measurement:x")]
    assert len(list(catalog._local_pairs("nacoo2"))) == 2
    req = ScreenRequest(property="specific_capacity", materials=["NFM-950", "NFM-1000"])
    assert [r["total"] for r in screen(catalog, req)["groups"]] == [1, 1]

    g.nodes["Measurement:y"]["material_mention"] = "Na0.67NFM-950"
    g.source_samples["NFM-950"] = {"Measurement:x"}
    assert list(catalog._local_pairs("nfm-950")) == [("Material:m", "Measurement:x")]
    assert len(list(catalog._local_pairs("nfm-95"))) == 2
