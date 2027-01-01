"""Synthetic business routes through the real services and a temporary bound catalog."""

import csv
import io
import json
import xml.etree.ElementTree as ET

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config.settings import AppSettings
from backend.infrastructure.graph.catalog import Catalog


@pytest.fixture
def business(tmp_path):
    directory = tmp_path / "synthetic-g3"
    directory.mkdir()
    nodes = [
        dict(
            id="Material:m",
            _label="Material",
            label="NaCoO2",
            formula="NaCoO2",
            family="layered_oxide",
        ),
        dict(
            id="Measurement:x",
            _label="Measurement",
            property="specific_capacity",
            value=112.5,
            unit="mAh/g",
            c_rate=1,
            paper_id="synthetic-p",
            material_mention="sample A",
            model_row=1,
            data_origin="pdf_model",
            source_record_json=json.dumps({"raw": "=SUM(1,2)"}),
        ),
        dict(id="Evidence:e", _label="Evidence", chunk_id="synthetic-c1"),
        dict(id="Publication:p", _label="Publication", title="Synthetic paper"),
    ]
    edges = [
        dict(source="Material:m", target="Measurement:x", relation="HAS_MEASUREMENT"),
        dict(
            source="Measurement:x",
            target="Evidence:e",
            relation="SUPPORTED_BY",
            quote="Synthetic capacity 112.5 mAh/g at 1C",
        ),
        dict(source="Evidence:e", target="Publication:p", relation="FROM"),
    ]
    for kind, rows in [("nodes", nodes), ("edges", edges)]:
        (directory / f"{kind}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    app = create_app(AppSettings(_env_file=None, project_root=tmp_path, api_auth_enabled=False))
    # Only the expensive release-file checks are replaced. Route DI, service and
    # Catalog use this synthetic snapshot. This does not test real release binding.
    container = app.state.container
    container.release_binding = {"graph_manifest_sha256": "synthetic"}
    container.catalog = Catalog(directory)
    return app, TestClient(app), directory


def test_graph_export_and_materials_share_measurement_and_provenance(business):
    _, client, _ = business
    graph = client.get("/graph/data", params={"q": "synthetic-p", "refresh": True})
    assert graph.status_code == 200
    assert graph.json()["version"] == "synthetic-g3" and graph.json()["origin"] == "snapshot"
    assert {n["id"] for n in graph.json()["nodes"]} == {
        "Material:m",
        "Measurement:x",
        "Evidence:e",
        "Publication:p",
    }
    xml = client.get("/graph/export")
    assert xml.status_code == 200
    parsed = ET.fromstring(xml.text)
    assert len(parsed.findall(".//{*}node")) == 4 and len(parsed.findall(".//{*}edge")) == 3
    jsonl = client.get("/export/jsonl")
    table = client.get("/export/csv")
    assert jsonl.status_code == table.status_code == 200
    j = json.loads(jsonl.content)
    c = list(csv.DictReader(io.StringIO(table.text)))
    assert len(c) == 1 and c[0]["id"] == j["id"] == "Measurement:x"
    assert j["material_ids"] == ["Material:m"] and j["snapshot_version"] == "synthetic-g3"
    assert c[0]["raw"] == "'=SUM(1,2)"
    assert all("attachment;" in r.headers["content-disposition"] for r in [xml, jsonl, table])
    response = client.post(
        "/tasks/materials",
        json={"property": "specific_capacity", "materials": ["sample A"], "c_rate": 1},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "literature" and data["version"] == "synthetic-g3"
    assert data["groups"][0]["total"] == 1
    r = data["groups"][0]["rows"][0]
    assert r["measurement"] == j["id"] and r["paper"] == j["paper_id"]
    assert r["evidence"] == "Synthetic capacity 112.5 mAh/g at 1C"
    assert r["value"] == 112.5 and r["unit"] == "mAh/g"


@pytest.mark.parametrize("missing", ["nodes.jsonl", "edges.jsonl"])
@pytest.mark.parametrize(
    "endpoint", ["/graph/data", "/graph/export", "/export/csv", "/export/jsonl", "/tasks/materials"]
)
def test_missing_bound_files_are_unavailable_without_preview_fallback(business, missing, endpoint):
    _, client, directory = business
    (directory / missing).unlink()
    (directory / "extraction_preview.jsonl").write_text('{"paper_id":"old-preview"}')
    response = (
        client.post(endpoint, json={"property": "specific_capacity"})
        if endpoint.startswith("/tasks")
        else client.get(endpoint)
    )
    assert response.status_code == 503
    assert "old-preview" not in response.text


def test_materials_condition_mismatch_is_empty_result(business):
    _, client, _ = business
    for field, value in [("c_rate", 2), ("temperature_C", 25)]:
        response = client.post(
            "/tasks/materials", json={"property": "specific_capacity", field: value}
        )
        assert response.status_code == 200 and response.json()["groups"][0]["total"] == 0


def test_no_model_does_not_turn_into_experimental_prediction(business):
    _, client, _ = business
    response = client.post(
        "/tasks/predict", json={"property": "specific_capacity", "formula": "NaCoO2"}
    )
    assert response.status_code == 503
    assert "模型" in response.json()["detail"] and "value" not in response.json()


def test_model_file_without_release_pin_is_unavailable(business, tmp_path):
    _, client, _ = business
    folder = tmp_path / "outputs/ml/structured-rc3/specific_capacity"
    folder.mkdir(parents=True)
    (folder / "model.pkl").write_bytes(b"development-only")
    response = client.post(
        "/tasks/predict", json={"property": "specific_capacity", "formula": "NaCoO2"}
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "尚未批准正式预测模型版本"


def test_model_hash_mismatch_is_unavailable_but_invalid_formula_is_client_error(business, tmp_path):
    _, client, _ = business
    folder = tmp_path / "outputs/ml/structured-rc3/specific_capacity"
    folder.mkdir(parents=True)
    (folder / "model.pkl").write_bytes(b"development-only")
    config = tmp_path / "config"
    config.mkdir(exist_ok=True)
    (config / "property-models.json").write_text('{"specific_capacity": {"model_sha256": "wrong"}}')
    valid = client.post(
        "/tasks/predict", json={"property": "specific_capacity", "formula": "NaCoO2"}
    )
    invalid = client.post(
        "/tasks/predict", json={"property": "specific_capacity", "formula": "not-a-formula"}
    )
    assert valid.status_code == 503
    assert invalid.status_code == 422


@pytest.mark.parametrize("endpoint", ["/tasks/materials", "/tasks/predict"])
def test_material_and_prediction_reject_invalid_conditions(business, endpoint):
    _, client, _ = business
    payload = {"property": "specific_capacity", "voltage_low_V": 4, "voltage_high_V": 3}
    if endpoint.endswith("predict"):
        payload["formula"] = "NaCoO2"
    assert client.post(endpoint, json=payload).status_code == 422


def test_disabled_graph_is_distinct_from_no_matching_materials(business):
    app, client, _ = business
    app.state.container.catalog = None
    assert (
        client.post("/tasks/materials", json={"property": "specific_capacity"}).status_code == 503
    )


def test_release_binding_failure_precedes_all_business_tools(business):
    app, client, _ = business
    del app.state.container.release_binding
    for endpoint in [
        "/graph/data",
        "/graph/export",
        "/export/csv",
        "/export/jsonl",
        "/tasks/materials",
        "/tasks/predict",
    ]:
        response = (
            client.get(endpoint)
            if not endpoint.startswith("/tasks")
            else client.post(
                endpoint,
                json={"property": "specific_capacity", "formula": "NaCoO2"}
                if endpoint.endswith("predict")
                else {"property": "specific_capacity"},
            )
        )
        assert response.status_code == 503 and "历史数据" in response.json()["detail"]


def test_retention_api_requires_cycles_before_loading_a_model(business):
    _, client, _ = business
    payload = {"property": "capacity_retention", "formula": "NaCoO2"}
    missing = client.post("/tasks/predict", json=payload)
    assert missing.status_code == 422 and "循环次数" in missing.json()["detail"]
    assert client.post("/tasks/predict", json={**payload, "cycle_number": 100}).status_code == 503


def test_invalid_model_registry_is_unavailable(business, tmp_path):
    _, client, _ = business
    folder = tmp_path / "outputs/ml/structured-rc3/specific_capacity"
    folder.mkdir(parents=True)
    (folder / "model.pkl").write_bytes(b"development-only")
    config = tmp_path / "config"
    config.mkdir(exist_ok=True)
    (config / "property-models.json").write_text("{")
    response = client.post(
        "/tasks/predict", json={"property": "specific_capacity", "formula": "NaCoO2"}
    )
    assert response.status_code == 503 and "value" not in response.json()


@pytest.mark.parametrize(
    ("prop", "unit"), [("specific_capacity", "mAh/g"), ("capacity_retention", "%")]
)
def test_prediction_with_temporary_synthetic_bundle(business, tmp_path, monkeypatch, prop, unit):
    """Exercise the real loader, feature conversion and response without deploying a model."""
    import hashlib
    import pickle

    import pandas as pd
    from sklearn.dummy import DummyRegressor

    from backend.application.tasks.materials import MODEL_DIR, _load
    from backend.infrastructure.ingestion.llm_extraction import pdf_input, runner, structured_input

    _, client, _ = business
    corpus = tmp_path / "synthetic-corpus"
    corpus.mkdir()
    monkeypatch.setattr(structured_input, "DEFAULT_CORPUS", corpus)
    (corpus / "manifest.json").write_bytes(b"{}")
    folder = tmp_path / MODEL_DIR / prop
    folder.mkdir(parents=True)
    X = pd.DataFrame([dict(el_Na=0.25, el_Co=0.25, el_O=0.5, log_cycle_number=2.0)])
    models = {
        k: DummyRegressor(strategy="constant", constant=value).fit(X, [60.0])
        for k, value in [("p10", 75.0), ("p50", 60.0), ("p90", 45.0)]
    }
    raw = pickle.dumps(dict(columns=list(X), medians=X.median(), models=models))
    (folder / "model.pkl").write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    card = dict(
        model_sha256=digest,
        structured_manifest_sha256=hashlib.sha256(b"{}").hexdigest(),
        postprocess_version=runner.POSTPROCESS_VERSION,
        structured_context_version=pdf_input.PDF_VERSION,
        task=dict(property=prop),
        data_filter="grounded + plausible",
        sources=[dict(corpus_complete=True)],
    )
    metadata = json.dumps(card).encode()
    (folder / "model_card.json").write_bytes(metadata)
    config = tmp_path / "config"
    config.mkdir(exist_ok=True)
    registry = {prop: dict(model_sha256=digest, card_sha256=hashlib.sha256(metadata).hexdigest())}
    (config / "property-models.json").write_text(json.dumps(registry))
    try:
        resp = client.post(
            "/tasks/predict", json=dict(property=prop, formula="NaCoO2", cycle_number=100)
        )
        assert resp.status_code == 200, resp.text
        hit = resp.json()
        assert (hit["source"], hit["unit"]) == ("model", unit)
        assert (hit["low"], hit["value"], hit["high"]) == (45.0, 60.0, 75.0)
        assert hit["conditions"]["cycle_number"] == 100
    finally:
        _load.cache_clear()
