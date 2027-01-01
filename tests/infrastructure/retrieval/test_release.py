import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from backend.api.deps import get_research_chat_service, get_tasks_service
from backend.infrastructure.retrieval import release as r


def test_missing_release_blocks_api_before_construction():
    class NotReady:
        @property
        def release_binding(self):
            raise ValueError("stale")

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=NotReady())))
    for dependency in (get_research_chat_service, get_tasks_service):
        with pytest.raises(HTTPException) as error:
            dependency(request)
        assert error.value.status_code == 503
    with pytest.raises(ValueError, match="full structured"):
        r.require_release(None)


def test_release_rejects_wrong_corpus_graph_or_modified_parent(tmp_path, monkeypatch):
    corpus, index, graph = (tmp_path / name for name in ("corpus", "index", "graph"))
    for path in (corpus, index, graph):
        path.mkdir()
    monkeypatch.setattr(r, "DEFAULT_CORPUS", corpus)

    def files(path, names):
        for name in names:
            (path / name).write_text(name)
        return {name: r.file_sha(path / name) for name in names}

    outputs = files(corpus, ["parents.sqlite3", "chunk_preview.jsonl"])
    source = corpus / "manifest.json"
    source.write_text(json.dumps(dict(transform="structured_v1", chunks=1, artifacts_sha256=outputs)))
    contract = dict(corpus_manifest_path=str(source), corpus_manifest_sha256=r.file_sha(source),
                    chunk_path=str(corpus / "chunk_preview.jsonl"), total_chunks=1,
                    chunk_file_sha256=outputs["chunk_preview.jsonl"])
    (index / "contract.json").write_text(json.dumps(contract))
    (index / "manifest.json").write_text(json.dumps(dict(
        schema="bound_hybrid_index_v1", status="complete", encoding_dir=str(index),
        encoding_contract_sha256=r.json_sha(contract))))
    record = dict(structured_manifest_sha256=r.file_sha(source),
                  structured_context_version=r.CONTEXT_VERSION, postprocess_version=r.POSTPROCESS_VERSION,
                  corpus_complete=True, grounded_only=True,
                  output_sha256=files(graph, ["nodes.jsonl", "edges.jsonl"]))
    (graph / "manifest.json").write_text(json.dumps(record))
    assert r.require_release(index, graph)["structured_manifest_sha256"] == r.file_sha(source)
    direct = dict(grounded_only=False, measurement_policy="pdf_direct", measurements_pdf=3)
    (graph / "manifest.json").write_text(json.dumps(record | direct))
    assert r.require_release(index, graph)["structured_manifest_sha256"] == r.file_sha(source)
    for change in (direct | dict(measurements_pdf=0), direct | dict(grounded_only=True),
                   direct | dict(measurement_policy="unknown"), dict(corpus_complete=False), dict(structured_manifest_sha256="old"),
                   dict(grounded_only=False), dict(postprocess_version="old")):
        (graph / "manifest.json").write_text(json.dumps(record | change))
        with pytest.raises(ValueError, match="Graph"):
            r.require_release(index, graph)
    (corpus / "parents.sqlite3").write_text("changed")
    with pytest.raises(ValueError, match="artifact"):
        r.require_release(index)
    source.write_text("{}")
    with pytest.raises(ValueError, match="not bound"):
        r.require_release(index)



def test_container_cannot_dispatch_to_historical_search(tmp_path):
    from backend.config.containers import Container
    from backend.config.settings import AppSettings

    container = Container(AppSettings(_env_file=None, project_root=tmp_path))
    with pytest.raises(ValueError, match="structured index"):
        container.retrieval_service.retrieve(query="capacity", plan=None)


def test_formal_workflow_stops_before_planning_and_graph_access(tmp_path):
    from backend.config.containers import Container
    from backend.config.settings import AppSettings

    container = Container(AppSettings(_env_file=None, project_root=tmp_path))
    container.checkpointer_factory = SimpleNamespace(build=lambda: None)
    assert container.catalog is None
    workflow = container.research_workflow
    with pytest.raises(ValueError, match="structured index"):
        workflow.invoke_state(None)
    with pytest.raises(ValueError, match="structured index"):
        next(workflow.stream(None))


def test_stale_graph_cannot_be_viewed_or_exported():
    from backend.api.deps import get_export_service, get_graph_service

    class Stale:
        @property
        def release_binding(self):
            raise ValueError("old graph")

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=Stale())))
    for dep in (get_graph_service, get_export_service):
        with pytest.raises(HTTPException) as error:
            dep(request)
        assert error.value.status_code == 503


def test_api_exception_is_pinned_and_checks_every_eligible_paper(tmp_path):
    graph = tmp_path / "graph"
    config = tmp_path / "config"
    processed = tmp_path / "data/processed"
    for path in (graph, config, processed):
        path.mkdir(parents=True)
    excluded = {"P2": "b" * 64}
    path = config / "pdf-extraction-exclusions.json"
    path.write_text(json.dumps(excluded))
    registry = processed / "corpus_registry.jsonl"

    def write_papers(names):
        registry.write_text("".join(json.dumps(dict(
            paper_id=pid, sha256=sha * 64, parse_status="done", screen_label="cathode_research"
        )) + "\n" for pid, sha in names))

    papers = [("P1", "a"), ("P2", "b")]
    write_papers(papers)
    nodes = graph / "nodes.jsonl"
    nodes.write_text('{"_label":"Publication","_key":"P1"}\n'
                     '{"_label":"Measurement","paper_id":"P1","data_origin":"pdf_model"}\n')
    runtime = SimpleNamespace(project_root=tmp_path, graph_v2_dir=graph,
                              api_graph_pin=("graph", r.file_sha(path)))
    binding = dict(index_manifest_sha256="index")
    record = dict(excluded=excluded, measurement_policy="pdf_direct", corpus_complete=False,
                  measurements_pdf=1, **binding)

    def check(**changes):
        return r._check_api_coverage(runtime, record | changes, "graph", binding)

    assert check() == dict(eligible=2, included=1, excluded=["P2"], corpus_complete=False)
    for change in (dict(excluded={}), dict(index_manifest_sha256="old"),
                   dict(measurements_pdf=2), dict(corpus_complete=True)):
        with pytest.raises(ValueError, match="Graph"):
            check(**change)
    with pytest.raises(ValueError, match="manifest"):
        r._check_api_coverage(runtime, record, "other", binding)
    write_papers(papers + [("P3", "c")])
    with pytest.raises(ValueError, match="coverage"):
        check()
    write_papers([("P1", "a"), ("P2", "c")])
    with pytest.raises(ValueError, match="registered"):
        check()
    write_papers(papers)
    nodes.write_text(nodes.read_text().replace('"paper_id":"P1"', '"paper_id":"P2"'))
    with pytest.raises(ValueError, match="outside"):
        check()
    path.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        check()
