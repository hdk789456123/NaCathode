from __future__ import annotations

import csv
import json
from unittest.mock import Mock

import pytest

from backend.application.export.service import ExportService


def service_for(*records):
    source = Mock()
    source.records.side_effect = lambda: iter(records)
    return ExportService(source)


def test_jsonl_streams_measurements_with_provenance():
    rows = [{"paper_id": "p1", "evidence": "原文"}, {"paper_id": "p2"}]
    assert [json.loads(chunk) for chunk in service_for(*rows).export_jsonl()] == rows


def test_csv_includes_later_fields_and_nested_values():
    service = service_for({"paper_id": "p1"}, {"paper_id": "p2", "formulas": ["NaFePO4"]})
    first, second = csv.DictReader(service.export_csv())
    assert first == {"paper_id": "p1", "formulas": ""}
    assert json.loads(second["formulas"]) == ["NaFePO4"]


@pytest.mark.parametrize("text", ["=HYPERLINK(1)", "-10", " \t@SUM(1,2)", "+1"])
def test_csv_escapes_formula_like_cells(text):
    row = next(csv.DictReader(service_for({"note": text}).export_csv()))
    assert row["note"] == "'" + text


@pytest.mark.parametrize("method", ["export_csv", "export_jsonl"])
def test_unbound_catalog_fails_before_streaming(method):
    with pytest.raises(FileNotFoundError, match="Measurement"):
        getattr(ExportService(None), method)()


def test_empty_catalog_has_no_csv_header():
    with pytest.raises(ValueError, match="为空"):
        service_for().export_csv()
