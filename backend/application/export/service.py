from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from dataclasses import dataclass

from backend.infrastructure.graph.catalog import Catalog

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@")


def _escape_csv_cell(value: object) -> object:
    if not isinstance(value, str):
        return value
    if value.lstrip(" \t\r\n").startswith(_CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


@dataclass(slots=True)
class ExportService:
    catalog: Catalog | None

    def _source(self) -> Catalog:
        if self.catalog is None:
            raise FileNotFoundError("未配置 Measurement 图谱")
        return self.catalog

    def export_jsonl(self) -> Iterator[bytes]:
        records = self._source().records()
        return ((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in records)

    def export_csv(self) -> Iterator[str]:
        source = self._source()
        fieldnames: list[str] = []
        seen: set[str] = set()
        valid_count = 0
        for record in source.records():
            valid_count += 1
            for key in record:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)

        if valid_count == 0:
            raise ValueError("抽取记录为空。")

        def _generate() -> Iterator[str]:
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            yield buffer.getvalue()
            buffer.seek(0)
            buffer.truncate(0)

            for record in source.records():
                normalized: dict[str, object] = {}
                for key in fieldnames:
                    value = record.get(key)
                    if isinstance(value, (list, dict)):
                        normalized[key] = _escape_csv_cell(json.dumps(value, ensure_ascii=False))
                    else:
                        normalized[key] = _escape_csv_cell(value)
                writer.writerow(normalized)
                yield buffer.getvalue()
                buffer.seek(0)
                buffer.truncate(0)

        return _generate()
