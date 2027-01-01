from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from backend.domain.graph import GraphData


class GraphCatalog(Protocol):
    def get_graph_data(self, *, refresh: bool, q: str) -> GraphData: ...

    def export_graphml(self) -> str: ...


@dataclass(slots=True)
class GraphService:
    catalog: GraphCatalog | None

    def _source(self) -> GraphCatalog:
        if self.catalog is None:
            raise FileNotFoundError("未配置 Measurement 图谱")
        return self.catalog

    def get_graph_data(self, *, refresh: bool = False, q: str = "") -> GraphData:
        return self._source().get_graph_data(refresh=refresh, q=q)

    def export_graphml(self) -> str:
        return self._source().export_graphml()
