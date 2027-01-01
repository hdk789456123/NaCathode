from __future__ import annotations

from pydantic import BaseModel, Field


class GraphNode(BaseModel):
    id: str
    label: str
    type: str
    color: str
    degree: int = 0
    details: dict[str, str] | None = None


class GraphLink(BaseModel):
    source: str
    target: str
    relation: str = ""


class GraphData(BaseModel):
    version: str | None = None
    origin: str | None = None
    nodes: list[GraphNode] = Field(default_factory=list)
    links: list[GraphLink] = Field(default_factory=list)
