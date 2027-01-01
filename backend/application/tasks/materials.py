"""Local research tools. Never mix model estimates with observations."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.infrastructure.graph.formula import parse_formula
from backend.infrastructure.ingestion.llm_extraction.schemas import (
    CANONICAL_UNITS,
    MeasurementRecord,
)

MODEL_DIR = Path("outputs/ml/structured-rc3")


class ModelUnavailableError(RuntimeError):
    """The requested prediction model has not passed release binding."""


class Conditions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)
    property: Literal["specific_capacity", "capacity_retention"]
    c_rate: float | None = Field(None, gt=0)
    cycle_number: int | None = Field(None, gt=0, strict=True)
    current_density_mA_g: float | None = Field(None, gt=0)
    voltage_low_V: float | None = None
    voltage_high_V: float | None = None
    temperature_C: float | None = Field(None, gt=-273.15)

    @model_validator(mode="after")
    def window(self):
        if (
            self.voltage_low_V is not None
            and self.voltage_high_V is not None
            and self.voltage_low_V >= self.voltage_high_V
        ):
            raise ValueError("电压下限必须小于上限")
        return self


class PredictionRequest(Conditions):
    formula: str = Field(min_length=1, max_length=120)


class ScreenRequest(Conditions):
    materials: list[str] = Field(default_factory=list, max_length=6)
    family: Literal["layered_oxide", "polyanion", "pba"] | None = None
    minimum: float = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=50)


@lru_cache(maxsize=2)
def _load(root, prop):
    from backend.infrastructure.ingestion.llm_extraction.pdf_input import (
        PDF_VERSION as CONTEXT_VERSION,
    )
    from backend.infrastructure.ingestion.llm_extraction.runner import POSTPROCESS_VERSION
    from backend.infrastructure.ingestion.llm_extraction.structured_input import DEFAULT_CORPUS
    from backend.infrastructure.ml.predictor import PropertyPredictor

    folder = root / MODEL_DIR / prop
    data = (folder / "model.pkl").read_bytes()
    pins = root / "config/property-models.json"
    if not pins.is_file():
        raise ModelUnavailableError("尚未批准正式预测模型版本")
    expected = json.loads(pins.read_bytes()).get(prop, {})
    if hashlib.sha256(data).hexdigest() != expected.get("model_sha256"):
        raise ModelUnavailableError("预测模型版本与已验证版本不一致")
    raw = (folder / "model_card.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected.get("card_sha256"):
        raise ModelUnavailableError("模型说明版本不一致")
    card = json.loads(raw)
    if (card.get("model_sha256") != expected["model_sha256"]
            or card.get("structured_manifest_sha256") != hashlib.sha256((DEFAULT_CORPUS / "manifest.json").read_bytes()).hexdigest()
            or card.get("postprocess_version") != POSTPROCESS_VERSION
            or card.get("structured_context_version") != CONTEXT_VERSION
            or card.get("task", {}).get("property") != prop
            or card.get("data_filter") != "grounded + plausible"
            or not card.get("sources")
            or not all(source.get("corpus_complete") is True for source in card["sources"])):
        raise ModelUnavailableError("预测模型与正式数据版本不一致")
    bundle = pickle.loads(data)
    return PropertyPredictor(bundle, prop), {
        c[3:] for c in bundle["columns"] if c.startswith("el_")
    }


def predict(root: Path, request: PredictionRequest):
    parsed = parse_formula(request.formula)
    if not parsed or "Na" not in parsed.composition or len(parsed.composition) < 2:
        raise ValueError("请输入可解析的含钠材料化学式")
    if request.property == "capacity_retention" and request.cycle_number is None:
        raise ValueError("预测容量保持率需要循环次数")
    try:
        model, elements = _load(root, request.property)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, EOFError, pickle.UnpicklingError) as exc:
        raise ModelUnavailableError("本地预测模型或版本说明缺失或不可用") from exc
    if set(parsed.composition) - elements:
        raise ValueError("化学式包含该模型未覆盖的元素")
    unit = CANONICAL_UNITS[request.property]
    record = MeasurementRecord(paper_id="prediction", value=0, unit=unit, **request.model_dump())
    result = model.predict(record)
    if result is None:
        raise ValueError("该输入无法生成有效预测")
    return dict(
        source="model",
        model=MODEL_DIR.name,
        unit=unit,
        value=result.value,
        low=result.low,
        high=result.high,
        conditions=request.model_dump(exclude_none=True),
        notice="探索性预测。缺失条件按训练流程补值，分位区间未经覆盖率保证。",
    )


def screen(catalog, request: ScreenRequest):
    g = catalog.snapshot
    unit = CANONICAL_UNITS[request.property]
    conditions = request.model_dump(
        include=set(Conditions.model_fields) - {"property"}, exclude_none=True
    )
    terms = [s.strip() for s in request.materials]
    if any(not s or len(s) > 120 for s in terms):
        raise ValueError("材料名称为空或过长")
    groups = {term: [] for term in terms or [""]}
    papers_by_material: dict[str, set[str]] = {}
    for mid, m in g.nodes.items():
        if m["_label"] != "Material" or (request.family and request.family != m.get("family")):
            continue
        names = {str(n) for n in [m.get("label"), m.get("formula"), m.get("canonical")] if n}
        for e in g.outgoing.get(mid, []):
            if e["relation"] != "HAS_MEASUREMENT":
                continue
            x = g.nodes[e["target"]]
            direct = x.get("data_origin") == "pdf_model" and x.get("model_row") is not None
            if (
                (not direct and x.get("grounding_status") != "pass")
                or x.get("property") != request.property
                or x.get("unit") != unit
            ):
                continue
            if any(
                x.get(k) is None or not math.isclose(x[k], v, rel_tol=1e-8)
                for k, v in conditions.items()
            ):
                continue
            if x["value"] < request.minimum or not math.isfinite(x["value"]):
                continue
            mention = x.get("material_mention") or m.get("label")
            quote = next(
                (
                    edge.get("quote")
                    for edge in g.outgoing.get(x["id"], [])
                    if edge["relation"] == "SUPPORTED_BY" and edge.get("quote")
                ),
                None,
            )
            if not quote and not direct:
                continue
            for term, rows in groups.items():
                if term and term not in names and term != str(mention):
                    continue
                if m.get("formula") and x.get("paper_id"):
                    papers_by_material.setdefault(m["formula"], set()).add(x["paper_id"])
                rows.append(
                    dict(
                        material=mention,
                        formula=m.get("formula"),
                        family=m.get("family"),
                        paper=x["paper_id"],
                        measurement=x["id"],
                        value=x["value"],
                        unit=unit,
                        evidence=quote or "",
                        **({"condition_recovery": json.loads(x["recovery_json"])["fields"]}
                           if x.get("recovery_json") else {}),
                        conditions={
                            k: x.get(k) for k in Conditions.model_fields if k != "property"
                        },
                    )
                )
    return dict(
        source="literature",
        # Count independent papers, not repeated measurements or multiple query aliases.
        reading_candidates=[
            dict(formula=formula, papers=len(papers), examples=sorted(papers)[:3])
            for formula, papers in sorted(
                papers_by_material.items(), key=lambda pair: (-len(pair[1]), pair[0])
            )
            if len(papers) >= 2
        ][:3],
        version=catalog.directory.name,
        groups=[
            dict(term=k, total=len(v), rows=sorted(v, key=lambda x: -x["value"])[: request.limit])
            for k, v in groups.items()
        ],
        notice="不同条件的数值不可直接比较。",
    )
