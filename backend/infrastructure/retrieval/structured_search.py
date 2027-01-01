"""Locally bound retrieval service for structured snapshots."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from langchain_core.documents import Document

from backend.domain.chat import TaskType
from backend.domain.citation import Citation
from backend.domain.measurement_protocol import protocol_values, sample_state
from backend.domain.query_intent import split_publication_titles
from backend.infrastructure.ingestion.retrieval_corpus import file_sha
from backend.infrastructure.ingestion.structured_corpus import normalize
from backend.infrastructure.tools.record_lookup import CONDITION_TOKEN
from backend.workflows.research.contracts import RetrievedContext

from .bound_index_store import BoundHybridIndex
from .candidate_pages import bind_candidate_pages
from .loader import load_chunk_documents
from .pdf_pages import PDFPages
from .text_index import _BM25Index


def fuse(channels, limit=20):
    scores = Counter()
    documents = {}
    for docs in channels:
        seen = set()
        for rank, doc in enumerate(docs, 1):
            key = (doc.metadata.get("paper_id"), doc.metadata["chunk_id"])
            if key in seen:
                continue
            seen.add(key)
            documents.setdefault(key, doc)
            scores[key] += 1 / (60 + rank)
    return [
        Document(
            page_content=documents[key].page_content,
            metadata={**documents[key].metadata, "rrf": score, "retrieval_channel": "hybrid"},
        )
        for key, score in scores.most_common(limit)
    ]


def rerank(query, docs, predict):
    if not docs:
        return []
    scores = [float(s) for s in predict([(query, d.page_content) for d in docs])]
    if len(scores) != len(docs) or not all(math.isfinite(s) for s in scores):
        raise ValueError("nonfinite or missing rerank score")
    return [
        Document(page_content=d.page_content, metadata={**d.metadata, "reranker_score": score})
        for score, d in sorted(zip(scores, docs, strict=True), key=lambda p: -p[0])
    ]


def condition_mentions(text):
    """Literal unit-bearing mentions only. Never combine values into a measurement."""
    from decimal import Decimal

    normalized = normalize(text).replace("–", "-")
    normalized = re.sub(r"(\d+)\s*次(?:循环)?", r"\1 cycles ", normalized)
    normalized = re.sub(r"(\d)\s*C(?=[\u4e00-\u9fff])", r"\1 C ", normalized)
    values = {
        ("density", Decimal(m[1]) * 1000)
        for m in re.finditer(r"(?<![\d.+-])(\d+(?:\.\d+)?)\s*A/g\b", normalized)
    }
    for match in CONDITION_TOKEN.finditer(normalized):
        if match.start() and normalized[match.start() - 1] in "0123456789.+-":
            continue
        if match["low"] is not None:
            values.add(("voltage", Decimal(match["low"]), Decimal(match["high"])))
        else:
            values.update((k, Decimal(v)) for k, v in match.groupdict().items() if v is not None)
    state = sample_state(normalized)
    if state:
        values.add(("sample_state", state))
    protocol = protocol_values(normalized)
    for key, kind in (("c_rate", "rate"), ("cycle_number", "cycles"), ("temperature_C", "temp"), ("current_density_mA_g", "density")):
        values.update((kind, Decimal(str(x))) for x in protocol.get(key, ()))
    if len(protocol.get("voltage_low_V", ())) == len(protocol.get("voltage_high_V", ())) == 1:
        values.add(("voltage", Decimal(str(next(iter(protocol["voltage_low_V"])))),
                    Decimal(str(next(iter(protocol["voltage_high_V"]))))))
    for kind, pattern in (
        ("half", r"\bhalf[- ]cells?\b|半电池"),
        ("full", r"\bfull[- ]cells?\b|全电池"),
    ):
        if re.search(pattern, normalized, re.I):
            values.add(("cell", kind))
    for salt in re.findall(r"Na(?:PF6|ClO4|FSI|TFSI|BF4)(?![a-zA-Z0-9])", normalized):
        values.add(("salt", salt))
    return values


def search_query(query):
    """Expand unambiguous Chinese names for retrieval only, without rewriting the question."""
    text = normalize(query)
    aliases = {
        "碳包覆磷酸钒钠": "NVP/C Na3V2(PO4)3/C carbon-coated NVP",
        "磷酸钒钠": "NVP Na3V2(PO4)3",
        "氟磷酸钒钠": "NVPF Na3V2(PO4)2F3",
    }
    if re.search(r"(?:未|无|非|不含|没有)碳包覆", text):
        return text
    names = re.findall("|".join(sorted(aliases, key=len, reverse=True)), text)
    extras = [aliases[name] for name in dict.fromkeys(names)]
    return " ".join([text, *extras])


def sample_name(query):
    text = normalize(query)
    explicit = re.search(r"(?:\bsample\s+|样品\s*)([A-Za-z][A-Za-z0-9@./()+%′\x27-]*)", text, re.I)
    if explicit:
        return explicit[1].rstrip(".")
    text = re.sub(r"Na(?:PF6|ClO4|FSI|TFSI|BF4)", " ", text)
    match = re.search(r"(?<![A-Za-z0-9])(?:Na\d|[A-Z]{2})[A-Za-z0-9@./()+%′\x27-]*", text)
    return match[0].rstrip(".") if match else ""


def candidate_chunks(query, pages_by_sample):
    """Rank only original page chunks. Explicit sample labels may span words."""
    label = sample_name(query)
    explicit = re.search(r"(?:\bsample\s+|样品\s*)([^，,。;；?？\n]+)", query, re.I)
    if explicit:
        terms = explicit[1].split()
        # Prefer the complete label over a shorter material sharing its prefix.
        for end in range(min(12, len(terms)), 0, -1):
            name = " ".join(terms[:end])
            if name in pages_by_sample:
                label = name
                break
    pages = pages_by_sample.get(label)
    if not pages:
        return []
    return _BM25Index(pages, k1=1.5, b=0.75).search(query, top_k=5)


def compatible_context(query, text):
    """Allow a related sentence only as context, never infer a joint measurement."""
    _, query = split_publication_titles(query)
    if sample_state(query) == "ambiguous" or sample_state(text) == "ambiguous":
        return False
    name = sample_name(query)
    if not name or not re.search(
        r"(?<![a-zA-Z0-9@+./%-])" + re.escape(name) + r"(?![a-zA-Z0-9@+/%′\x27-]|\.[a-zA-Z0-9])",
        normalize(text),
    ):
        return False
    if ambiguous_scope(text, name):
        return False
    requested = condition_mentions(query)
    present = condition_mentions(text)
    kinds = {x[0] for x in requested}
    shared = {x for x in present if x[0] in kinds}
    return bool(shared) and shared <= requested and len({x[0] for x in present}) == len(present)


def ambiguous_scope(text, name):
    rest = normalize(text).replace(name, " ")
    rest = re.sub(r"Na(?:PF6|ClO4|FSI|TFSI|BF4)", " ", rest)
    return bool(
        re.search(
            r"\b(?:respectively|whereas|versus|compared|while|vs|another|both)\b|[;；]|分别|相比|对比|(?<![a-zA-Z0-9])(?:Na\d|[A-Z]{2,}|[A-Z]\d)",
            rest,
        )
    )


def metric_sentences(query, core):
    """Conservative single-sentence candidates, never join protocol fragments."""
    _, query = split_publication_titles(query)
    name = sample_name(query)
    requested = condition_mentions(query)
    if not name or not requested or ambiguous_scope(query, name):
        return
    for sentence in sentences(core):
        sentence = sentence.strip()
        text = normalize(sentence)
        if (
            len(sentence) > 500
            or not compatible_context(query, text)
            or not requested <= condition_mentions(text)
        ):
            continue
        if re.search(
            r"\[\d|\b(?:previous|reported by|et al|predicted|theoretical|simulated)\b", text, re.I
        ):
            continue
        if len(re.findall(r"\d\s*(?:%|mAh(?:/|[· ]?)g)", text)) != 1:
            continue
        if re.search(r"retention|保持率", query, re.I) and "%" not in text:
            continue
        if re.search(r"specific capacity|比容量", query, re.I) and "%" in text:
            continue
        if "%" in text and not re.search(r"retain|retention|保持率", text, re.I):
            continue
        if re.search(r"\d\s*(?:,|and|or|to|[-–])\s*\d+(?:\.\d+)?\s*(?:%|mAh|C\b|cycles)", text):
            continue
        yield sentence


def sentences(text):
    # Keep raw substrings. Never break an inline formula or a figure reference.
    from backend.infrastructure.ingestion.structured_corpus import _PROTECTED, _SENT

    bounds = [m.span() for m in _PROTECTED.finditer(text)]
    start = 0
    for match in _SENT.finditer(text):
        end = match.end()
        if any(a < end < b for a, b in bounds) or re.search(
            r"\b(?:Fig|Eq|Dr|vs|al|No)\.$", text[: match.start()], re.I
        ):
            continue
        yield text[start:end]
        start = end
    if text[start:]:
        yield text[start:]


def focus(text, query, maximum, length):
    if length(text) <= maximum:
        return text
    parts = list(sentences(text))
    terms = set(re.findall(r"[\w@/-]{3,}", normalize(query).lower()))
    wanted = condition_mentions(query)
    name = sample_name(query)
    retention = bool(re.search(r"retention|retained|保持率", query, re.I))

    def score(i):
        value = normalize(parts[i])
        metric = r"\d\s*%" if retention else r"\d\s*mA[· ]?h"
        return (
            8 * int(bool(re.search(metric, value)))
            + 4 * len(condition_mentions(value) & wanted)
            + 3 * int(bool(name and name in value))
            + len(terms.intersection(re.findall(r"[\w@/-]{3,}", value.lower())))
            + 2 * int(bool(re.search(r"\d\s*(?:%|mAh/g)", value)))
        )

    viable = [i for i, s in enumerate(parts) if s.strip() and length(s.strip()) <= maximum]
    if not viable:
        return ""
    first = last = max(viable, key=score)
    while True:
        options = [
            (a, b)
            for a, b in [(first - 1, last), (first, last + 1)]
            if a >= 0 and b < len(parts) and length("".join(parts[a : b + 1]).strip()) <= maximum
        ]
        if not options:
            return "".join(parts[first : last + 1]).strip()
        first, last = max(options, key=lambda ab: score(ab[0] if ab[0] < first else ab[1]))


def expand(db, docs, limit=5, *, query="", budget=4096, length=len):
    """Reserve space for each direct hit before adding individually sourced context."""
    if budget <= 0 or limit <= 0:
        raise ValueError("positive evidence budget and limit required")
    selected = []
    seen = set()
    for doc in docs:
        m = doc.metadata
        pid, key = m["paper_id"], m["parent_id"]
        identity = (pid, key, m.get("table_row"), m.get("panel_id"))
        if identity in seen:
            continue
        row = db.execute(
            "select kind,raw,items,related from parents where paper=? and id=?", (pid, key)
        ).fetchone()
        if (
            not row
            or row[0] != m["modality"]
            or not set(m["source_items"]) <= set(json.loads(row[2]))
        ):
            raise ValueError("child does not match parent")
        seen.add(identity)
        selected.append((m, row))
        if len(selected) == limit:
            break

    result = []
    pdf_pages = PDFPages()
    requested = condition_mentions(query)
    remaining = budget
    for rank, (m, row) in enumerate(selected):
        pid = m["paper_id"]
        label = ""
        if row[0] == "table":
            label = f"[row {m.get('table_row', '?')}, origin={m.get('data_origin', 'unresolved')}, verify source]\n"
        elif row[0] == "figure_caption":
            label = (
                "[qualitative only, no visual measurements] "
                + m.get("visual_description", "")
                + "\n"
            )
        flags = [f for f in m.get("review_flags", []) if f != "lexical_ligature_repaired"]
        if flags:
            label += f"[review: {', '.join(flags)}]\n"
        review = m.get("transcription")
        raw = review["after"] if review else m["raw_text"]
        # The top-ranked hit gets extra room. Return unused capacity to later hits.
        n = len(selected) - rank
        allocation = (
            remaining if n == 1 else remaining * (2 if rank == 0 else 1) // (n + int(rank == 0))
        )
        if rank == 0 and length(label + raw) <= budget // 2:
            allocation = max(allocation, length(label + raw))
        available = allocation - length(label)
        core = raw if length(label + raw) <= allocation else ""
        if not core and row[0] in ("text", "figure_caption"):
            core = focus(raw, query, available, length)
        if not core and length(label + raw) <= remaining and (not result or n == 1):
            core = raw
        if not core or length(label + core) > remaining:
            continue
        indices = list(m["source_items"])
        if not review and m.get("spans") and core != raw:
            start = raw.index(core)
            pos = 0
            indices = []
            for i, a, b in m["spans"]:
                if start < pos + b - a and pos < start + len(core):
                    indices.append(i)
                pos += b - a + 1
        pages = set()
        for i in indices:
            block = db.execute(
                "select page from blocks where paper=? and item=?", (pid, i)
            ).fetchone()
            if not block:
                raise ValueError("missing source object")
            pages.add(block[0])
        if review:
            pages.update(review["pages"])
        provenance = {}
        if row[0] == "text" and not review and len(pages) == 1:
            origin = next(iter(pages))
            quotes = pdf_pages.locate(m, core, origin)
            provenance = {
                "index_page": origin,
                "page_alignment": "pdf_text" if quotes else "index_only",
                "page_quotes": {str(n): quote for n, quote in quotes.items()},
            }
            if quotes:
                pages = set(quotes)
        status = "unassessed"
        if requested:
            status = "co_present" if requested <= condition_mentions(core) else "incomplete"
        result.append(
            Document(
                page_content=label + core,
                metadata={
                    **m,
                    **provenance,
                    "page": min(pages),
                    "context_pages": sorted(pages),
                    "context_items": indices,
                    "parent_pages": sorted(pages),
                    "condition_mentions": status,
                    "core_text": core,
                    "metric_candidates": list(metric_sentences(query, core))
                    if row[0] == "text" and not flags
                    else [],
                },
            )
        )
        remaining -= length(label + core)

    for doc in result:
        m = doc.metadata
        pid = m["paper_id"]
        row = next(r for x, r in selected if x["paper_id"] == pid and x["chunk_id"] == m["chunk_id"])
        if remaining <= 0:
            break
        linked = json.loads(row[3])[:2]
        nearby = [i for i in json.loads(row[2]) if i not in m["source_items"]]
        if requested and sample_name(query):
            nearby.extend(
                i
                for i, section in db.execute(
                    "select item,section from blocks where paper=? order by abs(item-?),item",
                    (pid, m["source_items"][0]),
                )
                if i not in m["source_items"]
                and not re.search(
                    r"(?i)\b(?:references?|acknowledgements?|acknowledgments?|bibliography)\b|参考文献|致谢",
                    section or "",
                )
            )
        # HTML stays in SQLite. A table row is independently sourced.
        if row[0] == "table" and not m.get("table_id") and "<table" not in row[1].lower():
            nearby = []
            if length(doc.page_content + "\n" + row[1]) - length(doc.page_content) <= remaining:
                old = length(doc.page_content)
                doc.page_content += "\n" + row[1]
                remaining -= length(doc.page_content) - old
        attached = 0
        for i in dict.fromkeys(linked + nearby):
            if attached >= 2 or remaining <= 0:
                break
            block = db.execute(
                "select page,raw_json from blocks where paper=? and item=?", (pid, i)
            ).fetchone()
            if not block:
                raise ValueError("missing source object")
            obj = json.loads(block[1])
            if obj.get("type", "text") != "text" or obj.get("text_level"):
                continue
            for sentence in sentences(obj.get("text", "")):
                if not sentence.strip() or sentence.strip() in doc.page_content:
                    continue
                if (requested or i not in linked) and not compatible_context(query, sentence):
                    continue
                quotes = pdf_pages.locate(m, sentence.strip(), block[0])
                related_pages = sorted(quotes) or [block[0]]
                marker = "–".join(map(str, related_pages))
                extra = f"\n[{pid} p.{marker} item {i}, context only] " + sentence.strip()
                delta = length(doc.page_content + extra) - length(doc.page_content)
                if delta > remaining:
                    continue
                doc.page_content += extra
                remaining -= delta
                m["context_pages"] = sorted(set(m["context_pages"]) | set(related_pages))
                for page, quote in quotes.items():
                    m.setdefault("page_quotes", {}).setdefault(str(page), quote)
                m["context_items"].append(i)
                attached += 1
                break
    return result


def source_citations(documents):
    """Keep table/figure IDs on their own source pages, never on related prose pages."""
    result = []
    for doc in documents:
        m = doc.metadata
        for page in m["context_pages"]:
            primary = page in m["parent_pages"]
            kind = m["modality"] if primary else "text"
            ids = {}
            if kind == "table":
                ids["table_id"] = (
                    m.get("table_id") or f"{m['paper_id']}:table:{m['source_items'][0]}"
                )
            elif kind == "figure_caption":
                ids["figure_group_id"] = m["figure_group_id"]
                ids["figure_id"] = m.get("figure_id") or None
                ids["numeric_use_allowed"] = False
                if m.get("panel_id"):
                    ids.update(
                        image_path=m.get("image_path"),
                        panel_id=m["panel_id"],
                        panel_label=m.get("panel_label"),
                        image_sha256=m["image_sha256"],
                        measurement_eligible=False,
                    )
            if kind == "table":
                ids["data_origin"] = m.get("data_origin")
                ids["measurement_eligible"] = False
            result.append(
                Citation(
                    paper_id=m["paper_id"],
                    source_name=m["source_name"],
                    page=page,
                    evidence_quote=m.get("page_quotes", {}).get(str(page)) if kind == "text" else None,
                    doi=m.get("doi"),
                    modality=kind,
                    chunk_id=m["chunk_id"],
                    **ids,
                )
            )
    return result


class LocalReranker:
    """Cross-encoder scores full child texts without the legacy 512-character slice."""

    def __init__(self, model):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not Path(model).is_dir():
            raise ValueError("local reranker path required")
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model, local_files_only=True)
            .to("cpu")
            .eval()
        )
        self.torch = torch

    def __call__(self, pairs):
        result = []
        with self.torch.inference_mode():
            for start in range(0, len(pairs), 4):
                batch = self.tokenizer(
                    pairs[start : start + 4], padding=True, truncation=False, return_tensors="pt"
                )
                if batch["input_ids"].shape[1] > self.model.config.max_position_embeddings - 2:
                    raise ValueError("reranker token limit exceeded")
                result.extend(self.model(**batch).logits.flatten().tolist())
        return result


class StructuredRetrieval:
    """Pass explicitly as a retrieval dependency. No configuration mutation or fallback."""

    def __init__(self, directory, predict, *, budget=4096, length=len, graph=None, hyde=None, api_manifest_sha256=None):
        self.hyde = hyde
        self.budget = budget
        self.length = length
        self.index = BoundHybridIndex(directory)
        corpus = Path(self.index.contract["corpus_manifest_path"])
        manifest = json.loads(corpus.read_bytes())
        if manifest.get("transform") != "structured_v1":
            raise ValueError("structured snapshot required")
        self.parents = corpus.with_name("parents.sqlite3")
        self.expected = manifest["artifacts_sha256"]["parents.sqlite3"]
        documents = load_chunk_documents(Path(self.index.contract["chunk_path"]))
        self.candidate_pages = bind_candidate_pages(
            graph, self.index.contract["corpus_manifest_sha256"], documents,
            api_manifest_sha256=api_manifest_sha256,
        )
        self.bm25 = _BM25Index(documents, k1=1.5, b=0.75)
        self.predict = predict

    def _channels(self, query, mode):
        channels = {}
        if mode != "bm25":
            for channel in (("dense",) if mode == "dense" else ("dense", "sparse")):
                channels[channel] = self.index.search(query, channel=channel, top_k=30)
        if mode != "dense":
            channels["bm25"] = self.bm25.search(query, top_k=30)
        return channels

    def retrieve(self, *, query, plan=None, mode=None):
        if mode not in (None, "hybrid", "dense", "bm25") or not query.strip():
            raise ValueError("expected a nonempty structured retrieval query")
        question = query.strip()
        query = search_query(question)
        if not query:
            raise ValueError("empty normalized query")
        channels = self._channels(query, mode)
        scope = getattr(plan, "understanding", None)
        # A corrective rewrite is a new search. Never replay stale intents on it.
        if scope and scope.resolved_query == question:
            seen = {query}
            for i, intent in enumerate(scope.intents[:3], 1):
                text = search_query(intent)
                if text and text not in seen:
                    seen.add(text)
                    for channel, docs in self._channels(text, mode).items():
                        channels[f"intent_{i}_{channel}"] = docs
            if mode != "bm25" and plan.task_type != TaskType.QUANTITATIVE:
                if scope.step_back_query:
                    channels["step_back"] = self.index.search(
                        scope.step_back_query, channel="dense", top_k=10
                    )
                if scope.allow_hyde and self.hyde:
                    expanded = self.hyde(question).strip()
                    if expanded and expanded != question and expanded not in seen:
                        channels["hyde"] = self.index.search(expanded, channel="dense", top_k=10)
        # Only corpus chunks reach RRF, reranking, expansion and generation.
        # Never treat a model proposal as an independent evidence document.
        if (
            mode in (None, "hybrid")
            and self.candidate_pages
            and (hints := candidate_chunks(query, self.candidate_pages))
        ):
            channels["candidate_pages"] = hints
        merged = fuse(channels.values())
        if len(channels) == 1:
            for doc in merged:
                doc.metadata["retrieval_channel"] = next(iter(channels))
        ranked = rerank(query, merged, self.predict) if self.predict is not None else merged
        if file_sha(self.parents) != self.expected:
            raise ValueError("parent catalog changed")
        with closing(
            sqlite3.connect(self.parents.as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            docs = expand(db, ranked, query=query, budget=self.budget, length=self.length)
        return RetrievedContext(
            documents=docs,
            citations=source_citations(docs),
            retrieved_by_tool={**channels, "rrf": merged, "reranked": ranked},
        )
