"""Physical page provenance, independent of a paragraph's starting page."""

import hashlib
import json
import sqlite3
from contextlib import closing

import pytest
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.infrastructure.research.answering import AnswerService
from backend.infrastructure.retrieval.structured_search import expand, source_citations
from backend.workflows.research.contracts import RetrievedContext

FIRST = "The earlier sample lost 77.6% of its capacity during storage."
LAST = "After one thousand cycles the coated sample retained 77.6% capacity."


@pytest.fixture
def source(tmp_path):
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for content in (FIRST, LAST):
        page = writer.add_blank_page(width=600, height=500)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 20 300 Td ({content}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    path = tmp_path / "article.pdf"
    writer.write(str(path))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def retrieve(source, text, related="", budget=4096):
    path, digest = source
    m = dict(
        paper_id="a",
        chunk_id="child",
        parent_id="parent",
        source_name="paper",
        modality="text",
        source_items=[1],
        page=1,
        raw_text=text,
        original_source=str(path),
        source_sha256=digest,
    )
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table parents(id,paper,kind,raw,items,related)")
        db.execute("insert into parents values ('parent','a','text',?,'[1]','[2]')", (text,))
        db.execute("create table blocks(paper,item,page,section,raw_json)")
        for i, raw in enumerate([text, related], 1):
            db.execute(
                "insert into blocks values ('a',?,1,'Results',?)",
                (i, json.dumps({"type": "text", "text": raw})),
            )
        return expand(db, [Document(page_content=text, metadata=m)], budget=budget)[0]


def test_repeated_number_does_not_override_unique_wording(source):
    doc = retrieve(source, LAST)
    assert doc.metadata["page"] == 2
    assert doc.metadata["context_pages"] == doc.metadata["parent_pages"] == [2]
    assert [c.page for c in source_citations([doc])] == [2]
    assert retrieve(source, FIRST).metadata["context_pages"] == [1]


def test_cross_page_quotes_and_answer_provenance(source):
    raw = FIRST + " " + LAST
    doc = retrieve(source, raw)
    assert doc.page_content == raw
    assert doc.metadata["parent_pages"] == [1, 2]
    quotes = {c.page: c.evidence_quote for c in source_citations([doc])}
    assert FIRST in quotes[1] and LAST in quotes[2] and LAST not in quotes[1]
    answer = AnswerService(None, enable_llm=False)
    prompt = answer._format_text_evidence_block(doc, index=1)
    assert "page=1–2" in prompt and "p.2" in prompt and raw in prompt
    assert "p.1–2" in answer._fallback_key_performance_block(RetrievedContext(documents=[doc]))


def test_attached_sentence_gets_its_own_page(source):
    doc = retrieve(source, FIRST, LAST)
    assert "[a p.2 item 2, context only]" in doc.page_content
    assert doc.metadata["parent_pages"] == [1]
    assert doc.metadata["context_pages"] == [1, 2]
    assert source_citations([doc])[1].evidence_quote == LAST
    assert retrieve(source, FIRST, LAST, budget=len(FIRST)).metadata["context_pages"] == [1]


@pytest.mark.parametrize("issue", ["digest", "missing", "unreadable", "number", "partial"])
def test_no_speculative_correction(source, issue):
    path, digest = source
    text = LAST
    if issue == "missing":
        path.unlink()
    elif issue == "digest":
        digest = "0" * 64
    elif issue == "unreadable":
        path.write_bytes(b"broken")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    elif issue == "number":
        text = "77.6%"
    elif issue == "partial":
        text = "Different material and unrelated chemistry for several hundred trials. " * 5 + LAST
    doc = retrieve((path, digest), text)
    assert doc.metadata["context_pages"] == [1]
    assert doc.metadata["page_alignment"] == "index_only"
    assert source_citations([doc])[0].evidence_quote is None


def test_ambiguous_and_reversed_quotes_do_not_force_alignment():
    from backend.infrastructure.retrieval.pdf_pages import _compact, _locate

    first, last = _compact(FIRST)[0], _compact(LAST)[0]
    assert _locate(FIRST, {1: first, 2: first}) == {}
    assert _locate(LAST + " " + FIRST, {1: first, 2: last}) == {}


def test_cropped_evidence_does_not_cite_discarded_prefix(source):
    text = "The paper describes experimental procedures and preparation. " * 4 + LAST
    doc = retrieve(source, text, budget=len(LAST))
    assert doc.metadata["core_text"] == LAST
    assert doc.metadata["parent_pages"] == [2]
