"""Original PDF pages are the model input. Text layer is local evidence only."""

import base64
import hashlib
import io
import json

PDF_VERSION = "pdf-pages-1600-q76-extract-pdf-v3"
PDF_PROMPT_VERSION = "extract_pdf_v3"


def pdf_settings(settings):
    """PDF requests always use the whole-document contract, including .env text defaults."""
    return settings.model_copy(update={"prompt_version": PDF_PROMPT_VERSION, "batch_char_budget": 10_000_000})


def prepare(root, ids, *, online=False):
    import pypdfium2 as pdf

    from .pdf_layout import PDFLayout
    from .router import Chunk
    from .runner import PaperInput
    from .schemas import MAX_PDF_PAGES

    limit = MAX_PDF_PAGES if online else 64

    papers, images, sources = [], {}, {}
    for row in map(
        json.loads, (root / "data/processed/corpus_registry.jsonl").read_bytes().splitlines()
    ):
        pid = row["paper_id"]
        if pid not in ids:
            continue
        if pid in sources or row.get("duplicate_of") or row["screen_label"] != "cathode_research":
            raise ValueError("ineligible or duplicate PDF")
        path = (root / row["paths"][0]).resolve()
        if not path.is_relative_to((root / "data/raw").resolve()):
            raise ValueError("unexpected PDF location")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"{pid}: PDF digest mismatch")
        chunks = []
        images[pid] = []
        doc = pdf.PdfDocument(raw)
        try:
            if not len(doc) or len(doc) != row["page_count"] or len(doc) > limit:
                raise ValueError(f"{pid}: page count mismatch or needs separate long-paper review")
            for n, page in enumerate(doc, 1):
                text = " ".join(page.get_textpage().get_text_range().split())
                chunks.append(Chunk(pid, n, "text", text, f"pdf:{digest}:page:{n}"))
                buf = io.BytesIO()
                page.render(scale=1600 / max(page.get_size())).to_pil().convert("RGB").save(
                    buf, "JPEG", quality=76, optimize=True
                )
                url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                images[pid].extend(
                    [
                        dict(type="text", text=f"PDF page {n}"),
                        dict(type="image_url", image_url=dict(url=url)),
                    ]
                )
                page.close()
        finally:
            doc.close()
        sources[pid] = dict(sha256=digest, pages=len(chunks))
        papers.append(PaperInput(pid, "", structured_chunks=tuple(chunks), pdf_layout=PDFLayout(path, digest)))
    if sources.keys() != set(ids):
        raise ValueError("missing PDF")
    return papers, images, sources


def plan(papers, images, settings):
    from .batch_file import plan as text_plan

    if settings.prompt_version != PDF_PROMPT_VERSION:
        raise ValueError(f"PDF extraction requires {PDF_PROMPT_VERSION}")
    jobs = text_plan(papers, settings)
    if len(jobs) != len(papers):
        raise ValueError("expected one complete PDF per request")
    for key, body in jobs.items():
        body["messages"][1]["content"] = images[key.split("-")[0]]
    return jobs


def bind(papers, sources, corpus):
    from .structured_input import load_structured_inputs

    children = {
        p.paper_id: p.structured_chunks
        for p in load_structured_inputs(corpus, set(sources), pdf_sources=sources)
    }
    for paper in papers:
        paper.mineru_evidence = children[paper.paper_id]
