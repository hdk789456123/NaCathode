"""Resolve returned prose against the original PDF, without changing the index."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from contextlib import closing
from pathlib import Path
from threading import Lock

import pypdfium2 as pdf

# PDFium must not be called concurrently by retrieval workers.
_PDF_LOCK = Lock()
_WINDOW = 24
_CHARS = re.compile(r"</?su[bp]>|\\[a-zA-Z]+|([^\W_])")


def _compact(text):
    """Ignore typesetting, retaining offsets into the unmodified evidence."""
    chars, offsets = [], []
    for match in _CHARS.finditer(text):
        if match[1]:
            value = unicodedata.normalize("NFKC", match[1]).casefold()
            chars.append(value)
            offsets.extend([match.start()] * len(value))
    return "".join(chars), offsets


def _locate(text, pages):
    target, offsets = _compact(text)
    if len(target) < _WINDOW:
        return {}
    covered = bytearray(len(target))
    spans = {}
    for i in range(len(target) - _WINDOW + 1):
        window = target[i : i + _WINDOW]
        if sum(map(str.isalpha, window)) < 10:
            continue
        hits = [n for n, body in pages.items() if window in body]
        if hits:
            covered[i : i + _WINDOW] = b"\x01" * _WINDOW
        if len(hits) == 1:
            page = hits[0]
            spans.setdefault(page, [i, 0])[1] = i + _WINDOW
    # A shared phrase alone cannot shift a citation. Reject scattered or reversed
    # matches rather than guessing where a quotation crosses the page boundary.
    if sum(covered) < 0.8 * len(target) or not spans:
        return {}
    ordered = sorted(spans.items())
    if any(a[1] > b[0] for (_, a), (_, b) in zip(ordered, ordered[1:], strict=False)):
        return {}
    quotes = {}
    for page, (start, end) in ordered:
        left = offsets[start] if start else 0
        right = offsets[end] if end < len(offsets) else len(text)
        quotes[page] = text[left:right].strip()
    return quotes


class PDFPages:
    """One expansion only. Cache adjacent text layers, never open PDF handles."""

    def __init__(self):
        self.cache = {}

    def locate(self, metadata, text, origin):
        source, digest = metadata.get("original_source"), metadata.get("source_sha256")
        if not source or not digest or not isinstance(origin, int) or origin < 1:
            return {}
        key = source, digest, origin
        if key not in self.cache:
            self.cache[key] = self._read(Path(source), digest, origin)
        pages = self.cache[key]
        return _locate(text, pages) if pages else {}

    @staticmethod
    def _read(path, digest, origin):
        try:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                return {}
            pages = {}
            with _PDF_LOCK, closing(pdf.PdfDocument(raw)) as doc:
                for n in (origin, origin + 1):
                    if n > len(doc):
                        break
                    with closing(doc[n - 1]) as page, closing(page.get_textpage()) as layer:
                        pages[n] = layer.get_text_range()
            return {n: _compact(content)[0] for n, content in pages.items()}
        except (OSError, pdf.PdfiumError, ValueError, IndexError):
            return {}
