"""Non-destructive title candidates from a bound MinerU document."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from backend.infrastructure.ingestion.text_normalization import normalize_scientific_text

_NON_TITLE = re.compile(
    r"^(?:a journal of|journal of|abstract|introduction|references|contents|highlights|article info|supporting information"
    r"|supplementary|(?:\d+\s*)?(?:school|institute|department|university|college|laboratory) of)\b"
    r"|https?://|www\.|@|\bet al\.",
    re.I,
)


def first_title(items: list[dict]) -> dict | None:
    for i, item in enumerate(items):
        if item.get("type") != "text" or not item.get("text_level"):
            continue
        if item.get("page_idx") not in (0, 1):
            return None
        raw = item.get("text") or ""
        title = normalize_scientific_text(raw, case_sensitive_units=True).rstrip("†‡ ")
        if (
            not 6 <= len(title.split()) <= 70
            or len(title) > 500
            or _NON_TITLE.search(title)
            or re.search(r"<|>|\d\.\.|\$|\\|[\ue000-\uf8ff]", title)
            or re.search(r"\\(?:lfloor|rfloor|Nu)\b", raw)
        ):
            return None
        return dict(title=title, page=item["page_idx"] + 1, item_index=i)
    return None


def source_titles(directory: Path) -> dict[str, dict]:
    """Verify snapshot and file binding before reading any heading."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    data = (directory / "chunk_preview.jsonl").read_bytes()
    if (
        manifest["transform"] != "structured_v1"
        or hashlib.sha256(data).hexdigest() != manifest["artifacts_sha256"]["chunk_preview.jsonl"]
    ):
        raise ValueError("structured snapshot changed")
    sources = {}
    for line in data.splitlines():
        meta = json.loads(line)["metadata"]
        key = meta["paper_id"]
        binding = (
            meta["content_list_path"],
            meta["content_list_sha256"],
            meta.get("doi"),
            meta["source_name"],
            meta["original_source"],
        )
        if sources.setdefault(key, binding) != binding:
            raise ValueError("inconsistent paper binding")
    if set(sources) != set(manifest["papers"]):
        raise ValueError("incomplete paper set")
    result = {}
    for key, (path, sha, doi, title, pdf) in sources.items():
        payload = Path(path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha or manifest["inputs_sha256"].get(path) != sha:
            raise ValueError("content list changed")
        candidate = first_title(json.loads(payload))
        if candidate:
            # A long exact prefix supports a truncated registry title. A
            # filename is corroboration only, never a title on its own.
            def compact(name):
                normalized = normalize_scientific_text(
                    name.replace("[sbnd]", "-"), case_sensitive_units=True
                )
                return "".join(normalized.casefold().split())

            old = compact(title)
            new = compact(candidate["title"])
            filename = compact(re.sub(r"\([^()]*\)$", "", Path(pdf).stem).replace("_", "/"))
            if new == filename:
                candidate["support"] = "filename_and_heading"
            elif len(old) >= 32 and (new == old or new.startswith(old) and len(title.split()) >= 4):
                candidate["support"] = "registry_and_heading"
            else:
                continue
            result[key] = dict(
                **candidate, paper_id=key, content_list_sha256=sha, doi=doi, original=title
            )
    return result


def attach_title(node: dict, candidate: dict | None) -> bool:
    """Keep the original publication key and registry title unchanged."""
    if not candidate:
        return False
    if (
        node.get("_label") != "Publication"
        or node.get("doi") != candidate["doi"]
        or node.get("title") != candidate["original"]
        or node.get("_key") != candidate["paper_id"]
    ):
        raise ValueError("title candidate belongs to a different publication")
    title = candidate["title"]
    if title == node["title"] or title in node.get("title_aliases", []):
        return False
    node.setdefault("title_aliases", []).append(title)
    node.update(
        title_alias_source_sha256=candidate["content_list_sha256"],
        title_alias_page=candidate["page"],
        title_alias_item=candidate["item_index"],
        title_alias_support=candidate["support"],
    )
    return True
