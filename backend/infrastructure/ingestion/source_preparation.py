"""Optional PDF conversion and source inventory utilities, independent of indexing."""

from pathlib import Path

from backend.config.settings import AppSettings
from backend.infrastructure.ingestion.indexing import (
    SourceRegistryEntry,
    build_source_registry_for_paths,
)
from backend.infrastructure.ingestion.loaders import list_source_files
from backend.infrastructure.ingestion.mineru_api import convert_pdfs_with_mineru


def build_full_registry_preserving_failed_sources(
    *,
    previous: dict[str, SourceRegistryEntry],
    all_paths: list[Path],
    successful_paths: list[Path],
    chunk_ids_by_source: dict[str, list[str]],
) -> dict[str, SourceRegistryEntry]:
    registry = build_source_registry_for_paths(successful_paths, chunk_ids_by_source)
    for path in all_paths:
        key = str(path.resolve())
        if key not in registry and key in previous:
            registry[key] = previous[key]
    return registry


def collect_index_source_paths(
    settings: AppSettings,
    *,
    source_dir: Path,
    skip_mineru: bool,
    force_mineru: bool,
    strict_mineru: bool,
) -> list[Path]:
    markdown_paths = list_source_files(source_dir)
    converted_paths: list[Path] = []
    if settings.mineru_enabled and not skip_mineru:
        converted_paths = convert_pdfs_with_mineru(
            settings,
            source_dir=source_dir,
            force=force_mineru or settings.mineru_force_reconvert,
            strict=strict_mineru or settings.mineru_strict,
        )

    deduped: dict[Path, Path] = {}
    for path in [*markdown_paths, *converted_paths]:
        deduped.setdefault(path.resolve(), path)
    return list(deduped.values())
