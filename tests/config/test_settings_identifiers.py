from __future__ import annotations

from backend.config.settings import AppSettings


def test_default_identifiers_use_nacathode_brand() -> None:
    settings = AppSettings(_env_file=None)

    assert settings.app_name == "NaCathode Backend"
    assert settings.collection_name == "nacathode_kg"
    assert settings.langsmith_project == "nacathode"
    assert settings.mysql_db == "nacathode_experiments"
