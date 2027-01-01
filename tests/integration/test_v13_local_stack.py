"""Offline acceptance must isolate sources, local credentials and paid services."""

from scripts.v13_local_stack import stack


def test_stack_binds_loopback_and_only_the_chroma_copy_is_writable(tmp_path):
    copy = tmp_path / "copy"
    config = stack(tmp_path, tmp_path, copy)
    services = config["services"]
    assert services["api"]["ports"] == ["127.0.0.1:8313:8000"]
    assert services["ui"]["ports"] == ["127.0.0.1:3313:3000"]
    mounts = [m for service in services.values() for m in service["volumes"]]
    assert all(".env" not in m["source"] and not m["bind"]["create_host_path"] for m in mounts)
    writable = [m for m in mounts if not m["read_only"]]
    assert len(writable) == 1
    assert writable[0]["source"] == str(copy)
    assert writable[0]["target"].endswith("/index/chroma")
    assert config["networks"]["graph"]["external"] is True


def test_api_has_no_external_models_search_or_memory(tmp_path):
    services = stack(tmp_path, tmp_path, tmp_path / "copy")["services"]
    env = services["api"]["environment"]
    assert all(env[f"CHAT_{k}_PROVIDER"] == "none" for k in ("PRIMARY", "FAST", "JUDGE"))
    assert env["MCP_ENABLED"] == env["MEMORY_ENABLED"] == "false"
    assert env["NEO4J_PASSWORD"] is None
    assert "NEO4J_PASSWORD" not in services["ui"]["environment"]


def test_frozen_and_new_review_paths_share_one_readonly_input(tmp_path):
    api = stack(tmp_path, tmp_path, tmp_path / "copy")["services"]["api"]
    reviews = [m for m in api["volumes"] if m["target"].endswith("/reviews.json")]
    source = str(tmp_path / "outputs/indices/structured-rc3/inputs/reviews.json")
    assert len(reviews) == 2
    assert {m["target"] for m in reviews} == {
        source,
        str(tmp_path / "outputs/eval/v1.1/P1-calibration/seven-review/reviews.json"),
    }
    assert all(m["read_only"] and m["source"] == source for m in reviews)
