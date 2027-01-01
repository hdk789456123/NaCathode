import json

import pytest

from backend.infrastructure.ingestion.llm_extraction import batch_file as bf

jobs = {
    key: dict(
        model="qwen3.7-plus", enable_thinking=False, max_tokens=500, messages=[dict(content=key)]
    )
    for key in ("a", "b")
}


def test_no_upload_over_budget(tmp_path):
    with pytest.raises(ValueError, match="budget"):
        bf.submit(None, tmp_path / "job", jobs, 1)
    assert not (tmp_path / "job").exists()


@pytest.mark.parametrize("case", ["ok", "missing", "duplicate", "length", "unknown", "changed"])
def test_import(tmp_path, case):
    (tmp_path / "input.jsonl").write_bytes(bf.encode(jobs)[0] if case != "changed" else b"changed")
    (tmp_path / "status.json").write_text(
        json.dumps(dict(status="completed", request_counts=dict(failed=0)))
    )

    def line(key):
        return json.dumps(
            dict(
                custom_id=key,
                response=dict(
                    status_code=200,
                    body=dict(
                        model="qwen3.7-plus",
                        usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                        choices=[
                            dict(
                                finish_reason="length" if case == "length" else "stop",
                                message=dict(content='{"materials":[],"measurements":[]}'),
                            )
                        ],
                    ),
                ),
            )
        )

    keys = {"missing": "a", "duplicate": "aa", "unknown": "az"}.get(case, "ba")
    (tmp_path / "output.jsonl").write_text("\n".join(map(line, keys)))
    if case == "ok":
        assert set(bf.results(tmp_path, jobs)) == set(jobs)
    else:
        with pytest.raises(ValueError):
            bf.results(tmp_path, jobs)


def thinking_job(**changes):
    body = dict(
        jobs["a"],
        enable_thinking=True,
        thinking_budget=8192,
        stream=True,
        response_format={"type": "json_object"},
    )
    body.update(changes)
    return {"a": body}


@pytest.mark.parametrize("reverse", [True, False])
def test_mixed_thinking_modes_fail_before_upload(tmp_path, reverse):
    mixed = {"a": thinking_job()["a"], "b": jobs["b"]}
    if reverse:
        mixed = dict(reversed(mixed.items()))
    with pytest.raises(ValueError, match="enable_thinking"):
        bf.encode(mixed)
    with pytest.raises(ValueError, match="enable_thinking"):
        bf.submit(None, tmp_path / "mixed", mixed, 2_000_000)
    assert not (tmp_path / "mixed").exists()


def test_thinking_plan_and_reserve(tmp_path):
    from backend.infrastructure.ingestion.llm_extraction import pdf_input
    from backend.infrastructure.ingestion.llm_extraction.config import ExtractionSettings
    from backend.infrastructure.ingestion.llm_extraction.router import Chunk
    from backend.infrastructure.ingestion.llm_extraction.runner import PaperInput

    s = pdf_input.pdf_settings(ExtractionSettings(_env_file=None, model="qwen3.7-plus"))
    paper = PaperInput("P", "", structured_chunks=(Chunk("P", 1, "text", "NX", "page"),))
    original = pdf_input.plan([paper], {"P": []}, s)
    baseline, reserve = bf.encode(original)
    assert b'"enable_thinking": false' in baseline
    assert b"thinking_budget" not in baseline and b'"stream"' not in baseline
    enabled = s.model_copy(update={"disable_thinking": False, "batch_thinking_budget": 8192})
    planned = pdf_input.plan([paper], {"P": []}, enabled)
    (key,) = planned
    assert planned[key] == dict(
        original[key], enable_thinking=True, thinking_budget=8192, stream=True
    )
    assert bf.encode(planned)[1] == reserve + 4 * 8192
    with pytest.raises(ValueError, match="budget"):
        bf.submit(None, tmp_path / "batch", planned, reserve + 4 * 8192 - 1)
    assert not (tmp_path / "batch").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"thinking_budget": None},
        {"thinking_budget": 0},
        {"thinking_budget": True},
        {"thinking_budget": -1},
        {"thinking_budget": 262145},
        {"enable_thinking": False},
        {"stream": False},
        {"response_format": {"type": "text"}},
        {"max_completion_tokens": 99999},
        {"n": 2},
        {"max_tokens": True},
        {"enable_thinking": 1},
    ],
)
def test_reject_unsafe_batch(change):
    with pytest.raises(ValueError):
        bf.encode(thinking_job(**change))


@pytest.mark.parametrize(
    "total,reason,ok",
    [
        (8692, 8192, True),
        (8693, 8192, False),
        (8193, 8193, False),
        (200, 200, False),
        (200, None, False),
        (200, 0, False),
        (200, True, False),
    ],
)
def test_thinking_usage(tmp_path, total, reason, ok):
    request = thinking_job()
    (tmp_path / "input.jsonl").write_bytes(bf.encode(request)[0])
    (tmp_path / "status.json").write_text(
        json.dumps(dict(status="completed", request_counts=dict(failed=0)))
    )
    usage = dict(prompt_tokens=10, completion_tokens=total, total_tokens=10 + total)
    if reason is not None:
        usage["completion_tokens_details"] = dict(reasoning_tokens=reason)
    message = dict(content='{"materials":[],"measurements":[]}', reasoning_content="ignored")
    body = dict(
        model="qwen3.7-plus", usage=usage, choices=[dict(finish_reason="stop", message=message)]
    )
    row = dict(custom_id="a", response=dict(status_code=200, body=body))
    (tmp_path / "output.jsonl").write_text(json.dumps(row))
    if ok:
        assert bf.results(tmp_path, request)["a"]["usage"] == usage
    else:
        with pytest.raises(ValueError):
            bf.results(tmp_path, request)


def test_reasoning_counters_are_not_additive():
    assert bf.reasoning_tokens({"reasoning_tokens": 12}) == 12
    usage = dict(reasoning_tokens=12, completion_tokens_details={"reasoning_tokens": 12})
    assert bf.reasoning_tokens(usage) == 12
    with pytest.raises(ValueError, match="reasoning usage"):
        bf.reasoning_tokens(dict(usage, reasoning_tokens=3))


def test_thinking_counts_toward_batch_context():
    with pytest.raises(ValueError, match="oversized request"):
        bf.encode(thinking_job(thinking_budget=250000))
