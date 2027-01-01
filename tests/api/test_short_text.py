"""Exercise the HTTP route and real SDK serialization entirely offline."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from backend.api.app import create_app
from backend.api.routes import tasks
from backend.config.settings import AppSettings
from backend.domain.measurement_prompt import messages

BODY = {"property": "specific_capacity", "excerpt": "NFM delivered 90 mAh/g at 2 C."}
PATH = "/tasks/extract-text"


@pytest.fixture
def offline(monkeypatch):
    settings = AppSettings(
        _env_file=None, short_text_14b_model="qwen3-14b-example", api_auth_enabled=False
    )
    app = create_app(settings)
    requests = []
    reply = dict(content='{"measurements":[]}', finish="stop")

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "example",
                "created": 1,
                "model": "qwen3-14b-example",
                "object": "chat.completion",
                "choices": [
                    dict(
                        index=0,
                        finish_reason=reply["finish"],
                        message=dict(role="assistant", content=reply["content"]),
                    )
                ],
            },
        )

    def new_client(self):
        return AsyncOpenAI(
            api_key="offline",
            base_url="https://offline.invalid/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )

    monkeypatch.setenv("EXTRACTION_API_KEY", "offline")
    monkeypatch.setenv("EXTRACTION_BASE_URL", "https://offline.invalid/v1")
    monkeypatch.setattr(tasks.OpenAICompatibleBackend, "_new_client", new_client)
    with TestClient(app) as client:
        yield client, app.state.container.settings, requests, reply


def test_explicit_single_call(offline):
    client, _, requests, reply = offline
    row = dict(
        material_mention="NFM",
        property=BODY["property"],
        value=90,
        unit="mAh/g",
        c_rate=2,
        cycle_number=None,
    )
    reply["content"] = json.dumps(dict(measurements=[row]))
    r = client.post(PATH, json=BODY)
    assert r.status_code == 200 and r.json() == dict(measurements=[row])
    assert requests == [
        dict(
            messages=messages(BODY["excerpt"], BODY["property"]),
            model="qwen3-14b-example",
            temperature=0,
            max_tokens=768,
            enable_thinking=False,
        )
    ]


def test_no_default_provider_or_invalid_input(offline):
    client, settings, requests, _ = offline
    for model in ("", "qwen3.7-plus", "qwen3-14b", "qwen3-14b-train-ft-id"):
        settings.short_text_14b_model = model
        assert client.post(PATH, json=BODY).status_code == 503
    for bad in [
        dict(excerpt=" "),
        dict(excerpt="a" * 1101),
        dict(property="unsupported"),
        dict(model="other"),
    ]:
        assert client.post(PATH, json={**BODY, **bad}).status_code == 422
    assert requests == []


def test_empty_and_unusable_replies(offline):
    client, _, requests, reply = offline
    assert client.post(PATH, json=BODY).json() == {"measurements": []}
    reply["finish"] = "length"
    assert client.post(PATH, json=BODY).status_code == 502
    reply.update(content="invalid", finish="stop")
    assert client.post(PATH, json=BODY).status_code == 502
    assert len(requests) == 3
