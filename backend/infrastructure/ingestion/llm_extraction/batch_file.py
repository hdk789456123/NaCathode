"""Bailian asynchronous file transport. One durable directory per submission."""

import json
from pathlib import Path

ENDPOINT = "/v1/chat/completions"


def _output_limit(body):
    """Qwen3.7-Plus caps the answer separately from billed reasoning tokens."""
    if body["model"] != "qwen3.7-plus" or type(body.get("enable_thinking")) is not bool:
        raise ValueError("unexpected model or thinking mode")
    if type(body["max_tokens"]) is not int or not 0 < body["max_tokens"] <= 16384:
        raise ValueError("invalid output limit")
    if "max_completion_tokens" in body or body.get("n", 1) != 1:
        raise ValueError("unsupported output controls")
    if not body["enable_thinking"]:
        if "thinking_budget" in body:
            raise ValueError("thinking budget supplied in non-thinking mode")
        return body["max_tokens"]
    budget = body.get("thinking_budget")
    if type(budget) is not int or not 0 < budget <= 262144:
        raise ValueError("explicit Batch File thinking budget required")
    if body.get("stream") is not True or body.get("response_format") != {"type": "json_object"}:
        raise ValueError("expected streaming JSON for thinking mode")
    return body["max_tokens"] + budget


def reasoning_tokens(usage):
    """Read either Batch usage representation without adding reasoning twice."""
    details = usage.get("completion_tokens_details") or {}
    count = details.get("reasoning_tokens", usage.get("reasoning_tokens", 0))
    if type(count) is not int or count < 0 or count != usage.get("reasoning_tokens", count):
        raise ValueError("invalid reasoning usage")
    return count


def encode(requests):
    lines = []
    reserve = 0
    thinking = None
    for key, body in requests.items():
        limit = _output_limit(body)
        if thinking is not None and body["enable_thinking"] is not thinking:
            raise ValueError("Batch File requires one enable_thinking mode per file")
        thinking = body["enable_thinking"]
        size = 1024
        for message in body["messages"]:
            content = message["content"]
            if isinstance(content, str):
                size += len(content.encode()) + 128
            else:
                for part in content:
                    if part["type"] == "text":
                        size += len(part["text"].encode()) + 32
                    elif part["type"] == "image_url" and part["image_url"]["url"].startswith(
                        "data:image/jpeg;base64,"
                    ):
                        size += 3200
                    else:
                        raise ValueError("unsupported PDF input")
        if size + limit > 250000:
            raise ValueError("oversized request")
        reserve += size + 4 * limit
        lines.append(
            json.dumps(
                dict(custom_id=key, method="POST", url=ENDPOINT, body=body), ensure_ascii=False
            )
        )
        if len(lines[-1].encode()) > 6 * 1024 * 1024:
            raise ValueError(f"{key}: exceeds Bailian 6 MiB request limit, no upload")
    if not lines:
        raise ValueError("empty batch")
    return ("\n".join(lines) + "\n").encode(), reserve


def submit(client, directory: Path, requests, budget_micro):
    content, reserve = encode(requests)
    if reserve > budget_micro:
        raise ValueError("batch exceeds budget")
    directory.mkdir(mode=0o700)
    (directory / "input.jsonl").write_bytes(content)
    uploaded = (
        client.post(
            "files",
            data={"purpose": "batch"},
            files={"file": ("input.jsonl", content, "application/jsonl")},
        )
        .raise_for_status()
        .json()
    )
    (directory / "upload.json").write_text(json.dumps(uploaded))
    job = (
        client.post(
            "batches",
            json=dict(input_file_id=uploaded["id"], endpoint=ENDPOINT, completion_window="24h"),
        )
        .raise_for_status()
        .json()
    )
    (directory / "job.json").write_text(json.dumps(job))
    return job


def collect(client, directory):
    job = json.loads((directory / "job.json").read_bytes())
    status = client.get("batches/" + job["id"]).raise_for_status().json()
    if status["id"] != job["id"] or status["input_file_id"] != job["input_file_id"]:
        raise ValueError("wrong job")
    (directory / "status.json").write_text(json.dumps(status))
    if status["status"] in {"completed", "expired", "failed", "cancelled"}:
        for key in ("output", "error"):
            fid = status.get(key + "_file_id")
            if fid:
                (directory / (key + ".jsonl")).write_bytes(
                    client.get(f"files/{fid}/content").raise_for_status().content
                )
    return status


def results(directory, requests, *, pdf_evidence=False):
    from .runner import parse_extraction

    if (directory / "input.jsonl").read_bytes() != encode(requests)[0]:
        raise ValueError("input changed")
    status = json.loads((directory / "status.json").read_bytes())
    if (
        status["status"] != "completed"
        or status.get("error_file_id")
        or status["request_counts"]["failed"]
    ):
        raise ValueError("batch incomplete or failed")
    data = {}
    for line in (directory / "output.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        key = row["custom_id"]
        if (
            key not in requests
            or key in data
            or row.get("error")
            or row["response"]["status_code"] != 200
        ):
            raise ValueError("unknown, duplicate or failed result")
        body = row["response"]["body"]
        (choice,) = body["choices"]
        u = body["usage"]
        request = requests[key]
        reasoning = reasoning_tokens(u)
        if (
            choice["finish_reason"] != "stop"
            or body["model"] not in {"qwen3.7-plus", "qwen3.7-plus-2026-05-26"}
            or any(
                type(u[k]) is not int
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
            or bool(reasoning) != request["enable_thinking"]
            or reasoning > request.get("thinking_budget", 0)
            or not 0 < u["completion_tokens"] - reasoning <= request["max_tokens"]
            or not 0 < u["prompt_tokens"] <= 256000
            or u["total_tokens"] != u["prompt_tokens"] + u["completion_tokens"]
        ):
            raise ValueError("invalid model, usage or truncated output")
        if pdf_evidence:
            from .pdf_direct import parse_pdf_output

            parse_pdf_output(choice["message"]["content"])
        elif parse_extraction(choice["message"]["content"]).invalid_items:
            raise ValueError("invalid extraction")
        data[key] = body
    if data.keys() != requests.keys():
        raise ValueError("missing results")
    return data


def plan(papers, settings):
    from .runner import build_user_prompt, load_prompt, pack_batches, route_input

    requests = {}
    for paper in papers:
        routed = route_input(paper)
        chunks = [x for x in routed.chunks if x.modality == "text"]
        for b in pack_batches(paper.paper_id, chunks, char_budget=settings.batch_char_budget):
            key = paper.paper_id + "-" + b.batch_id
            if key in requests:
                raise ValueError("duplicate batch")
            requests[key] = dict(
                model=settings.model,
                messages=[
                    dict(role="system", content=load_prompt(settings.prompt_version)),
                    dict(role="user", content=build_user_prompt(routed.context, b)),
                ],
                temperature=settings.temperature,
                max_tokens=settings.max_output_tokens,
                enable_thinking=not settings.disable_thinking,
                response_format={"type": "json_object"},
            )
            if not settings.disable_thinking:
                requests[key].update(thinking_budget=settings.batch_thinking_budget, stream=True)
    return requests


def replay_runner(data, settings, run_id):
    from .pdf_input import PDF_PROMPT_VERSION
    from .runner import ExtractionRunner, parse_extraction

    class Replay(ExtractionRunner):
        async def extract_paper(self, paper):
            if settings.prompt_version != PDF_PROMPT_VERSION:
                return await super().extract_paper(paper)
            from .pdf_direct import pdf_result
            from .runner import pack_batches, route_input

            routing = route_input(paper)
            (batch,) = pack_batches(paper.paper_id, [c for c in routing.chunks if c.modality == "text"],
                                    char_budget=settings.batch_char_budget)
            body = data.pop(paper.paper_id + "-" + batch.batch_id)
            output = pdf_result(paper, batch, body["choices"][0]["message"]["content"], self.source_tag, run_id)
            self.stats.papers += 1
            self.stats.body_chars += routing.body_chars
            self.stats.routed_chars += routing.body_chars
            self.stats.batches += 1
            self.stats.api_calls += 1
            self.stats.prompt_tokens += body["usage"]["prompt_tokens"]
            self.stats.completion_tokens += body["usage"]["completion_tokens"]
            count = len(output.measurements)
            self.stats.measurements_raw += count
            self.stats.measurements_kept += count
            return output

        async def _call(self, context, batch):
            body = data.pop(batch.paper_id + "-" + batch.batch_id)
            parsed = parse_extraction(body["choices"][0]["message"]["content"])
            self.stats.batches += 1
            self.stats.api_calls += 1
            self.stats.prompt_tokens += body["usage"]["prompt_tokens"]
            self.stats.completion_tokens += body["usage"]["completion_tokens"]
            self._record_parsed(parsed, batch)
            return parsed.extraction

    return Replay(None, settings, run_id=run_id, modalities=frozenset({"text"}))
