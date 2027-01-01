"""Audit B-pool system-build receipts without opening predictions or references."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

BASE = Path("outputs")
BLIND = BASE / "stage3-v6/independent-B"
DEST = BASE / "stage3-v6/reuse-review"
INVENTORY = BASE / "pdf-final-recovery-v6/graph-input-inventory.json"
PLAN = BASE / "pdf-preflight-thinking-v6/plan.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def ids_from_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {r["paper_id"] for r in csv.DictReader(stream)}


def audit():
    seal = load(BLIND / "preflight.json")
    for name, expected in seal["inputs"].items():
        if sha(BLIND / name) != expected:
            raise ValueError(f"sealed input changed: {name}")
    with (BLIND / "papers.csv").open(encoding="utf-8-sig", newline="") as stream:
        roster = {r["paper_id"]: r for r in csv.DictReader(stream)}
    if len(roster) != seal["registered"]:
        raise ValueError("roster size changed")

    inv = load(INVENTORY)
    check = load(BASE / "pdf-final-recovery-v6/graph-input-check.json")
    digest = hashlib.sha256(json.dumps(inv, sort_keys=True).encode()).hexdigest()
    if (
        digest != check["input_sha256"]
        or digest != load(BASE / "stage4-v6/snapshot/manifest.json")["inventory"]
    ):
        raise ValueError("inventory binding mismatch")
    plan = load(PLAN)
    batch_for = {pid: job["name"] for job in plan["jobs"] for pid in job["papers"]}
    selected = {}
    for entry in inv:
        for pid in entry["papers"]:
            if pid in roster:
                if pid in selected:
                    raise ValueError(f"multiple selected runs: {pid}")
                selected[pid] = entry
    if set(selected) != set(roster):
        raise ValueError("B papers absent from selected-run inventory")

    prior = {
        "zero_single_review": ids_from_csv(BASE / "pdf-final-recovery-v6/zero-single-review.csv"),
        "targeted_review": ids_from_csv(BASE / "pdf-final-recovery-v6/targeted-review.csv"),
        "direct_supplement": ids_from_csv(
            BASE / "pdf-final-recovery-v6/direct-supplement/papers.csv"
        ),
    }
    # Match source identities only. Do not load graph labels or compare measurements.
    with (BASE / "stage4-v6/g3-final/papers.csv").open(encoding="utf-8-sig") as stream:
        prior["g3_review"] = {r["paper"] for r in csv.DictReader(stream)}
    prior["quality_sample"] = {r["pid"] for r in load(BASE / "pdf-final-recovery-v6/sample.json")}
    with (BASE / "stage4-v6/g4/links.jsonl").open() as stream:
        prior["g4_sample"] = {
            json.loads(line)["publication_id"].removeprefix("Publication:") for line in stream
        }
    if set(plan["reuse"]) & roster.keys():
        raise ValueError("prior reuse requires separate accounting")
    rows = []
    for pid in sorted(roster):
        entry = selected[pid]
        run = entry["run"]
        manifest_path = BASE / "runs" / run / "manifest.json"
        if sha(manifest_path) != entry["sha256"]["manifest.json"]:
            raise ValueError(f"manifest changed: {run}")
        m = load(manifest_path)
        pdf = m["pdf_sources"][pid]
        if pdf != {
            "sha256": roster[pid]["pdf_sha256"],
            "pages": int(roster[pid]["page_count"]),
        }:
            raise ValueError(f"PDF binding mismatch: {pid}")
        if pid not in m["paper_ids"] or m["run_id"] != run:
            raise ValueError(f"run identity mismatch: {pid}")
        if m["scope"] != "system_build_only" or m["independent_validation"] is not False:
            raise ValueError(f"unexpected scope: {pid}")
        if m["input_source"] != "original_pdf":
            raise ValueError(f"unexpected input: {pid}")
        if m["runtime"]["disable_thinking"] is not False:
            raise ValueError(f"thinking disabled: {pid}")
        if m["transport"] == "batch_file":
            name = run.removeprefix("pdf_thinking_v6_full_corpus_")
            if batch_for.get(pid) != name:
                raise ValueError(f"batch plan mismatch: {pid}")
            receipt = BASE / "pdf-preflight-thinking-v6" / f"{name}.receipt.json"
        elif m["transport"] == "online":
            if run.startswith("pdf_retry_v6_"):
                receipt = BASE / "pdf-final-recovery-v6/retry" / pid / "receipt.json"
            else:
                receipt = BASE / "pdf-online-thinking-v6" / pid / "receipt.json"
        else:
            raise ValueError(f"unknown transport: {pid}")
        r = load(receipt)
        if r["run"] != run or r["manifest_sha256"] != sha(manifest_path):
            raise ValueError(f"receipt binding mismatch: {pid}")
        if pid in {x["paper_id"] for x in r.get("failed_papers", [])}:
            raise ValueError(f"selected run is failed: {pid}")
        earlier = []
        request_time = None
        if m["transport"] == "online":
            attempt = load(receipt.with_name("attempt.json"))
            if (
                attempt["paper"],
                attempt["pdf"],
                attempt["model"],
                attempt["answer"],
                attempt["thinking"],
            ) != (pid, pdf, m["model"], m["runtime"]["max_output_tokens"], m["thinking_budget"]):
                raise ValueError(f"online attempt mismatch: {pid}")
            request_time = attempt["at"]
        batch_name = batch_for.get(pid)
        if batch_name and m["transport"] != "batch_file":
            earlier_receipt = load(
                BASE / "pdf-preflight-thinking-v6" / f"{batch_name}.receipt.json"
            )
            if pid not in {x["paper_id"] for x in earlier_receipt["failed_papers"]}:
                raise ValueError(f"unexplained switch to online: {pid}")
            earlier.append("failed_batch_attempt")
        if run.startswith("pdf_retry_v6_"):
            first = load(BASE / "pdf-online-thinking-v6" / pid / "attempt.json")
            if first["paper"] != pid or first["pdf"] != pdf or first["at"] >= request_time:
                raise ValueError(f"retry origin mismatch: {pid}")
            earlier.append("online_retry_selected")
        exposure = [name for name, papers in prior.items() if pid in papers]
        rows.append(
            {
                "paper_id": pid,
                "selected_run": run,
                "transport": m["transport"],
                "model": m["model"],
                "returned_models": m["returned_models"],
                "prompt_version": m["prompt_version"],
                "system_prompt_sha256": m["system_prompt_sha256"],
                "postprocess_version": m["postprocess_version"],
                "implementation_sha256": m["implementation_sha256"],
                "max_output_tokens": m["runtime"]["max_output_tokens"],
                "thinking_budget": m["thinking_budget"],
                "temperature": m["runtime"]["temperature"],
                "request_time": request_time,
                "receipt_time": r["at"],
                "receipt_sha256": sha(receipt),
                "manifest_sha256": sha(manifest_path),
                "prior_attempt_flags": earlier,
                "development_exposure": exposure,
                "source_scope": m["scope"],
                "independent_validation": m["independent_validation"],
            }
        )
    transport = Counter(x["transport"] for x in rows)
    limits = Counter(x["max_output_tokens"] for x in rows)
    summary = {
        "scope": "metadata_only_no_prediction_read",
        "papers": len(rows),
        "distinct_runs": len({r["selected_run"] for r in rows}),
        "source_scope": Counter(r["source_scope"] for r in rows),
        "settings_by_paper": {
            key: Counter(str(x[key]) for x in rows)
            for key in (
                "model",
                "returned_models",
                "prompt_version",
                "postprocess_version",
                "system_prompt_sha256",
                "temperature",
                "thinking_budget",
                "implementation_sha256",
            )
        },
        "receipt_dates_utc": Counter(x["receipt_time"][:10] for x in rows),
        "known_prior_attempts": sum(len(x["prior_attempt_flags"]) for x in rows),
        "audit_sha256": sha(Path(__file__)),
        "inventory_sha256": digest,
        "roster_binding": seal["roster_binding"],
        "selected_transport": transport,
        "answer_limits": limits,
        "selected_online_after_batch_failure": sum(
            "failed_batch_attempt" in x["prior_attempt_flags"] for x in rows
        ),
        "selected_retry": sum("online_retry_selected" in x["prior_attempt_flags"] for x in rows),
        "prior_review_by_source": {
            name: len(papers & roster.keys()) for name, papers in prior.items()
        },
        "papers_in_checked_source_lists": len(set().union(*prior.values()) & roster.keys()),
        "independent_reference_reviewed": 0,
        "formally_scored": 0,
        "reuse_decision": "pending_pre_registered_protocol_and_reference_freeze",
    }
    DEST.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (DEST / "runs.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary["runs_sha256"] = sha(DEST / "runs.jsonl")
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    audit()
