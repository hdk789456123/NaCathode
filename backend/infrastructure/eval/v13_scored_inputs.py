"""Version-bound scored inputs for v1.3 statistics, independent of corpus access."""

import re

from backend.infrastructure.eval.v13_stats import ARMS, Result, compare


def compare_scored(task, units, documents, *, dataset, binding, seed):
    """Check declared frozen identities and complete counts before comparing.

    Callers must hash actual frozen files and verify independent annotation before
    constructing these documents. This function cannot attest either fact.
    Failed execution is a zero with a reason. Missing/unrun items stop comparison.
    """
    required = {"protocol", "roster", "reference", "scorer"}
    if set(binding) != required or any(
        not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in binding.values()
    ):
        raise ValueError("invalid frozen input binding")
    if task not in ARMS or set(documents) != set(ARMS[task]):
        raise ValueError("unexpected arm")
    expected = dict(
        version="v1.3",
        dataset=dataset,
        task=task,
        scope="numeric_qa" if task == "Q" else "full_paper",
        kind="scored_counts",
    )
    runs = {}
    for arm, doc in documents.items():
        if any(doc.get(k) != v for k, v in {**expected, "arm": arm}.items()):
            raise ValueError("scored input metadata mismatch")
        if doc.get("binding") != binding:
            raise ValueError("scored input binding mismatch")
        rows = {}
        for item in doc["items"]:
            key = item["key"]
            if key in rows:
                raise ValueError("duplicate scored item")
            status = item["status"]
            if status == "unrun":
                raise ValueError("unrun item")
            if status not in {"success", "failed"}:
                raise ValueError("unknown execution status")
            if status == "failed" and not (
                isinstance(item.get("error"), str) and item["error"].strip()
            ):
                raise ValueError("failed execution requires a reason")
            rows[key] = Result(item["hits"], item["predictions"], failed=status == "failed")
        runs[arm] = rows
    report = compare(task, units, runs, seed=seed)
    report.update(version="v1.3", dataset=dataset, binding=dict(binding))
    return report
