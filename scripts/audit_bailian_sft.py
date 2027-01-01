"""Offline data diagnostics. Unit detection only tests presence, never extraction accuracy."""

import json
from collections import Counter

from scripts.prepare_bailian_sft import build


def diagnostics(blob):
    positive = Counter()
    negative = Counter()
    excerpts = set()
    positive_excerpts = set()
    negative_excerpts = set()
    result = Counter()
    both = 0
    for line in blob.splitlines():
        _, question, answer = json.loads(line)["messages"]
        prompt, excerpt = question["content"].split("\nExcerpt:\n", 1)
        excerpts.add(excerpt)
        prop = prompt.split()[1]
        targets = json.loads(answer["content"])["measurements"]
        if targets:
            positive[prop] += 1
            positive_excerpts.add(excerpt)
            both += int(all(targets[0][f] is not None for f in ("c_rate", "cycle_number")))
        else:
            negative[prop] += 1
            negative_excerpts.add(excerpt)
        if prop in {"capacity_retention", "specific_capacity"}:
            present = (
                "%" in excerpt
                if prop == "capacity_retention"
                else "ah" in excerpt.lower().replace(" ", "")
            )
            result[
                ("true" if present == bool(targets) else "false")
                + ("_positive" if present else "_negative")
            ] += 1
    return dict(
        excerpts=len(excerpts),
        positive=dict(positive),
        negative=dict(negative),
        reused=len(positive_excerpts & negative_excerpts),
        with_both_conditions=both,
        two_property_presence_only=dict(result),
    )


if __name__ == "__main__":
    print(json.dumps({k: diagnostics(v) for k, v in build()[0].items()}, indent=2, sort_keys=True))
