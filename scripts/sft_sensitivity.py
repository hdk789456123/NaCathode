"""Secondary, descriptive sensitivity analysis. Never modify primary scores."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from scripts.sft_comparison import normalized, report, score


def variant(candidate, reference):
    """Classify expanded mentions without treating substring matches as equivalence."""
    label = unicodedata.normalize("NFKC", candidate).strip()
    shorter = re.sub(r"\s+(?:cathode(?: material)?|electrode|composition)$", "", label, flags=re.I)
    if normalized(shorter) == normalized(reference):
        return "generic_suffix"
    if normalized(reference) in normalized(candidate):
        return "other_expansion"
    return "different_or_short"


def analyze(dest):
    result = report(dest, "BC")
    refs = json.loads((dest / "input/references.json").read_bytes())
    summary = {}
    for g in "BC":
        counts = Counter()
        for key, truth in refs.items():
            if not truth:
                continue
            text = json.loads((dest / g / (key + ".json")).read_bytes())["text"]
            row = score(text, truth)
            if row["complete"]:
                counts["primary"] += 1
                continue
            if row["schema_ok"] and not row["material"]:
                obj = json.loads(text)
                items = obj["measurements"]
                if len(items) == 1:
                    expected = truth[0]["material_mention"]
                    given = items[0]["material_mention"]
                    items[0]["material_mention"] = expected
                    if score(json.dumps(obj), truth)["complete"]:
                        counts[variant(given, expected)] += 1
                        continue
            counts["other_fields"] += 1
        assert counts["primary"] == result[g]["metrics"]["complete"][0]
        summary[g] = dict(
            categories=dict(counts),
            generic_only=counts["primary"] + counts["generic_suffix"],
            ignoring_material=sum(counts.values()) - counts["other_fields"],
            positives=sum(counts.values()),
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
