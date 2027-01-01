"""A-pool verification-only ablation. Identical model requests share the first receipt."""

import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document

from backend.infrastructure.research.planning import PlanSchema
from backend.infrastructure.research.verification import (
    RegistryJudgeAdapter,
    RegistrySelfRAGAdapter,
    VerificationService,
)
from backend.infrastructure.verification.runtime import VerificationRuntimeSettings
from backend.workflows.research.contracts import AnswerDraft, RetrievedContext
from scripts.v13_explore_inputs import OUT, check, d, read, save
from scripts.v13_explore_qa import ROSTER, Budget, digest, packet, serial

HERE = OUT / "agent"


class Model:
    def __init__(self, budget):
        self.budget = budget
        self.keys = []
        self.error = None

    def is_configured(self, role):
        return True

    def get(self, role, **options):
        self.schema = options.get("output_schema")
        return self

    def invoke(self, messages):
        msg = [
            dict(role="user" if m.type == "human" else "system", content=m.content)
            for m in messages
        ]
        if self.schema:
            msg[0]["content"] += "\nReturn JSON conforming to " + serial(self.schema)
        k = digest(serial(msg).encode()) + ("-agentjudge" if self.schema else "-reflection")
        self.keys.append(k)
        raw = OUT / "responses" / (k + ".json")
        try:
            if raw.exists():
                check(k in self.budget.keys, "receipt")
                reply = read(raw)
            else:
                reply = self.budget.call(k, "judge", msg, limit=1200 if self.schema else 2300)
            return SimpleNamespace(
                content=reply["content"], response_metadata={"finish_reason": reply["finish"]}
            )
        except Exception as exc:
            self.error = exc
            raise


def run(live):
    check(d.sha(OUT / "roster.json") == ROSTER, "scope")
    cases = read(OUT / "roster.json")[:4]
    check(all(x["pool"] == "A" for x in cases), "A")
    settings = VerificationRuntimeSettings(True, 5, True, 0.8, 0.3, True)
    scope = dict(
        script=d.sha(Path(__file__)),
        roster=ROSTER,
        case_count=len(cases),
        protocol="Q4 A pilot draft, same retrieved context for second lookup; full and one verification component off, cache identical calls; no new primary answers.",
    )
    if not live:
        HERE.mkdir()
        save(HERE / "scope.json", scope)
        return
    check(read(HERE / "scope.json") == scope, "freeze")
    b = Budget()
    model = Model(b)
    stats = []
    for x in cases:
        first = read(OUT / "answers" / (x["id"] + "-Q4.json"))
        src, req = packet(x, "Q4")
        check(first["prompt"] == digest(serial(req).encode()), "frozen")
        ctx = RetrievedContext(
            documents=[
                Document(
                    page_content=s["text"],
                    metadata=dict(paper_id=x["paper"], source_name=x["paper"]),
                )
                for s in src.values()
            ]
        )
        text = first["answer"]["answer"]
        for off in ["none", "crag_enabled", "self_rag_enabled", "llm_judge_enabled"]:
            setting = replace(settings, **{off: False}) if off != "none" else settings
            service = VerificationService(
                setting,
                SimpleNamespace(retrieve=lambda ctx=ctx, **kwargs: ctx),
                RegistryJudgeAdapter(model),
                RegistrySelfRAGAdapter(model),
            )
            start = len(model.keys)
            outcome = service.verify(
                query=x["question"],
                answer=AnswerDraft(text=text, result={"answer": text}),
                retrieved=ctx,
                plan=PlanSchema(),
            )
            if model.error:
                raise model.error
            entry = dict(
                id=x["id"],
                off=off,
                refined=outcome.refined_retrieved is not None,
                reflections=len(outcome.self_rag),
                judged=bool(outcome.llm_judge),
                revised=outcome.revised_answer is not None,
                supported=outcome.trust_report.answer_supported,
                keys=model.keys[start:],
            )
            stats.append(entry)
            print(
                x["id"], off, entry["supported"], entry["judged"], len(set(model.keys)), flush=True
            )
    b.client.close()
    save(HERE / "report.json", stats)


if __name__ == "__main__":
    os.umask(0o077)
    run(sys.argv[1:] == ["--authorized-once"])
