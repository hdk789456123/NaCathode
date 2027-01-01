from __future__ import annotations

from backend.config.settings import AppSettings
from backend.workflows.research.policies.evidence import EvidencePolicySettings


def test_app_settings_use_confidence_answers_and_no_longer_expose_refusal_switches() -> None:
    settings = AppSettings(_env_file=None)

    assert not hasattr(settings, "no_evidence_policy")
    assert not hasattr(settings, "allow_ungrounded_answer")
    policy = EvidencePolicySettings.from_app_settings(settings)
    assert not hasattr(policy, "no_evidence_policy")
    assert not hasattr(policy, "allow_ungrounded_answer")
    assert policy.mcp_pre_answer_enabled is True
    assert policy.min_local_evidence_docs == 1
    assert policy.min_external_evidence_items == 1


def test_removed_environment_switches_cannot_restore_app_refusals(monkeypatch) -> None:
    from backend.workflows.research.contracts import RetrievedContext
    from backend.workflows.research.policies.evidence import AnswerMode, decide_evidence_policy

    monkeypatch.setenv("NO_EVIDENCE_POLICY", "refuse")
    monkeypatch.setenv("ALLOW_UNGROUNDED_ANSWER", "false")
    settings = AppSettings(_env_file=None)
    policy = EvidencePolicySettings.from_app_settings(settings)
    decision = decide_evidence_policy(
        retrieved=RetrievedContext(), settings=policy, external_attempted=True
    )
    assert decision.answer_mode is AnswerMode.UNGROUNDED_WARNING
    assert decision.should_call_llm
