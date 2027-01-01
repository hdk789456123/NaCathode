"""Independent examples of cross-sentence PDF protocol verification."""

import pytest

from backend.infrastructure.ingestion.llm_extraction.dual_evidence import verify
from backend.infrastructure.ingestion.llm_extraction.router import Chunk
from backend.infrastructure.ingestion.llm_extraction.schemas import MeasurementRecord

RESULT = "AX delivered a capacity of 132 mAh/g at 30 mA/g."
SUMMARY = "AX showed a capacity of 132 mAh/g at 30 mA/g within 1.6–4.1 V."
FIGURE = "Fig. 5d shows the cycling performances of the AX and BX electrodes at 30 mA/g between 1.6 and 4.1 V."
GROUP = "The electrochemical performance of AX and BX electrodes was tested in the voltage range of 1.6-4.1 V."
METHOD = "Galvanostatic charge-discharge tests were performed on a tester (instrument 58) within a voltage window of 1.6-4.1 V at 23 °C."
WINDOW = ["voltage_low_V", "voltage_high_V"]


def run(first, result=RESULT, *, lead="", proofs=(), **updates):
    pages = [Chunk("p", 1, "text", first, "p1"), Chunk("p", 2, "text", lead + result, "p2")]
    values = dict(
        paper_id="p",
        material_mention="AX",
        property="specific_capacity",
        value=132,
        unit="mAh/g",
        evidence_quote=result,
        evidence_page=2,
        grounding_status="pass",
        cell_type="half",
        chunk_id="p2",
        current_density_mA_g=30,
        voltage_low_V=1.6,
        voltage_high_V=4.1,
        condition_evidence=list(proofs),
    )
    r = MeasurementRecord(**(values | updates))
    out, audit = verify(r, pages, [], sample_names=("AX", "BX", "CX"), pdf_v3=True)
    assert out.evidence_quote == result and out.evidence_page == 2
    assert (out.voltage_low_V is None) == (out.voltage_high_V is None)
    assert audit["proposed_evidence"] == list(proofs)
    return out, audit


@pytest.mark.parametrize(
    "text",
    [
        SUMMARY,
        SUMMARY.replace("30 mA/g", "0.03 A/g"),
        SUMMARY.replace("30 mA/g", "30 mA \xadg−1"),
        SUMMARY.replace(
            "132 mAh/g at 30 mA/g", "(132 mAh/g at 30 mA/g) and high retention (88% over 50 cycles)"
        ),
    ],
)
def test_same_experiment_has_contiguous_independent_evidence(text):
    r, a = run(text)
    assert r.voltage_high_V == 4.1 and r.cycle_number is None
    assert a["condition_sources"][WINDOW[0]] == a["condition_sources"][WINDOW[1]]
    assert r.condition_evidence[0].quote == text and r.condition_evidence[0].page == 1
    assert r.condition_evidence[0].fields == WINDOW
    assert a["window_binding"] == "repeated_measurement"


@pytest.mark.parametrize(
    "bad",
    [
        SUMMARY.replace("AX", "BX"),
        SUMMARY.replace("AX", "AX-3"),
        SUMMARY.replace("AX", "AX and BX"),
        SUMMARY.replace("132", "132.1"),
        SUMMARY.replace("30 mA/g", "60 mA/g"),
        SUMMARY.replace(" at 30 mA/g", ""),
        SUMMARY.replace("30 mA/g", "30 mA/g after 50 cycles"),
        SUMMARY.replace("AX", "Aged AX"),
        SUMMARY.replace("AX", "AX full cells"),
        SUMMARY.replace("AX", "In previous studies AX"),
        SUMMARY.replace("AX", "During CV AX"),
        SUMMARY.replace("AX", "For in situ XRD AX"),
        SUMMARY.replace("AX", "Except for AX, BX"),
        SUMMARY.replace("within", "at redox peaks between"),
        SUMMARY.replace("1.6–4.1", "1.6–4.1 V and 2–4.3"),
        "References [1] " + SUMMARY,
        SUMMARY + " " + SUMMARY.replace("4.1", "4.2"),
        SUMMARY + " Full cells were evaluated separately.",
    ],
)
def test_no_match_no_window(bad):
    r, _ = run(bad)
    assert r.voltage_low_V is None


def test_never_infer_a_missing_proposal_or_use_unbound_measurement():
    assert run(SUMMARY, voltage_high_V=None)[0].voltage_low_V is None
    assert run(SUMMARY, grounding_status="partial")[0].voltage_low_V is None
    assert (
        run(SUMMARY, result="The sample delivered 132 mAh/g at 30 mA/g.")[0].voltage_low_V is None
    )
    assert run(SUMMARY, result="AX delivered 132 mAh/g.")[0].voltage_low_V is None


def test_explicit_conflict_takes_priority_over_restatement():
    other = "AX half-cells were cycled between 1.6 and 4.3 V."
    proof = dict(page=1, quote=other, fields=WINDOW)
    assert run(SUMMARY + " " + other, proofs=[proof])[0].voltage_low_V is None


def figure(text=FIGURE, between="", **updates):
    return run(
        "Methods.",
        "AX delivered 132 mAh/g in the first cycle.",
        lead=text + " " + between,
        proofs=[dict(page=2, quote=text, fields=["current_density_mA_g", *WINDOW])],
        cycle_number=1,
        **updates,
    )


def test_shared_figure_protocol_only_for_its_named_following_result():
    r, a = figure(between="BX delivered 95 mAh/g in the first cycle. ")
    assert r.current_density_mA_g == 30 and r.voltage_high_V == 4.1
    assert a["window_binding"] == "figure_series"
    assert r.condition_evidence[0].quote == FIGURE


@pytest.mark.parametrize(
    "text",
    [
        FIGURE.replace("AX and BX", "BX and CX"),
        FIGURE.replace("30", "60"),
        FIGURE.replace("30", "15 and 30"),
        FIGURE.replace("cycling", "CV"),
        FIGURE.replace("AX and BX", "AX compared to BX"),
        FIGURE.replace("electrodes", "full cells"),
        FIGURE.replace(" V.", " V, respectively."),
    ],
)
def test_ambiguous_figure_never_used(text):
    assert figure(text)[0].voltage_low_V is None


@pytest.mark.parametrize(
    "between",
    [
        "Fig. 6 shows a different protocol. ",
        "We then tested AX at 100 mA/g. ",
        "In full cells, the trend reversed. ",
    ],
)
def test_figure_cannot_cross_protocol_change(between):
    assert figure(between=between)[0].voltage_low_V is None


def test_named_group_and_consistent_global_method():
    proof = dict(page=1, quote=METHOD.replace(" (instrument 58)", "..."), fields=["temperature_C"])
    r, a = run(METHOD + " " + GROUP, temperature_C=23, proofs=[proof])
    assert r.voltage_high_V == 4.1 and r.temperature_C == 23
    assert a["window_binding"] == "shared_method"
    assert {p.quote for p in r.condition_evidence} == {METHOD, GROUP}


@pytest.mark.parametrize(
    "group",
    [
        GROUP.replace("AX and BX", "BX and CX"),
        GROUP.replace("4.1", "4.4"),
        GROUP.replace("tested", "tested at 1 C"),
        GROUP.replace("tested", "tested only for BX"),
        GROUP.replace("AX and BX", "AX versus BX"),
        GROUP + " " + GROUP.replace("4.1", "4.4"),
        GROUP + " Full cells were assembled.",
    ],
)
def test_method_alone_cannot_prove_group_window(group):
    assert run(METHOD + " " + group)[0].voltage_low_V is None


@pytest.mark.parametrize(
    "bad",
    [
        SUMMARY.replace("capacity", "charge capacity"),
        SUMMARY.replace("AX", "AX without coating"),
        SUMMARY.replace("AX", "AX mixed with BX"),
        SUMMARY.replace("AX", "AX half-cells at 50 °C"),
        SUMMARY.replace("at 30 mA/g", "at 30 mA/g and 90 mA/g"),
        SUMMARY.replace("AX", "AX as reported in the literature"),
        SUMMARY.replace("AX", "AX and an unnamed control"),
        SUMMARY.replace("AX", "AX in a different electrolyte"),
        SUMMARY.replace("AX", "AX in the second cycle"),
        SUMMARY.replace("AX", "AX in a full battery"),
    ],
)
def test_different_branch_or_phase(bad):
    assert (
        run(bad, result="AX delivered a discharge capacity of 132 mAh/g at 30 mA/g.")[
            0
        ].voltage_low_V
        is None
    )


def test_different_current_in_retention_clause_is_not_a_capacity_condition():
    text = "AX delivered 132 mAh/g and retained 90% at 30 mA/g within 1.6-4.1 V."
    assert run(text)[0].voltage_low_V is None


def test_common_window_requires_two_independent_and_consistent_sentences():
    assert run(GROUP)[0].voltage_low_V is None
    assert run(METHOD)[0].voltage_low_V is None
    assert run(METHOD + " " + GROUP + " " + SUMMARY.replace("4.1", "4.5"))[0].voltage_low_V is None
    assert run(METHOD + " " + GROUP.replace(" V.", " V for BX."))[0].voltage_low_V is None


def test_figure_with_hidden_alternate_test_must_not_give_only_the_window():
    assert figure(between="BX delivered 95 mAh/g during a separate test. ")[0].voltage_low_V is None


def test_sample_must_be_subject_of_repeated_measurement():
    text = "The sample gave a capacity of 132 mAh/g within 1.6-4.1 V at 30 mA/g, corresponding to the amount in AX."
    assert run(text)[0].voltage_high_V is None


def test_shared_method_cannot_overrule_specific_window():
    different = "AX was cycled at 30 mA/g between 2.0 and 4.2 V."
    assert run(METHOD + " " + GROUP + " " + different)[0].voltage_low_V is None


def test_figure_cannot_override_conflicting_value_in_proof():
    other = "AX was cycled at 60 mA/g."
    proofs = [
        dict(page=2, quote=FIGURE, fields=["current_density_mA_g", *WINDOW]),
        dict(page=1, quote=other, fields=["current_density_mA_g"]),
    ]
    r, _ = run(
        other,
        "AX delivered 132 mAh/g in the first cycle.",
        lead=FIGURE + " ",
        proofs=proofs,
        cycle_number=1,
    )
    assert r.voltage_high_V is None and r.current_density_mA_g is None
