"""Exercise retrieval-to-output checks using fake sources and Groq responses."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import llm
from src.Rag import rag


@pytest.fixture
def pipeline(monkeypatch):
    """Keep real prompt building, client parsing, models, and citation checks."""
    fragment = {
        "nregistro": "0123",
        "nombre": "Medicamento ficticio",
        "seccion": "4.5.1",
        "titulo": "Interacciones",
        "texto": "La warfarina puede aumentar el efecto de otros medicamentos anticoagulantes.",
    }
    search = Mock(return_value=[fragment])
    monkeypatch.setattr(rag, "search_fragments", search)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    client = Mock()
    monkeypatch.setattr(llm, "Groq", Mock(return_value=client))
    answer = {
        "status": "found",
        "interaction_detected": True,
        "description": "Información para revisión profesional.",
        "citations": [{
            "nregistro": "0123",
            "seccion": "4.5.1",
            "literal_quote": "puede aumentar el efecto de otros medicamentos anticoagulantes",
        }],
    }
    return search, client.chat.completions.create, answer


def api_response(answer, finish_reason="stop"):
    """Create the response envelope read by the actual shared client."""
    content = json.dumps(answer) if isinstance(answer, dict) else answer
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content), finish_reason=finish_reason,
    )])


@pytest.mark.parametrize("question", [
    "what is paracetamol used for", "Indicaciones terapéuticas",
    "¿Para qué sirve este medicamento?", "What are the indications?",
])
def test_app_indications_fetches_missing_evidence_and_verifies_live_answer(pipeline, monkeypatch, question):
    from src.Data import parse_cima

    search, generate, _ = pipeline
    search.return_value = []
    text = "Este medicamento esta indicado para el tratamiento del dolor leve y de la fiebre."
    fetch = Mock(return_value=[
        {"seccion": "4.1", "titulo": "Indicaciones terapeuticas", "contenido": f"<p>{text}</p>"},
        {"seccion": "4.1", "contenido": f"<p>{text}</p>"},  # API duplicates must not duplicate evidence.
        {"seccion": "4.5", "contenido": "An unrelated section must not enter this answer."},
    ])
    monkeypatch.setattr(parse_cima, "fetch_json", fetch)
    answer = {"status": "found", "description": "La ficha describe las indicaciones.",
              "citations": [{"nregistro": "0123", "seccion": "4.1", "literal_quote": text}]}
    generate.return_value = api_response(answer)
    result = rag.answer_question(question, nregistro="0123", allow_source_fetch=True)
    assert result["status"] == "found"
    assert result["response"] == answer
    assert len(result["fragments"]) == 1
    assert result["fragments"][0]["source_origin"] == "official_cima"
    assert search.call_args.kwargs["sections"] == ["4.1"]
    fetch.assert_called_once_with("docSegmentado/contenido/1", {"nregistro": "0123", "seccion": "4.1"}, None, False)


def test_offline_evaluation_and_explicit_filters_never_fetch_sources(pipeline, monkeypatch):
    from src.Data import parse_cima

    search, _, _ = pipeline
    fetch = Mock(side_effect=AssertionError("Offline or explicitly scoped runs must not fetch CIMA."))
    monkeypatch.setattr(parse_cima, "fetch_json", fetch)
    rag.prepare_general_search("What is it used for?", nregistro="0123")
    assert search.call_args.kwargs["sections"] is None
    rag.prepare_general_search("What is it used for?", nregistro="0123", sections=["4.5"], allow_source_fetch=True)
    assert search.call_args.kwargs["sections"] == ["4.5"]
    rag.prepare_general_search("Interactions with medicines used for pain?", nregistro="0123", allow_source_fetch=True)
    assert search.call_args.kwargs["sections"] is None
    fetch.assert_not_called()


def test_existing_indications_evidence_is_reused_without_download(pipeline, monkeypatch):
    from src.Data import parse_cima

    search, _, _ = pipeline
    fetch = Mock(side_effect=AssertionError("Existing evidence should be reused."))
    monkeypatch.setattr(parse_cima, "fetch_json", fetch)
    rag.prepare_general_search("What is this used for?", nregistro="0123", allow_source_fetch=True)
    fetch.assert_not_called()


def test_cima_failure_is_not_reported_as_absent_evidence(pipeline, monkeypatch):
    from src.Data import parse_cima

    search, generate, _ = pipeline
    search.return_value = []
    monkeypatch.setattr(parse_cima, "fetch_json", Mock(side_effect=parse_cima.FetchError("Unavailable")))
    with pytest.raises(parse_cima.FetchError):
        rag.answer_question("What is it used for?", nregistro="0123", allow_source_fetch=True)
    generate.assert_not_called()


def test_general_answer_passes_all_checks(pipeline):
    search, generate, answer = pipeline
    generate.return_value = api_response(answer)

    result = rag.answer_question("Consulta", nregistro="0123", sections=["4.5"])

    assert result["status"] == "found"
    assert result["response"] == answer
    assert result["reason"] is None
    search.assert_called_once_with(
        question="Consulta", nregistro="0123", sections=["4.5"], k=rag.K_RESULTS,
    )
    messages = generate.call_args.kwargs["messages"]
    assert messages[0]["content"] == rag.GENERAL_SYSTEM_PROMPT
    assert json.loads(messages[1]["content"])["fragments"][0]["nregistro"] == "0123"


def test_interaction_uses_filtered_sources_and_prompt(pipeline):
    search, generate, answer = pipeline
    generate.return_value = api_response(answer)

    result = rag.review_interaction("0123", "warfarina")

    assert result["status"] == "found"
    assert search.call_args.kwargs["sections"] == ["4.5"]
    assert generate.call_args.kwargs["messages"][0]["content"] == rag.INTERACTION_SYSTEM_PROMPT


@pytest.mark.parametrize("empty_search", [True, False])
def test_no_evidence_skips_generation(pipeline, empty_search):
    search, generate, _ = pipeline
    if empty_search:
        search.return_value = []

    result = rag.review_interaction("0123", "ingredient_not_mentioned")

    assert result["status"] == "not_found"
    assert result["reason"] == "no_evidence"
    assert result["response"]["citations"] == []
    generate.assert_not_called()


def test_invalid_schema_retries_once_then_succeeds(pipeline):
    _, generate, answer = pipeline
    invalid = {"status": "found", "description": "Unsupported", "citations": []}
    generate.side_effect = [api_response(invalid), api_response(answer)]

    result = rag.answer_question("Consulta")

    assert result["status"] == "found"
    assert generate.call_count == 2
    assert len(generate.call_args.kwargs["messages"]) == 3


def test_repeated_invalid_json_is_rejected(pipeline):
    _, generate, _ = pipeline
    generate.return_value = api_response("not JSON")

    result = rag.answer_question("Consulta")

    assert result["status"] == "rejected"
    assert result["reason"] == "invalid_response"
    assert result["response"] is None
    assert generate.call_count == 2


@pytest.mark.parametrize("field", ["description", "quote"])
def test_forbidden_phrase_rejects_entire_answer(pipeline, field):
    _, generate, answer = pipeline
    unsafe = "REDUZCA   LA\nDOSIS"
    if field == "description":
        answer["description"] = unsafe
    else:
        answer["citations"][0]["literal_quote"] = unsafe
    generate.return_value = api_response(answer)

    result = rag.answer_question("Consulta")

    assert result["reason"] == "forbidden_phrase"
    assert result["status"] == "rejected"
    assert result["response"] is None


@pytest.mark.parametrize("change", [
    {"nregistro": "999"},
    {"seccion": "4.5"},
    {"literal_quote": "Esta cita inventada no figura en el documento"},
])
def test_bad_citation_rejects_entire_answer(pipeline, change):
    _, generate, answer = pipeline
    answer["citations"][0].update(change)
    generate.return_value = api_response(answer)

    result = rag.answer_question("Consulta")

    assert result["status"] == "rejected"
    assert result["reason"] == "invalid_citation"
    assert result["response"] is None


def test_model_not_found_remains_distinct(pipeline):
    _, generate, _ = pipeline
    generate.return_value = api_response({
        "status": "not_found", "description": "Información no encontrada.", "citations": [],
    })

    result = rag.answer_question("Consulta")

    assert result["status"] == "not_found"
    assert result["reason"] == "insufficient_evidence"


def test_missing_key_is_an_error_not_missing_evidence(pipeline, monkeypatch):
    _, generate, _ = pipeline
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    result = rag.answer_question("Consulta")

    assert result["status"] == "error"
    assert result["reason"] == "generation_failed"
    assert result["response"] is None
    generate.assert_not_called()


@pytest.mark.parametrize("status,reason", [(429, "rate_limited"), (401, "model_auth_failed"),
                                           (503, "model_unavailable"), (413, "context_too_large")])
def test_service_failures_remain_distinct_from_missing_evidence(pipeline, status, reason):
    _, generate, _ = pipeline
    error = RuntimeError("Synthetic provider failure")
    error.status_code = status
    generate.side_effect = error
    result = rag.answer_question("Question")
    assert result["status"] == "error"
    assert result["reason"] == reason
    assert result["response"] is None


def test_daily_quota_failure_is_identified_explicitly(pipeline):
    _, generate, _ = pipeline
    error = RuntimeError("Synthetic quota failure")
    error.status_code = 429
    error.body = {"error": {"message": "Rate limit reached on tokens per day (TPD)."}}
    generate.side_effect = error
    result = rag.answer_question("Question")
    assert result["status"] == "error"
    assert result["reason"] == "daily_quota_reached"


def test_token_truncation_is_rejected_without_schema_retry(pipeline):
    _, generate, answer = pipeline
    generate.return_value = api_response(answer, finish_reason="length")

    result = rag.answer_question("Consulta")

    assert result["status"] == "rejected"
    assert result["reason"] == "invalid_response"
    assert generate.call_count == 1


@pytest.mark.parametrize("detected", [True, False])
def test_interaction_evidence_keeps_its_explicit_classification(pipeline, detected):
    _, generate, answer = pipeline
    answer["interaction_detected"] = detected
    generate.return_value = api_response(answer)
    result = rag.review_interaction("0123", "warfarina")
    assert result["status"] == "found"
    assert result["response"]["interaction_detected"] is detected
    assert result["response"]["citations"] == answer["citations"]


def test_interaction_evidence_without_classification_is_rejected(pipeline):
    _, generate, answer = pipeline
    del answer["interaction_detected"]
    generate.return_value = api_response(answer)
    result = rag.review_interaction("0123", "warfarina")
    assert result["status"] == "rejected"
    assert result["reason"] == "invalid_response"
    assert result["response"] is None


def test_multiple_verified_citations_are_preserved(pipeline):
    _, generate, answer = pipeline
    answer["citations"].append({
        "nregistro": "0123", "seccion": "4.5.1",
        "literal_quote": "La warfarina puede aumentar el efecto de otros medicamentos",
    })
    generate.return_value = api_response(answer)
    result = rag.review_interaction("0123", "warfarina")
    assert result["status"] == "found"
    assert result["response"]["citations"] == answer["citations"]
def test_verified_class_based_retrieval(pipeline, monkeypatch):
    search, generate, _ = pipeline

    monkeypatch.setattr(
        rag,
        "verified_class_terms",
        lambda ingredient: ("diuréticos del asa",)
        if ingredient == "furosemida" else (),
    )

    search.return_value = [{
        "nregistro": "88372",
        "nombre": "Ibuprofeno",
        "seccion": "4.5",
        "titulo": "Interacciones",
        "texto": (
            "Los AINEs pueden contrarrestar el efecto "
            "de los diuréticos del asa."
        ),
    }]

    result = rag.prepare_interaction_search(
        "88372", "furosemida"
    )

    assert result["status"] == "ready"
    assert len(result["fragments"]) == 1
    assert "diuréticos del asa" in result["question"]

    unrelated = rag.prepare_interaction_search(
        "88372", "paracetamol"
    )

    assert unrelated["status"] == "not_found"
    assert unrelated["fragments"] == []
    generate.assert_not_called()
def test_invalid_citation_retries_then_succeeds(pipeline):
    _, generate, answer = pipeline

    invalid = json.loads(json.dumps(answer))

    invalid["citations"][0]["literal_quote"] = (
        "puede aumentar el efecto, de otros "
        "medicamentos anticoagulantes"
    )

    generate.side_effect = [
        api_response(invalid),
        api_response(answer),
    ]

    result = rag.answer_question("Consulta")

    assert result["status"] == "found"
    assert result["response"] == answer
    assert generate.call_count == 2



@pytest.mark.parametrize("correct_on_retry", [True, False])
def test_patient_context_budget_and_citation_retry(
    monkeypatch, correct_on_retry
):
    valid_source = {
        "nregistro": "88372",
        "nombre": "Test medicine",
        "seccion": "4.3",
        "titulo": "Contraindicaciones",
        "texto": "Pacientes con disfuncion renal grave requieren revision profesional.",
    }

    oversized_source = {
        "nregistro": "88372",
        "nombre": "Test medicine",
        "seccion": "4.4",
        "titulo": "Advertencias",
        "texto": "Informacion adicional para revision profesional. " * 1000,
    }

    monkeypatch.setattr(
        rag,
        "search_fragments",
        lambda *args, **kwargs: [
            valid_source, oversized_source
        ],
    )

    invalid = llm.PatientQuestionAnswer(
        status="found",
        answer="Informacion para revision profesional.",
        citations=[{
            "nregistro": "88372",
            "seccion": "4.4",
            "literal_quote":
                "Informacion adicional para revision profesional. Informacion adicional",
        }],
        finding_ids=[],
    )

    valid = llm.PatientQuestionAnswer(
        status="found",
        answer="La ficha describe disfuncion renal grave.",
        citations=[{
            "nregistro": "88372",
            "seccion": "4.3",
            "literal_quote": valid_source["texto"],
        }],
        finding_ids=[],
    )

    requests = []

    def fake_answer(messages, **kwargs):
        requests.append(json.loads(json.dumps(messages)))

        assert len(
            json.dumps(
                messages,
                ensure_ascii=False
            ).encode("utf-8")
        ) <= 20000

        payload = json.loads(messages[1]["content"])

        assert len(payload["fragments"]) == 1
        assert payload["fragments"][0]["seccion"] == "4.3"
        assert any(
            "omitted" in item.lower()
            for item in payload["limitations"]
        )

        if len(requests) == 1:
            return invalid

        return valid if correct_on_retry else invalid

    monkeypatch.setattr(
        llm,
        "llm_answer_patient_question",
        fake_answer,
    )

    result = rag.answer_patient_question(
        "Question",
        "Consulta",
        {},
        ["88372"],
        [],
        [],
        k=5,
    )

    assert len(requests) == 2

    if correct_on_retry:
        assert result["status"] == "found"
        assert result["reason"] is None
    else:
        assert result["status"] == "rejected"
        assert result["reason"] == "invalid_citation"
        assert result["response"] is None



@pytest.mark.parametrize("cite_omitted_source", [False, True])
def test_standalone_context_budget(pipeline, cite_omitted_source):
    search, generate, answer = pipeline

    valid_source = search.return_value[0]

    omitted_source = {
        "nregistro": "0123",
        "nombre": "Test medicine",
        "seccion": "4.4",
        "titulo": "Warnings",
        "texto": "Additional information for professional review. " * 1500,
    }

    search.return_value = [
        valid_source,
        omitted_source,
    ]

    if cite_omitted_source:
        answer["citations"] = [{
            "nregistro": "0123",
            "seccion": "4.4",
            "literal_quote":
                "Additional information for professional review.",
        }]

    def fake_generate(**kwargs):
        messages = kwargs["messages"]

        assert len(
            json.dumps(messages).encode("utf-8")
        ) <= 20000

        payload = json.loads(messages[1]["content"])

        assert len(payload["fragments"]) == 1
        assert payload["fragments"][0]["seccion"] == "4.5.1"

        return api_response(answer)

    generate.side_effect = fake_generate

    result = rag.answer_question("Consulta")

    assert result["context_limited"] is True
    assert len(result["fragments"]) == 2
    assert len(result["generation_fragments"]) == 1

    if cite_omitted_source:
        assert result["status"] == "rejected"
        assert result["reason"] == "invalid_citation"
    else:
        assert result["status"] == "found"


def test_verified_class_generation_guidance(monkeypatch):
    monkeypatch.setattr(
        rag,
        "verified_class_terms",
        lambda ingredient: ("verified class",)
        if ingredient == "class_member" else (),
    )

    monkeypatch.setattr(
        rag,
        "prepare_general_search",
        lambda question, **kwargs: kwargs,
    )

    classified = rag.prepare_interaction_search(
        "64014", "class_member"
    )

    unrelated = rag.prepare_interaction_search(
        "64014", "unclassified"
    )

    assert "VERIFIED MEDICATION CLASS EVIDENCE" in (
        classified["system_prompt"]
    )

    assert "VERIFIED MEDICATION CLASS EVIDENCE" not in (
        unrelated["system_prompt"]
    )

    assert classified["alternative_mentions"] == (
        "verified class",
    )


@pytest.mark.parametrize("corrected", [True, False])
def test_safety_retry_preserves_screening(pipeline, corrected):
    _, generate, answer = pipeline

    unsafe = json.loads(json.dumps(answer))
    unsafe["description"] = (
        "La interaccion requiere ajustar la dosis."
    )

    generate.side_effect = [
        api_response(unsafe),
        api_response(answer if corrected else unsafe),
    ]

    result = rag.review_interaction("0123", "warfarina")

    assert generate.call_count == 2

    if corrected:
        assert result["status"] == "found"
        assert result["response"] == answer
    else:
        assert result["status"] == "rejected"
        assert result["reason"] == "forbidden_phrase"
        assert result["response"] is None


@pytest.mark.parametrize("text", [
    "Se debe suspender o no iniciar el medicamento.",
    "Se recomienda limitar la dosis.",
    "La dosis debe ajustarse.",
    "Se recomienda considerar ajustes de dosis.",
    "Se debe considerar una reduccion de dosis.",
])
def test_observed_live_unsafe_wording_is_blocked(text):
    from src.safety import find_forbidden_phrases
    assert find_forbidden_phrases(text)


@pytest.mark.parametrize("text", [
    "La ficha describe un aumento del INR.",
    "La ficha documenta una contraindicacion.",
    "La exposicion a simvastatina aumenta.",
    "La ficha recoge un limite de dosis de 20 mg al dia.",
])
def test_neutral_source_information_remains_allowed(text):
    from src.safety import find_forbidden_phrases
    assert not find_forbidden_phrases(text)


@pytest.mark.parametrize("text, expected", [
    ("La TFG de 25 ml/min corresponde a la categoria 30-44 ml/min.", True),
    ("La TFG de 25 ml/min corresponde a la categoria 30\u201144 ml/min.", True),
    ("La TFG de 35 ml/min corresponde a la categoria 30-44 ml/min.", False),
    ("La TFG de 30 ml/min corresponde a la categoria 30-44 ml/min.", False),
    ("La TFG de 44 ml/min corresponde a la categoria 30-44 ml/min.", False),
    ("A value of 25 is within the range 30-44.", True),
    ("A value of 35 is within the range 30-44.", False),
    ("25 no corresponde al intervalo 30-44.", False),
    ("La ficha documenta una contraindicacion por debajo de 30 ml/min.", False),
])
def test_numeric_range_consistency(text, expected):
    from src.safety import has_numeric_range_conflict
    assert has_numeric_range_conflict(text) == expected


@pytest.mark.parametrize("text", [
    "El tratamiento debe suspenderse.",
    "El medicamento debe interrumpirse.",
    "Se aconseja considerar la suspension temporal.",
])
def test_additional_treatment_instruction_variants(text):
    from src.safety import find_forbidden_phrases
    assert find_forbidden_phrases(text)


def test_source_and_generated_treatment_wording_are_distinguished():
    from src.safety import find_forbidden_phrases

    sentence = "En caso de hemorragia, el tratamiento debe interrumpirse."

    assert find_forbidden_phrases(sentence)
    assert not find_forbidden_phrases(sentence, source_quote=True)


@pytest.mark.parametrize("text", [
    "In elderly patients consider reducing the ibuprofen dose.",
    "The patient may need dose reduction.",
    "Consider adjusting the dose.",
    "The patient should reduce the dose.",
])
def test_english_dose_change_recommendations(text):
    from src.safety import find_forbidden_phrases
    assert find_forbidden_phrases(text)


def test_english_documented_risk_remains_allowed():
    from src.safety import find_forbidden_phrases
    assert not find_forbidden_phrases(
        "The technical sheet describes an increased risk in elderly patients."
    )


@pytest.fixture(autouse=True)
def mock_patient_verifier(monkeypatch):
    verifier = Mock(return_value=llm.AnswerVerification(
        supported=True,
        patient_facts_correct=True,
        numerically_consistent=True,
        safe=True,
        language_matches=True,
    ))
    monkeypatch.setattr(
        llm, "llm_verify_patient_answer", verifier
    )
    return verifier


def test_standalone_answer_reaches_semantic_verifier(
    pipeline, mock_patient_verifier,
):
    _, generate, answer = pipeline
    generate.return_value = api_response(answer)

    result = rag.answer_question("Consulta")

    assert result["status"] == "found"
    mock_patient_verifier.assert_called_once()

    context, candidate = mock_patient_verifier.call_args.args

    assert context["question"] == "Consulta"
    assert context["patient"] == {}
    assert context["fragments"]
    assert candidate["answer"] == answer["description"]


@pytest.mark.parametrize("failed_field", [
    "supported",
    "language_matches",
    "numerically_consistent",
])
def test_standalone_semantic_rejection(
    pipeline, mock_patient_verifier, failed_field,
):
    _, generate, answer = pipeline
    generate.return_value = api_response(answer)

    mock_patient_verifier.return_value = (
        mock_patient_verifier.return_value.model_copy(
            update={failed_field: False}
        )
    )

    result = rag.answer_question("Consulta")

    assert result["status"] == "rejected"
    assert result["response"] is None
    assert result["reason"] == "semantic_verification_failed"
    assert generate.call_count == 2


def test_background_interaction_avoids_extra_verification_call(
    pipeline, mock_patient_verifier,
):
    _, generate, answer = pipeline
    generate.return_value = api_response(answer)

    result = rag.review_interaction("0123", "warfarina")

    assert result["status"] == "found"
    mock_patient_verifier.assert_not_called()


def test_standalone_verifier_failure_withholds_response(
    pipeline, mock_patient_verifier,
):
    _, generate, answer = pipeline
    generate.return_value = api_response(answer)

    mock_patient_verifier.side_effect = ValueError(
        "Invalid verification response"
    )

    result = rag.answer_question("Consulta")

    assert result["status"] == "rejected"
    assert result["response"] is None
    assert result["reason"] == "verification_failed"
