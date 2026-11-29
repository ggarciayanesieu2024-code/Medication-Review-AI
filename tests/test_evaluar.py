"""Check evaluation scoring without an index, downloads or live API calls."""

import sys
import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from src.Evaluation.evaluar import (
    check_benchmark, evaluate_cases, score_retrieval,
    summarise_results, summary_markdown,
)


def test_source_scoring_counts_unique_exact_sections():
    sources = [{"nregistro": "1", "seccion": "4.5"},
               {"nregistro": "1", "seccion": "4.5.1"}]
    assert score_retrieval([sources[0], sources[0]], sources) == {
        "source_hit": True, "source_recall": 0.5, "source_mrr": 1.0,
    }
    assert score_retrieval([], sources) == {"source_hit": False, "source_recall": 0.0, "source_mrr": 0.0}
    assert score_retrieval(sources, []) == {"source_hit": None, "source_recall": None, "source_mrr": None}
    unrelated = {"nregistro": "2", "seccion": "4.5"}
    assert score_retrieval([unrelated, sources[0]], sources)["source_mrr"] == 0.5


def test_empty_benchmark_has_no_invented_scores():
    run = evaluate_cases([])
    assert run["results"] == []
    assert run["summary"]["source_hit"] is None
    assert run["summary"]["source_hit_cases"] == 0


def test_retrieval_only_never_generates(monkeypatch):
    source = {"nregistro": "1", "seccion": "4.5"}
    calls = []

    def prepare(question, **kwargs):
        calls.append((question, kwargs))
        return {"status": "ready", "fragments": [source]}

    def forbidden(*args, **kwargs):
        pytest.fail("Retrieval-only evaluation must not generate an answer.")

    monkeypatch.setitem(sys.modules, "src.Rag.rag", SimpleNamespace(
        prepare_general_search=prepare, prepare_interaction_search=forbidden,
        answer_question=forbidden, review_interaction=forbidden,
    ))
    case = {"id": "a", "question": "Question", "expected_sources": [source],
            "expected_status": "found"}
    run = evaluate_cases([case], k=5)
    assert calls[0][1]["k"] == 5
    assert run["summary"]["source_hit"] == 1.0
    assert run["summary"]["status_match"] is None


def test_generation_failures_never_become_correct_negatives(monkeypatch):
    def answer(question, **kwargs):
        raise RuntimeError("Unavailable retrieval resource")

    def interaction(*args, **kwargs):
        return {"status": "rejected", "reason": "invalid_citation",
                "fragments": [], "response": None}

    monkeypatch.setitem(sys.modules, "src.Rag.rag", SimpleNamespace(
        prepare_general_search=None, prepare_interaction_search=None,
        answer_question=answer, review_interaction=interaction,
    ))
    cases = [
        {"id": "a", "question": "Question", "expected_status": "not_found"},
        {"id": "b", "task": "interaction", "nregistro": "1", "ingredient": "x",
         "expected_interaction_detected": False},
    ]
    run = evaluate_cases(cases, mode="live", grade_answers=False)
    assert run["summary"]["errors"] == 1
    assert run["summary"]["rejected"] == 1
    assert run["results"][0]["status_match"] is False
    assert run["results"][1]["interaction_match"] is False
    assert run["summary"]["source_hit_cases"] == 0


def test_invalid_labels_fail_before_execution():
    with pytest.raises(ValueError, match="boolean"):
        evaluate_cases([{"id": "a", "question": "Q", "expected_interaction_detected": "false"}])
    with pytest.raises(ValueError, match="unique"):
        evaluate_cases([{"id": "a"}, {"id": "a"}])


def test_summary_exposes_unscored_failures_and_missing_labels():
    source = {"nregistro": "1", "seccion": "4.5"}
    rows = [
        {"id": "a", "case": {"expected_sources": [source]}, "status": "ready",
         **score_retrieval([source], [source])},
        {"id": "b", "case": {"expected_sources": [source]}, "status": "error"},
        {"id": "c", "case": {}, "status": "not_found"},
    ]
    summary = summarise_results(rows)
    assert summary["source_hit"] == 1.0
    assert summary["source_hit_cases"] == 1
    assert summary["source_hit_all"] == 0.5
    assert summary["source_labelled_cases"] == 2
    assert summary["source_unscored_cases"] == 1
    assert summary["completed"] == 2
    evaluation = {"summary": summary, "settings": {"generate": False}}
    text = summary_markdown(evaluation, retrieval=True)
    assert "100.0% (1/1)" in text
    assert "50.0% (1/2)" in text
    assert "Not run (generation/grading disabled" in summary_markdown(evaluation)


def test_snapshot_check_detects_source_and_label_drift_without_rewriting(tmp_path):
    folder = tmp_path / "src/Evaluation"
    folder.mkdir(parents=True)
    data = tmp_path / "data/processed"
    data.mkdir(parents=True)
    fragments = [{"nregistro": "1", "seccion": "4.5", "texto": "Original evidence"}]
    source = data / "fragmentos_cima.json"
    source.write_text(json.dumps(fragments), encoding="utf-8")
    manifest = {
        "fragments": 1, "registrations": 1, "rag_cases": {"development": 1},
        "sha256": {"data/processed/fragmentos_cima.json": sha256(source.read_bytes()).hexdigest()},
    }
    manifest_path = folder / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    original_manifest = manifest_path.read_bytes()
    case = {"id": "a", "question": "Q", "expected_sources": [{"nregistro": "1", "seccion": "4.5"}],
            "evidence": [{"fragment_id": "1_4.5", "text_sha256": sha256(b"Original evidence").hexdigest()}]}
    check = check_benchmark([case], root=tmp_path)
    assert check["status"] == "ok"
    assert check["evidence_checked"] == 1
    assert check["case_design"][0]["eligible_sources"] == 1
    fragments[0]["texto"] = "Changed evidence"
    source.write_text(json.dumps(fragments), encoding="utf-8")
    check = check_benchmark([case], root=tmp_path)
    assert check["status"] == "warning"
    assert any("Snapshot hash changed" in issue for issue in check["issues"])
    assert any("evidence text changed" in issue for issue in check["issues"])
    assert manifest_path.read_bytes() == original_manifest
    source.unlink()
    assert check_benchmark([case], root=tmp_path)["status"] == "warning"


def test_benchmark_variants_keep_reserved_cases_separate():
    from src.config import PROJECT_ROOT

    cases = json.loads((PROJECT_ROOT / "src/Evaluation/evaluation_cases.json").read_text(encoding="utf-8"))
    by_id = {case["id"]: case for case in cases}
    variants = [case for case in cases if case.get("derived_from")]
    assert variants
    assert any(len(case["expected_sources"]) > 1 for case in variants)
    for case in variants:
        assert case["split"] == "development"
        assert case.get("nregistro") is None and case.get("sections") is None
        assert all(by_id[parent]["split"] == "development" for parent in case["derived_from"])
        assert case["evidence"]


# Final-answer evaluation uses stand-ins for both generation and grading.
def labelled_case():
    return {"id": "TEXT", "task": "general", "question": "Question",
            "reference_answer": "Expected meaning", "must_include": ["Required fact"],
            "must_not_include": ["Unsupported claim"], "expected_status": "found",
            "expected_sources": [{"nregistro": "1", "seccion": "4.5"}]}


def mock_generation(monkeypatch, output):
    from unittest.mock import Mock
    run = Mock(side_effect=output if isinstance(output, list) else None,
               return_value=output if not isinstance(output, list) else None)
    monkeypatch.setitem(sys.modules, "src.Rag.rag", SimpleNamespace(
        answer_question=run, review_interaction=run,
        prepare_general_search=run, prepare_interaction_search=run))
    return run


def grade(correct=True):
    from src.Evaluation.evaluar import AnswerGrade
    return AnswerGrade(reference_match=correct, required_points_met=[correct],
                       forbidden_points_present=[False], explanation="Meaning matches." if correct else "Missing fact.")


@pytest.mark.parametrize("stage", ["generation", "grading", "patient"])
@pytest.mark.parametrize("limit", ["daily_quota_reached", "rate_limited"])
def test_live_limit_preserves_current_failure_and_skips_remaining_cases(monkeypatch, stage, limit):
    from unittest.mock import Mock
    import httpx
    from groq import RateLimitError
    from src.Evaluation import evaluar

    first = labelled_case()
    second = {**labelled_case(), "id": "NEXT"}
    output = {"status": "found", "reason": None, "fragments": first["expected_sources"],
              "response": {"description": "Actual answer"}}
    if stage == "generation":
        output.update(status="error", reason=limit, response=None)
    backend = mock_generation(monkeypatch, output)
    grader = Mock(return_value=grade())
    monkeypatch.setattr(evaluar, "grade_answer", grader)
    if stage == "grading":
        message = "tokens per day (TPD) exhausted" if limit == "daily_quota_reached" else "tokens per minute"
        grader.side_effect = RateLimitError(message, response=httpx.Response(
            429, request=httpx.Request("POST", "https://example.test")),
            body={"error": {"message": message}})
    patient_runner = Mock(return_value={"status": "error", "reason": limit, "fragments": [],
                                      "final_answer": "Incomplete report"})
    if stage == "patient":
        first = {**first, "task": "patient_question", "patient_file": "unused.json"}
        monkeypatch.setattr(evaluar, "_patient_output", patient_runner)

    result = evaluate_cases([first, second], mode="live")
    current, skipped = result["results"]
    assert result["stopped_reason"] == limit
    assert current["answer_pass"] is False
    assert skipped["status"] == "not_run"
    assert skipped["reason"] == f"batch_stopped:{limit}"
    assert skipped["answer_pass"] is None and skipped["source_hit"] is None
    assert result["summary"]["answer_pass_cases"] == 1
    assert backend.call_count == (0 if stage == "patient" else 1)
    assert grader.call_count == (1 if stage == "grading" else 0)
    assert patient_runner.call_count == (1 if stage == "patient" else 0)
    text = summary_markdown(result)
    assert "Live batch stopped" in text and "NEXT" in text and limit in text


def test_patient_evaluation_retains_quota_reason_from_workflow_audit(monkeypatch):
    from unittest.mock import Mock
    from src import main
    from src.Evaluation import evaluar

    checks = main.CheckResult(
        log=[{"stage": "planning", "status": "error", "reason": "daily_quota_reached"}],
        could_not_check=["Question interpretation failed."])
    request = main.QuestionResult(checks=checks, clarification="Daily quota exhausted.")
    monkeypatch.setattr(main, "review_request", Mock(return_value=request))
    case = next(c for c in evaluar.load_cases() if c["id"] == "P-B")
    row = evaluar._patient_output(case, mode="live", k=5, generation_options={},
                                 resources={"catalogue": {}, "rule_data": {}}, stored_answers=None)
    assert row["status"] == "error"
    assert row["reason"] == "daily_quota_reached"
    assert row["audit_log"] == checks.log


@pytest.mark.parametrize("content_correct,source_correct", [(False, True), (True, False)])
def test_answer_pass_depends_on_final_content_not_source_hit(monkeypatch, content_correct, source_correct):
    from unittest.mock import Mock
    from src.Evaluation import evaluar
    case = labelled_case()
    run = mock_generation(monkeypatch, {"status": "found", "reason": None,
        "fragments": case["expected_sources"] if source_correct else [],
        "response": {"description": "Actual final LLM answer"}})
    grader = Mock(return_value=grade(content_correct))
    monkeypatch.setattr(evaluar, "grade_answer", grader)
    result = evaluate_cases([case], mode="live", k=7, generation_options={"model": "candidate"},
                            judge_options={"model": "judge"})
    row = result["results"][0]
    assert row["answer_pass"] is content_correct
    assert row["source_hit"] is source_correct
    grader.assert_called_once_with(case, "Actual final LLM answer", model="judge")
    assert run.call_args.kwargs["generation_options"] == {"model": "candidate"}
    assert result["settings"]["judge_model"] == "judge"
    assert "Source Hit" not in summary_markdown(result)


def test_grading_error_counts_as_unpassed_but_not_generation_error(monkeypatch):
    from unittest.mock import Mock
    from src.Evaluation import evaluar
    mock_generation(monkeypatch, {"status": "found", "response": {"description": "Actual answer"}})
    monkeypatch.setattr(evaluar, "grade_answer", Mock(side_effect=RuntimeError("quota reached")))
    result = evaluate_cases([labelled_case()], mode="live")
    assert result["summary"]["errors"] == 0
    assert result["summary"]["grading_errors"] == 1
    assert result["summary"]["answer_pass"] == 0
    assert result["results"][0]["status"] == "found"


def test_execution_failure_never_becomes_a_negative_answer_and_batch_continues(monkeypatch):
    from unittest.mock import Mock
    from src.Evaluation import evaluar
    mock_generation(monkeypatch, [RuntimeError("service failure"),
                    {"status": "found", "response": {"description": "Actual answer"}}])
    grader = Mock(return_value=grade())
    monkeypatch.setattr(evaluar, "grade_answer", grader)
    a,b = labelled_case(), labelled_case()
    b["id"] = "SECOND"
    result = evaluate_cases([a,b], mode="live")
    assert [r["answer_pass"] for r in result["results"]] == [False,True]
    assert result["summary"]["answer_pass"] == .5
    assert result["summary"]["answer_pass_cases"] == 2
    assert result["summary"]["errors"] == 1
    assert grader.call_count == 1


def test_retrieval_mode_skips_patient_workflows_and_forbids_grading(monkeypatch):
    from unittest.mock import Mock
    from src.Evaluation import evaluar
    backend = Mock(side_effect=AssertionError("Patient execution must not run"))
    monkeypatch.setattr(evaluar, "_patient_output", backend)
    case = {"id": "P", "task": "patient_review", "patient_file": "unused.json"}
    result = evaluate_cases([case])
    assert result["summary"]["not_run"] == 1
    assert result["summary"]["answer_pass"] is None
    backend.assert_not_called()
    with pytest.raises(ValueError, match="live mode"):
        evaluate_cases([], mode="stored", grade_answers=True)


def test_grader_retries_bad_point_counts_and_preserves_reference(monkeypatch):
    from unittest.mock import Mock
    from src import llm
    from src.Evaluation.evaluar import AnswerGrade, grade_answer
    invalid = AnswerGrade(reference_match=True, required_points_met=[], forbidden_points_present=[], explanation="Incomplete")
    valid = grade()
    generate = Mock(side_effect=[invalid, valid])
    monkeypatch.setattr(llm, "generate_json", generate)
    case = labelled_case()
    assert grade_answer(case, "Final output") == valid
    assert generate.call_count == 2
    payload = json.loads(generate.call_args.args[0][1]["content"])
    assert payload["reference_answer"] == case["reference_answer"]
    assert payload["candidate_final_answer"] == "Final output"
    assert generate.call_args.kwargs["temperature"] == 0.0
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        AnswerGrade(reference_match="yes", required_points_met=[], forbidden_points_present=[], explanation="Invalid")


def test_all_definitions_are_validated_before_first_generation(monkeypatch):
    run = mock_generation(monkeypatch, {})
    bad = {**labelled_case(), "id": "BAD", "must_include": "Not a list"}
    with pytest.raises(ValueError, match="must_include"):
        evaluate_cases([labelled_case(), bad], mode="live")
    run.assert_not_called()


@pytest.mark.parametrize("clarification_failed", [False, True])
def test_expected_clarification_is_gradeable_but_planner_failure_is_not(monkeypatch, clarification_failed):
    from unittest.mock import Mock
    from src import main
    from src.Evaluation import evaluar
    request = main.QuestionResult(checks=main.CheckResult(), question="Which medicine?",
                                   clarification="Please identify the medicine and strength.")
    if clarification_failed:
        request.checks.could_not_check.append("Question interpretation failed (RateLimitError).")
    backend = Mock(return_value=request)
    monkeypatch.setattr(main, "review_request", backend)
    grader = Mock(return_value=grade())
    monkeypatch.setattr(evaluar, "grade_answer", grader)
    case = {**labelled_case(), "id": "CLARIFY", "task": "patient_question",
            "patient_file": "data/pacientes/paciente_C.json", "expected_clarification": True}
    case.pop("expected_status")
    result = evaluate_cases([case], mode="live")
    row = result["results"][0]
    assert row["answer_pass"] is (not clarification_failed)
    assert grader.call_count == (0 if clarification_failed else 1)
    assert backend.call_args.kwargs["use_model"] is True
    assert row["final_answer"] == request.clarification


def test_unified_stored_cli_replays_patient_without_live_calls(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from src import llm
    from src.Evaluation import evaluar
    forbidden = Mock(side_effect=AssertionError("Offline replay must not call Groq"))
    monkeypatch.setattr(llm, "generate_json", forbidden)
    output = tmp_path / "patient.json"
    assert evaluar.main(["--mode", "stored", "--scope", "patients", "--split", "all",
                         "--only", "E6", "--output", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    row = result["results"][0]
    assert row["patient_id"] == "E6"
    assert row["label_match"] is True
    assert row["coverage"]["could_not_check"]
    assert row["answer_pass"] is None
    assert result["settings"]["stored_generated_at"]
    assert not row["fragments"]
    forbidden.assert_not_called()


def test_catalogue_has_references_for_both_standalone_and_patient_outputs():
    from src.Evaluation.evaluar import load_cases, _validate_cases
    cases = load_cases()
    _validate_cases(cases)
    assert len(cases) == 36
    assert len(load_cases(scope="patients")) == 12
    assert len(load_cases(scope="questions")) == 24
    assert all(c.get("reference_answer") and c.get("must_include") for c in cases)



def test_missing_stored_cache_cannot_fall_back_to_live_on_later_cases(monkeypatch):
    from unittest.mock import Mock
    from src import main
    from src.Evaluation.evaluar import load_cases
    backend = Mock(side_effect=AssertionError("No live fallback is allowed"))
    monkeypatch.setattr(main, "load_stored_answers", lambda: None)
    monkeypatch.setattr(main, "review_request", backend)
    result = evaluate_cases(load_cases(scope="patients")[:2], mode="stored")
    assert result["summary"]["errors"] == 2
    backend.assert_not_called()
    with pytest.raises(ValueError, match="blank question"):
        evaluate_cases([{"id": "BAD", "task": "patient_review", "patient_file": "unused.json",
                         "question": "Would trigger planning"}], mode="stored")
