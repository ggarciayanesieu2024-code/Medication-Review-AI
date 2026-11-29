"""Exercise question submission and displayed results without external calls."""

from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from src import main
from src.config import PROJECT_ROOT
from src.Rag import rag
from src.Reports import informe


def test_standalone_submission_uses_live_source_option_and_hides_stale_answers(monkeypatch):
    monkeypatch.setattr(main, "model_status", lambda: (True, "configured"))
    answer = Mock(return_value={
        "status": "found", "reason": None,
        "response": {"description": "Answer from supplied evidence.", "citations": [{
            "nregistro": "68339", "seccion": "4.1",
            "literal_quote": "An exact quotation from the supplied technical sheet.",
        }]},
    })
    monkeypatch.setattr(rag, "answer_question", answer)
    app = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30).run()
    app.radio(key="workflow_mode").set_value("Standalone medicine question").run()
    app.selectbox(key="standalone_medicine").set_value("68339")
    app.text_area(key="standalone_question").input("what is paracetamol used for").run()
    app.button(key="standalone_submit").click().run()
    assert not app.exception
    answer.assert_called_once_with("what is paracetamol used for", nregistro="68339", allow_source_fetch=True)
    assert any("Answer from supplied evidence." in item.value for item in app.markdown)
    assert any("Source quotations verified" in item.value for item in app.success)
    details = {item.label: item for item in app.expander}
    assert not details["Show all sources and quotations"].proto.expanded
    assert not details["Show full source sections"].proto.expanded
    app.text_area(key="standalone_question").input("A different question").run()
    assert not any("Answer from supplied evidence." in item.value for item in app.markdown)
    assert answer.call_count == 1


def test_patient_question_displays_answer_in_report_without_writing_project_files(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "model_status", lambda: (True, "configured"))
    monkeypatch.setattr(main, "rules_status", lambda: (False, "test"))
    request = Mock(side_effect=lambda patient, catalogue, question, **kwargs: main.QuestionResult(
        checks=main.CheckResult(), question=question, answer="Patient-specific evidence answer.",
    ))
    monkeypatch.setattr(main, "review_request", request)
    pdf = tmp_path / "report.pdf"
    html = tmp_path / "report.html"
    pdf.write_bytes(b"Test PDF")
    html.write_text("Test HTML", encoding="utf-8")
    monkeypatch.setattr(informe, "save_report", lambda report: {"pdf": pdf, "html": html})
    app = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=30).run()
    app.text_area(key="question").input("el ibudol tiene alguna interaccion")
    app.button(key="review").click().run()
    assert not app.exception
    assert request.call_args.kwargs["allow_source_fetch"] is True
    assert request.call_args.kwargs["use_model"] is True
    assert any("Patient-specific evidence answer." in item.value for item in app.markdown)
    assert len(app.get("download_button")) == 2
    details = {item.label: item for item in app.expander}
    assert not details["Show full answer and review"].proto.expanded
    assert not details["Show all sources and quotations"].proto.expanded
    assert not details["Download the full report"].proto.expanded
