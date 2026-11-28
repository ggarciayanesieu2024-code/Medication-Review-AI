"""Streamlit interface for patient reviews and evidence-grounded questions.

Run from the project root:

    streamlit run app.py

Two tabs:

* Review current medicines - accepts a patient JSON sheet and optional question.
  Without a question, checks every medicine the patient already takes.
* Check a new medicine - checks a medicine the prescriber is considering,
  against the patient's current medicines, before it is prescribed.

Both use the real system when it is available (see src/main.py):
The rules need data/processed/prescriptions.json; the model needs
the full requirements, the search index and GROQ_API_KEY. The report always
says which checks did not run. When neither part is available, the review tab
shows SAMPLE findings (data/demo/hallazgos_ejemplo.json) under a "Sample data"
banner, so the screen can still be shown.
"""
from __future__ import annotations

import json

import streamlit as st
from pydantic import ValidationError

from src.config import PATIENTS_DIR, PROJECT_ROOT
from src.Reports.informe import generate_report, render_markdown, save_report
from src.Reports.informe import Medication, Patient
from src.Reports.informe import cima_source_url
from src.main import (
    check_new_medicine,
    load_catalogue,
    load_rule_data,
    load_stored_answers,
    model_status,
    planned_questions,
    REASON_TEXT,
    review_request,
    rules_status,
    stored_review,
)

DEMO_DIR = PROJECT_ROOT / "data" / "demo"
DEMO_PATIENTS_FILE = DEMO_DIR / "pacientes_demo.json"
SAMPLE_FINDINGS_FILE = DEMO_DIR / "hallazgos_ejemplo.json"

TYPE_LABELS = {
    "duplicado": "Duplicates",
    "advertencia_atc": "Same drug family",
    "interaccion": "Interactions",
    "cascada": "Possible cascades",
}


def load_patients() -> tuple[list[tuple[Patient, str]], list[str]]:
    """Read Lucía's patient files and the demo patients, validated with Patient."""
    files = [(path, "patients") for path in sorted(PATIENTS_DIR.glob("*.json"))]
    if DEMO_PATIENTS_FILE.exists():
        files.append((DEMO_PATIENTS_FILE, "demo"))

    patients, problems = [], []
    for path, source in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"{path.name}: could not be read ({exc})")
            continue
        for item in data if isinstance(data, list) else [data]:
            try:
                patients.append((Patient.model_validate(item), source))
            except ValidationError as exc:
                problems.append(f"{path.name}: {exc.error_count()} validation error(s)")
    return patients, problems


def load_sample_findings() -> dict:
    return json.loads(SAMPLE_FINDINGS_FILE.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading the medicine codes…")
def cached_rule_data():
    return load_rule_data(catalogue=load_catalogue())


def saved_files(report) -> dict:
    paths = save_report(report)
    return {kind: (path.name, path.read_bytes()) for kind, path in paths.items()}


def show_counts(report, labels: list[tuple[str, str]]) -> None:
    cols = st.columns(len(labels))
    for col, (key, label) in zip(cols, labels):
        col.metric(label, "Not checked" if key in report.unchecked else report.counts[key])


def show_report(report, files: dict, key: str) -> None:
    """A screened summary first; full review, evidence and downloads on demand."""
    if not hasattr(report, "finding_summaries"):
        st.info("This saved result uses the previous report format. Run the review again to refresh its summary.")
        with st.expander("Show full answer and review", expanded=False):
            st.markdown(report.markdown)
        return
    if report.safety_flags:
        st.warning(
            f"{len(report.safety_flags)} generated text(s) were withheld because they "
            "contained treatment-change wording."
        )
    st.markdown("### Answer" if report.answer_summary else "### Review summary")
    if report.proposed_name:
        st.caption(f"Patient {report.patient_id} · Proposed medicine: {report.proposed_name}. "
                   "This check concerns the proposed medicine; existing concerns require a full review.")
    else:
        st.caption(f"Patient {report.patient_id}")
    if report.sample:
        st.warning("Sample findings - this is not a live review.")
    if report.answer_summary:
        st.write(report.answer_summary)
    else:
        labels = {**TYPE_LABELS, "informacion": "Documented information"}
        summaries = [(labels[kind], text) for kind, texts in report.finding_summaries.items()
                     for text in dict.fromkeys(texts)]
        if summaries:
            for label, text in summaries:
                st.write(f"{label}: {text}")
        else:
            st.write("No alerts were generated from the available checks. This does not establish safety.")
    if report.unchecked or report.counts["could_not_check"]:
        st.warning("This review is incomplete: some checks were unavailable or did not finish. "
                   "Expand the full review for details.")
    if report.counts["checked_without_evidence"]:
        st.caption(f"{report.counts['checked_without_evidence']} directional checks returned no usable evidence. "
                   "These are checks, not confirmed safe medicine pairs. Repeated searches may reuse results.")
    with st.expander("Show full answer and review", expanded=False):
        st.markdown(report.markdown)
    with st.expander("Show all sources and quotations", expanded=False):
        source_blocks, seen = [], set()
        for i, block in enumerate(report.blocks[:-1]):
            if block.kind == "source" and report.blocks[i + 1].kind == "quote":
                quote = report.blocks[i + 1]
                identity = (block.url, block.text, quote.text)
                if identity not in seen:
                    seen.add(identity)
                    source_blocks.extend([block, quote])
        if source_blocks:
            st.markdown(render_markdown(source_blocks))
        else:
            st.caption("No CIMA quotations were returned. Rule-based findings and their references "
                       "are available in the full review.")
    with st.expander("Download the full report", expanded=False):
        pdf_name, pdf_bytes = files["pdf"]
        html_name, html_bytes = files["html"]
        d1, d2 = st.columns(2)
        d1.download_button("PDF", data=pdf_bytes, file_name=pdf_name,
                           mime="application/pdf", key=f"{key}_pdf")
        d2.download_button("Web page", data=html_bytes, file_name=html_name,
                           mime="text/html", key=f"{key}_html")


def what_runs(rules_ready: bool, interactions: str) -> str:
    parts = ["duplicates, drug families and cascades" if rules_ready
             else "duplicates by ingredient name only"]
    parts.append({
        "live": "interactions, asked to the model now",
        "stored": "interactions, from the model's stored answers",
        "off": "no interactions",
    }[interactions])
    return "This check covers " + "; ".join(parts) + "."


def progress_bar():
    bar = st.progress(0.0, text="Starting…")

    def update(done: int, total: int, label: str) -> None:
        bar.progress(done / total if total else 1.0, text=label)

    return bar, update


st.set_page_config(page_title="Medication review", page_icon="💊", layout="wide")



st.markdown("""
<style>
    .block-container {
        max-width: 1280px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #a8bfce;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #dfe7ef;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        font-size: 30px;
        font-weight: 650;
        color: #102b40;
    }

    button[kind="primary"] {
        background: #0f766e !important;
        border-color: #0f766e !important;
        color: white !important;
        min-height: 44px;
        border-radius: 8px;
    }

    button[kind="primary"]:hover {
        background: #115e59 !important;
    }

    h1, h2, h3 {
        letter-spacing: -0.025em;
    }

    .clinical-hero {
        background: #ffffff;
        border: 1px solid #dfe7ef;
        border-radius: 16px;
        padding: 26px 30px;
        margin-bottom: 18px;
    }

    .clinical-eyebrow {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        color: #0f766e;
    }

    .clinical-title {
        font-size: 32px;
        font-weight: 700;
        color: #102b40;
        margin: 8px 0;
    }

    .clinical-subtitle {
        color: #64748b;
        font-size: 14px;
    }

    .sidebar-brand {
        font-size: 23px;
        color: #ffffff;
        font-weight: 700;
        letter-spacing: -0.7px;
        padding: 12px 0;
    }

    .sidebar-subtitle {
        font-size: 12px;
        color: #a8bfce;
        margin-bottom: 24px;
    }

    /* Final contrast and spacing refinements */

    .block-container {
        padding-top: 4rem;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #b6cad9 !important;
    }

    [data-baseweb="tab-highlight"] {
        background-color: #0f766e !important;
    }

    [data-baseweb="tab"][aria-selected="true"] {
        color: #0f766e !important;
    }

    [data-testid="stMetricLabel"] {
        color: #475569;
    }

</style>
""", unsafe_allow_html=True)



st.sidebar.markdown(
    '<div class="sidebar-brand">MedReview AI</div>'
    '<div class="sidebar-subtitle">Clinical evidence workspace</div>',
    unsafe_allow_html=True,
)

workflow = st.sidebar.radio(
    "Workspace",
    ["Patient review", "Standalone medicine question"],
    key="workflow_mode",
)

if workflow == "Patient review":
    page_title = "Patient medication review"
    page_subtitle = (
        "Review medicines, investigate potential interactions "
        "and assess prescribing cascades."
    )
else:
    page_title = "Medicine evidence search"
    page_subtitle = (
        "Ask a focused question using official CIMA technical sheets."
    )

st.markdown(
    f'<div class="clinical-hero">'
    f'<div class="clinical-eyebrow">CLINICAL WORKSPACE</div>'
    f'<div class="clinical-title">{page_title}</div>'
    f'<div class="clinical-subtitle">{page_subtitle}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

if workflow == "Standalone medicine question":
    st.sidebar.caption("Synthetic-patient research prototype")

    st.caption(
        "Ask a general question using official CIMA technical sheets. "
        "No patient information is required."
    )

    catalogue = load_catalogue()
    model_ready, model_message = model_status()

    if not model_ready:
        st.warning(f"Model unavailable: {model_message}")
        st.stop()

    available = sorted(
        [entry for entry in catalogue.values() if entry.ficha],
        key=lambda entry: entry.nombre.casefold(),
    )

    if not available:
        st.warning("No technical sheets are available.")
        st.stop()

    registration = st.selectbox(
        "Medicine",
        options=[entry.nregistro for entry in available],
        format_func=lambda n: catalogue[n].nombre,
        index=None,
        placeholder="Choose a medicine",
        key="standalone_medicine",
    )

    question = st.text_area(
        "Your question",
        placeholder="What are the documented interactions or contraindications?",
        max_chars=4000,
        key="standalone_question",
    ).strip()

    request_key = (registration, question)

    if st.button(
        "Get evidence-based answer",
        type="primary",
        disabled=not registration or not question,
        key="standalone_submit",
    ):
        st.session_state.pop("standalone_result", None)

        try:
            from src.Rag.rag import answer_question

            with st.spinner("Searching and verifying CIMA evidence..."):
                result = answer_question(
                    question,
                    nregistro=registration,
                    allow_source_fetch=True,
                )

            st.session_state["standalone_result"] = {
                "request": request_key,
                "result": result,
            }

        except Exception:
            st.error(
                "The evidence search could not be completed. "
                "Check the CIMA connection and model availability, then try again."
            )

    if registration:
        standalone_source_link = cima_source_url(registration)
        if standalone_source_link:
            st.markdown(
                f"[Open official CIMA technical sheet]({standalone_source_link})"
            )

    saved = st.session_state.get("standalone_result")

    if saved and saved["request"] == request_key:
        result = saved["result"]
        response = result.get("response") or {}

        if result.get("context_limited"):
            st.info(
                "Selected excerpts from the retrieved technical sheets "
                "were used to stay within the model's context limit. "
                "This answer is not an exhaustive review."
            )

        if result["status"] == "found":
            st.success("Source quotations verified against the supplied CIMA text")
            st.markdown("### Answer")
            st.write(response.get("description", ""))

            with st.expander("Show all sources and quotations", expanded=False):
                for citation in response.get("citations", []):
                    st.markdown(f"**CIMA section {citation['seccion']}**")
                    st.write(citation["literal_quote"])
                    st.caption(
                        f"Registration: {citation['nregistro']}"
                    )
            with st.expander("Show full source sections", expanded=False):
                for fragment in result.get("fragments", []):
                    st.markdown(f"**Section {fragment['seccion']} · {fragment['nregistro']}**")
                    st.write(fragment["texto"])

        elif result["status"] == "not_found":
            st.warning(
                response.get(
                    "description",
                    "No supporting information was found."
                )
            )
            st.caption(
                "Missing evidence does not establish safety."
            )

        else:
            st.error(
                "No verified answer was available: "
                + REASON_TEXT.get(result.get("reason"), "the evidence check could not be completed") + "."
            )

    st.divider()
    st.caption(
        "Evidence-based information for professional review. "
        "This is not a patient-specific assessment or prescribing decision."
    )

    st.stop()


patients, problems = load_patients()
catalogue = load_catalogue()
model_ready, model_message = model_status()
rules_ready, rules_message = rules_status()
rule_data = None
if rules_ready:
    try:
        rule_data = cached_rule_data()
    except Exception as exc:  # unreadable codes file
        rules_ready, rules_message = False, f"the medicine codes could not be read ({exc})."

# Interactions: the live model, else the stored answers, else not checked.
stored = None if model_ready else load_stored_answers()
if model_ready:
    interactions, review_fn, interaction_note = "live", None, None
elif stored is not None:
    interactions, review_fn = "stored", stored_review(stored)
    interaction_note = (f"These answers were produced by the model on {stored.generated_at} and stored; "
                        "these historical answers are not live searches. Legacy answers without interaction classification require another check.")
else:
    interactions, review_fn, interaction_note = "off", None, None
use_model = interactions != "off"
live = rules_ready or use_model

with st.sidebar:
    st.divider()
    st.caption("Patient settings")
    show_evaluation = st.checkbox(
        "Show evaluation patients",
        value=False,
        help="Evaluation patients are kept aside for the final evaluation. "
        "Build and test with development patients.",
    )
    st.markdown("**System status**")
    if rules_ready:
        st.success("Rules available")
    else:
        st.info(f"Rules: not available. Reason: {rules_message}")
    if model_ready:
        st.success("AI configured")
    elif interactions == "stored":
        st.info("Using historical stored interaction answers")
    else:
        st.info(f"Model: not available. Reason: {model_message}")
    if not live:
        st.warning("Example patients use sample findings when the system is unavailable. "
                   "Uploaded patients use the available ingredient-name checks.")
    st.caption("Synthetic patients only.")
    for problem in problems:
        st.error(problem)

visible = [(p, s) for p, s in patients if show_evaluation or p.grupo != "evaluacion"]
visible.sort(key=lambda ps: (ps[0].grupo == "evaluacion", ps[1] == "demo", ps[0].id))
uploaded_patient = st.sidebar.file_uploader(
    "Patient sheet (JSON)", type=["json"],
    help="Upload one patient with id, edad, grupo and medicamentos. Each medicine needs nregistro, nombre, dosis and prescriptor. Optional contexto_clinico adds relevant clinical history.",
)
if not visible and uploaded_patient is None:
    st.error("No patient files found in data/pacientes.")
    st.stop()

by_id = {p.id: (p, s) for p, s in visible}


def patient_label(pid: str) -> str:
    p, source = by_id[pid]
    tags = (["demo"] if source == "demo" else []) + (["evaluation"] if p.grupo == "evaluacion" else [])
    extra = f"  ({', '.join(tags)})" if tags else ""
    return f"Patient {p.id} · {p.edad} years · {len(p.medicamentos)} medicines{extra}"


if uploaded_patient is not None:
    try:
        patient = Patient.model_validate_json(uploaded_patient.getvalue())
    except ValidationError as exc:
        st.error("The uploaded patient JSON does not match the required format.")
        st.json(exc.errors(include_url=False, include_input=False))
        st.stop()
    patient_id = patient.id
    st.write(f"**Uploaded patient {patient.id} · {patient.edad} years**")
else:
    patient_id = st.selectbox("Patient", list(by_id), format_func=patient_label, key="patient_id")
    patient, _ = by_id[patient_id]
patient_snapshot = patient.model_dump_json()

prescribers = {m.prescriptor for m in patient.medicamentos}
patient_age, medicine_count, prescriber_count = st.columns(3)
patient_age.metric("Patient age", patient.edad)
medicine_count.metric("Medicines", len(patient.medicamentos))
prescriber_count.metric("Prescribers", len(prescribers))
with st.expander("Medicines on file"):
    st.dataframe(
        [
            {"Medicine": m.nombre, "Dose": m.dosis, "Prescriber": m.prescriptor, "Reg. no.": m.nregistro}
            for m in patient.medicamentos
        ],
        hide_index=True,
    )

tab_review, tab_check = st.tabs(["Review current medicines", "Check a new medicine"])

# --------------------------------------------------------------------------
# Tab 1: review the current medicines
# --------------------------------------------------------------------------
with tab_review:
    question = st.text_area(
        "Clinical question (optional)", key="question",
        placeholder="For example: What should be reviewed if I add Ibudol 400 mg?",
        help="Leave empty for the standard review. A question uses the patient sheet, medicine rules and CIMA evidence.",
        max_chars=4000,
    ).strip()
    if live:
        st.caption(what_runs(rules_ready, interactions))
        if model_ready:
            if question:
                st.caption("The question will be interpreted, checked against the patient sheet, "
                           "and answered from the available evidence. This can take a minute.")
            else:
                n = planned_questions(patient, None, catalogue)
                if n == 0:
                    st.caption(
                        "No drug-pair AI searches are needed for this review."
                    )
                else:
                    st.caption(
                        f"{n} planned medicine-pair checks. "
                        "Repeated searches may reuse results."
                    )
    else:
        note = load_sample_findings().get(patient.id, {}).get("nota")
        if note:
            st.caption(f"Sample: {note}")

    if st.button("Answer clinical question" if question else "Run medication review", type="primary", key="review"):
        bar = None
        st.session_state.pop("clarification", None)
        try:
            if live or question or uploaded_patient is not None:
                bar, update = progress_bar()
                request = review_request(
                    patient, catalogue, question, rule_data=rule_data,
                    use_model=model_ready if question else use_model,
                    review=None if question else review_fn,
                    allow_source_fetch=True,
                    progress=update,
                )
                if request.clarification:
                    st.session_state.pop("result", None)
                    st.session_state["clarification"] = {
                        "patient": patient_snapshot, "question": question,
                        "text": request.clarification,
                    }
                    st.warning(request.clarification)
                    st.stop()
                st.session_state.pop("clarification", None)
                checked = request.checks
                report = generate_report(
                    patient,
                    checked.findings,
                    checked_without_evidence=checked.checked_without_evidence,
                    could_not_check=checked.could_not_check,
                    unchecked_types=checked.unchecked,
                    proposed=request.proposed,
                    question=request.question,
                    answer=request.answer,
                    answer_citations=request.citations,
                    supporting_findings=request.supporting_findings,
                    interaction_note=interaction_note,
                )
            else:
                entry = load_sample_findings().get(patient.id, {})
                report = generate_report(
                    patient, entry.get("hallazgos", []),
                    checked_without_evidence=entry.get("pares_sin_informacion", []), sample=True,
                )
            st.session_state["result"] = {
                "patient_id": patient.id, "report": report, "files": saved_files(report),
                "patient": patient_snapshot, "question": question,
            }
        except Exception as exc:  # show the problem on screen, not a stack trace
            st.session_state.pop("result", None)
            st.error(f"The review could not be completed: {exc}")
        finally:
            if bar is not None:
                bar.empty()

    clarification = st.session_state.get("clarification")
    if clarification and clarification["patient"] == patient_snapshot and clarification["question"] == question:
        st.warning(clarification["text"])
    result = st.session_state.get("result")
    if result and result.get("patient") == patient_snapshot and result.get("question") == question:
        show_counts(result["report"], list(TYPE_LABELS.items()))
        show_report(result["report"], result["files"], key="review")
    else:
        st.info("Run a medication review to see the findings.")

# --------------------------------------------------------------------------
# Tab 2: check a new medicine before prescribing it
# --------------------------------------------------------------------------
with tab_check:
    st.write(
        "Choose the medicine you're thinking of prescribing. The system checks it against this "
        "patient's current medicines and shows what the official technical sheets say, with "
        "the quoted text. It does not decide whether to prescribe."
    )
    choices = sorted(catalogue.values(), key=lambda e: e.nombre.casefold())
    nregistro = st.selectbox(
        "Medicine to prescribe",
        key="proposed_medicine",
        options=[e.nregistro for e in choices],
        format_func=lambda n: catalogue[n].nombre + ("" if catalogue[n].ficha
                                                     else "  (technical sheet not in the system)"),
        index=None,
        placeholder="Choose a medicine",
        help="Medicines without a technical sheet can still be checked, but only the other "
        "medicines' sheets are searched for them.",
    )
    c1, c2 = st.columns(2)
    dose = c1.text_input("Dose (optional)", placeholder="1 g cada 8 horas")
    prescriber = c2.text_input("Prescriber (optional)", placeholder="Dra. Pérez (Atención Primaria)")
    st.caption(what_runs(rules_ready, interactions))

    check_snapshot = (
        patient_snapshot,
        nregistro,
        dose.strip(),
        prescriber.strip(),
    )

    if st.button("Check", type="primary", key="check"):
        if nregistro is None:
            st.error("Choose a medicine first.")
        else:
            proposed = Medication(
                nregistro=nregistro,
                nombre=catalogue[nregistro].nombre,
                dosis=dose.strip() or "Not specified",
                prescriptor=prescriber.strip() or "Not specified",
            )
            bar, update = progress_bar()
            try:
                checked = check_new_medicine(
                    patient, proposed, catalogue,
                    rule_data=rule_data, use_model=use_model, review=review_fn, progress=update,
                )
                report = generate_report(
                    patient,
                    checked.findings,
                    checked_without_evidence=checked.checked_without_evidence,
                    could_not_check=checked.could_not_check,
                    proposed=proposed,
                    unchecked_types=checked.unchecked,
                    interaction_note=interaction_note,
                )
                st.session_state["check_result"] = {
                    "patient_id": patient.id, "report": report,
                    "patient": patient_snapshot,
                    "files": saved_files(report), "log": checked.log,
                    "check_snapshot": check_snapshot,
                }
            except Exception as exc:  # show the problem on screen, not a stack trace
                st.session_state.pop("check_result", None)
                st.error(f"The check could not be completed: {exc}")
            finally:
                bar.empty()

    checked_result = st.session_state.get("check_result")
    if checked_result and checked_result.get("check_snapshot") == check_snapshot:
        show_counts(checked_result["report"], [
            ("duplicado", "Same ingredient"),
            ("interaccion", "Interactions found"),
        ("checked_without_evidence", "Checks without evidence"),
            ("could_not_check", "Could not check"),
        ])
        show_report(checked_result["report"], checked_result["files"], key="check")
