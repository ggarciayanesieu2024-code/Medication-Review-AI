# Medication Review AI

IE University AI and Machine Learning Foundations group project: a **prototype for healthcare professionals** to review synthetic medication lists using deterministic rules and official AEMPS/CIMA technical sheets.

The system flags shared active ingredients, medicines in the same ATC family, possible prescribing cascades, and evidence-supported interactions. It can review a patient's medicines, answer a question using the patient sheet, or check a proposed medicine. Findings include sources and coverage limitations. The clinician decides; the system does not diagnose or prescribe treatment changes.

The Streamlit interface uses the production modules in `src/`. `MAIN.ipynb` runs those same functions locally, with separate stages for inspecting inputs, retrieval, prompts, answers and evaluation. Standalone medicine questions are available through the website and notebook when live retrieval and model access are configured.

The website uses the light theme and dark sidebar in `.streamlit/config.toml`; widget colours follow Streamlit's theme instead of mixing light backgrounds with dark-mode text. If an already running app keeps the old styling, restart Streamlit and reload the page. Standalone answers follow the question's language; source quotations retain their original wording.

Results show a concise answer or review summary first. Collapsed sections expose the full review, source quotations and report downloads; standalone questions also offer the full retrieved source sections. Incomplete-check warnings remain visible. Counts of checks without evidence refer to directional searches, not confirmed safe medicine pairs. Model responses must explain their result instead of returning a bare status such as `not_found`. Service errors distinguish daily quota exhaustion, temporary rate limits, rejected access and service unavailability; a failed model call is not a negative interaction finding.

The local snapshot does not include therapeutic-indication section 4.1. For focused indications questions in English or Spanish, the website first looks for that section locally, then fetches missing evidence from the [official CIMA API](https://cima.aemps.es/cima/resources/docs/CIMA_REST_API.pdf) in memory. This applies to standalone and patient-specific questions; it does not rewrite the corpus/index or interrupt a running notebook. Explicit section filters and other question types keep their existing retrieval scope. Network failures remain failed searches, not evidence of absence. Notebook/evaluation calls stay local unless `allow_source_fetch=True` is explicitly supplied.

## 1. Set up Python

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```powershell
uv venv .venv
uv pip install -r requirements.txt
```

Alternatively, create the environment with `py -m venv .venv`, then install with `.venv\Scripts\python -m pip install -r requirements.txt`. The root `requirements.txt` is shared by local use and deployment.

To activate the environment:

| Terminal | Command |
| --- | --- |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

You can also call `.venv\Scripts\python` directly on Windows without activation. The commands below assume the repository root as the working directory.

## 2. Prepare the API key

Copy `.env.example` to `.env` and set `GROQ_API_KEY` for model calls:

```powershell
Copy-Item .env.example .env
```

Keep `.env` private. Paths and default model/retrieval settings are in `src/config.py`; `GROQ_MODEL` can override the default model. Rules-only checks need no API key. Retrieval needs the CIMA index and E5 embedding model, which may download on first use.

## 3. Repository layout

| Path | Use |
| --- | --- |
| `MAIN.ipynb` | Interactive local runner for the production pipeline and evaluation |
| `app.py` / `app_deploy/streamlit_app.py` | Local Streamlit interface / hosted entry point for the same app |
| `src/main.py` | Coordinates patient reviews, patient questions and proposed-medicine checks |
| `src/config.py` / `src/llm.py` | Shared paths/settings and Groq calls with Pydantic response validation |
| `src/Data/` | Downloading, parsing and conditional preparation of local resources |
| `src/Rag/` | Indexing, filtered retrieval, prompts, answers and citation verification |
| `src/Cascades/` | Ingredient duplicates, ATC-family warnings and prescribing-cascade hypotheses |
| `src/Reports/` | Patient/finding models, report composition and HTML/PDF export |
| `src/Evaluation/` | One evaluator, unified labelled cases and source manifest |
| `data/raw/` / `data/processed/` | Downloaded responses / parsed nomenclator and CIMA sections |
| `data/embeddings/` | Local Chroma index and cached E5 model |
| `data/pacientes/` / `data/catalogo_medicamentos.json` | Synthetic patients and review scenarios / medicine selection catalogue |
| `data/cascadas.json` | Curated cascade patterns and bibliography |
| `tests/` / `docs/` | Automated regression tests / component and project documentation |

Launch the website with the environment active:

```powershell
streamlit run app.py
```

Choose a patient or upload a patient JSON file. Leave the question blank for a standard review, enter a patient question, or use the proposed-medicine tab. See [interface and report documentation](docs/person_5_interface_reports.md) for patient format and interface details; [RAG and notebook documentation](docs/person_3_rag.md) explains the integrated RAG and notebook workflow.

## Manual checks and RAG evaluation

Open `MAIN.ipynb` with the project's `.venv` kernel, or launch it with:

```powershell
.venv\Scripts\python -m jupyterlab MAIN.ipynb
```

Run imports, choose a prepared scenario or custom patient/question in section 1A, then select controls in 1B. Set `k`, optional `generation_options` and the relevant run switches before continuing; the default switches enable retrieval-only evaluation and rule-based review. Live model calls can be enabled explicitly. Sections 3 and 6 inspect rules and the complete patient workflow; sections 4-5 inspect a separate standalone RAG request. Rerun dependent cells after input changes and restart the kernel after editing imported code.

Section 2 reuses valid local data, downloads missing medicine sections and rebuilds the index when its stored contents differ. Optional update checks report changes without refreshing existing sections. This preparation can change source coverage. For manual data preparation, the existing modules can also be run from the root: `python -m src.Data.download_nomenclator`, `python -m src.Data.parse_nomenclator`, `python -m src.Data.parse_cima --help`, and `python -m src.Rag.indice`.

Section 7 uses `src/Evaluation/evaluar.py` and one catalogue, `evaluation_cases.json`: 24 standalone questions and 12 patient workflows (25 development and 11 reserved cases altogether). `evaluation_scope` selects all cases, standalone questions or patient workflows; the selected patient in section 1A belongs to the separate section 6 experiment.

The primary metric evaluates the **final displayed answer or review** against `reference_answer`, `must_include` and `must_not_include`, plus supplied structured labels. Live mode uses the production functions and an optional separate LLM grading call; the grader records its explanation and each rubric decision. Errors, rejected outputs and grading failures cannot pass. Source Hit/Recall/MRR are supporting diagnostics and do not affect answer grades. Model grading against draft references is an estimate, not verified clinical accuracy. There is no manual-rating step.

In section 1B, `EVALUATION_MODE="live"` enables real generation and `EVALUATION_GRADE_ANSWERS=True` adds grading. Patient workflows may make several generation calls before grading. `judge_options` optionally selects the grading model/temperature; by default it uses the configured model at temperature 0. `"stored"` replays blank-question patient reviews with no live calls or text grading. `"retrieval"` only inspects standalone sources. Unsupported cases are explicitly marked not run. A blank patient review combines rules and LLM interaction findings into the displayed report; it does not generate a separate review essay.

The notebook checks source/case hashes and labelled evidence against `benchmark_manifest.json`. Four development questions reuse other cases; the reserved cases have already been inspected. Patient rubrics were migrated from existing scenario checklists and still require review. E6's source-availability wording now reflects the current corpus; patient medicine/grouping labels are unchanged. Historical saved evaluations describe their original data and metrics.

Section 1A also loads its 12 patient presets from the unified catalogue. Scenario mode uses `scenario_id`; custom mode uses `custom_patient_file` and its question/context. The website's generation flow and the original patient files are unchanged.

The same evaluator can be run from the terminal:

```powershell
# Offline patient replay; --split all includes the reserved E3 case.
.venv\Scripts\python -m src.Evaluation.evaluar --mode stored --scope patients --split all --only E3

# Live generation and automatic final-answer grading (makes model calls).
.venv\Scripts\python -m src.Evaluation.evaluar --mode live --scope all --split development
```

Use `--no-grade` to generate without grading, `--only D01` or `--only P-E3` to select a case, and `--output <path>` to save the complete results. No report file is written unless requested. The default CLI mode is retrieval only; `--help` lists the options. `docs/history/patient_baseline_2026_11_23.json` remains the historical patient-evaluation baseline.

Run regression tests with `.venv\Scripts\python -m pytest -q`. Passing tests checks exercised behavior; it does not establish live answer quality or clinical correctness. Clear notebook outputs before sharing patient experiments.

Generate missing stored interaction answers explicitly with `python -m src.Rag.guardar_interacciones`; this command can make live model calls. The single cache is `data/interacciones_guardadas.json`. Its `answers` list is used by the app; older differing records from the former root cache are retained under `historical_cache` for reference and do not count as current coverage.

## Libraries

The shared requirements include Streamlit, Pydantic, Groq/OpenAI clients, requests/Beautiful Soup, sentence-transformers, ChromaDB, ReportLab, pytest and Jupyter tooling. Installing sentence-transformers also installs PyTorch, so the first installation may take time.

## Scope and safeguards

Use synthetic patients only. Keep absent evidence, failed checks and documented negative findings distinct: `not_found` never establishes safety. Cascade matches are hypotheses based on co-occurrence; the rules do not establish prescribing sequence, causality or dose-dependent risk. Automatic citation checks verify quotation presence and identifiers, not whether a quotation supports the answer. The prototype still needs manual review, live evaluation and tuning.

## Known limitations of CIMA data

Some mathematical symbols appear as `?` in the supplied CIMA sections. Long sections can exceed E5's input limit: the index keeps the complete source text, but its embedding represents only the supported input length. The interaction mention filter can miss class names and synonyms. Selected benchmark passages have been checked against official sheets; the entire local corpus has not been verified sentence by sentence.

## Shared data

Large raw/generated data and local indexes are not in Git. The earlier shared CIMA snapshot, `fragmentos_cima_2026-11-10_v3.json`, contains 18 registrations and 99 sections; the current recorded local benchmark contains 23 registrations and 128 sections. Place the supplied corpus at `data/processed/fragmentos_cima.json` and use the preparation scripts for missing coverage. Obtain the parsed nomenclator through shared data or preparation. Check supplied SHA256 values with `Get-FileHash <file> -Algorithm SHA256`. If preparation changes the sources, recheck affected labels and the benchmark manifest; the older shared file does not reproduce the current snapshot by itself.


## Documentation and verification

The [documentation index](docs/README.md) links the five contribution records, current design decisions and verification status. Contributions are traced to Git commits and the repository tree.

The most recent local suite run before the documentation refresh completed with **305 passed and 1 skipped**. The current automatic final-answer benchmark has not been run in full against the live service because quota was exhausted. Historical audit, patient-baseline and validation JSON files are preserved separately and are not current answer-accuracy results. See [verification and evaluation status](docs/validation.md).
