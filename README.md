# Medication Review AI

IE University AI and Machine Learning Foundations group project: a **prototype for healthcare professionals** to review synthetic medication lists using deterministic rules and official AEMPS/CIMA technical sheets.

The system flags shared active ingredients, medicines in the same ATC family, possible prescribing cascades, and evidence-supported interactions. It can review a patient's medicines, answer a question using the patient sheet, or check a proposed medicine. Findings include sources and coverage limitations. The clinician decides; the system does not diagnose or prescribe treatment changes.

The Streamlit interface uses the production modules in `src/`. `MAIN.ipynb` runs those same functions locally, with separate stages for inspecting inputs, retrieval, prompts, answers and evaluation. Standalone medicine questions are available through the website and notebook when live retrieval and model access are configured.

The website uses the light theme and dark sidebar in `.streamlit/config.toml`; widget colours follow Streamlit's theme instead of mixing light backgrounds with dark-mode text. If an already running app keeps the old styling, restart Streamlit and reload the page. Standalone answers follow the question's language; source quotations retain their original wording.

Results show a concise answer or review summary first. Collapsed sections expose the full review, source quotations and report downloads; standalone questions also offer the full retrieved source sections. Incomplete-check warnings remain visible. Counts of checks without evidence refer to directional searches, not confirmed safe medicine pairs. Model responses must explain their result instead of returning a bare status such as `not_found`. Service errors distinguish daily quota exhaustion, temporary rate limits, rejected access and service unavailability; a failed model call is not a negative interaction finding.

The local snapshot does not include therapeutic-indication section 4.1. For focused indications questions in English or Spanish, the website first looks for that section locally, then fetches missing evidence from the [official CIMA API](https://cima.aemps.es/cima/resources/docs/CIMA_REST_API.pdf) in memory. This applies to standalone and patient-specific questions; it does not rewrite the corpus/index or interrupt a running notebook. Explicit section filters and other question types keep their existing retrieval scope. Network failures remain failed searches, not evidence of absence. Notebook/evaluation calls stay local unless `allow_source_fetch=True` is explicitly supplied.

## 1. Set up Python

Extract the project ZIP first (or clone the repository), then open a terminal in the folder containing `MAIN.ipynb`, `requirements.txt` and `src/`. A new Git repository is not required. Keep the notebook inside this folder; paths resolve relative to the project, not to the original computer.

Install [Python 3.13](https://www.python.org/downloads/) before continuing. Python 3.13 is the version used for local testing and deployment. The setup below uses Python's built-in virtual environments and pip; no additional package-management tool is required. Dependency versions are not pinned, so a fresh installation may resolve different package versions.

**Windows (PowerShell or Command Prompt)**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

If `py` is unavailable but Python 3.13 is installed and on PATH, use `python -m venv .venv` for the first command. Check `python --version` first. If neither command is found, install Python and reopen the terminal.

**macOS / Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

If your Python installation reports that `venv` is unavailable, install the matching virtual-environment component using your operating system's package manager, then retry. The first dependency installation includes PyTorch and may take time.

All commands must run from the extracted project folder. Activation is optional: calling the environment's Python directly ensures that installation and execution use the same environment. On macOS/Linux, use `.venv/bin/python` wherever later commands show `.venv\Scripts\python`. The root `requirements.txt` is shared by notebook use, the local app and deployment.

Check the installation with `.venv\Scripts\python -m pip check`; expect `No broken requirements found.` If you already use `uv`, the optional equivalent is `uv venv --python 3.13 .venv`, followed by `uv pip install --python .venv\Scripts\python.exe -r requirements.txt` (use `.venv/bin/python` on macOS/Linux).

## 2. Prepare the API key

If `.env` does not already exist, copy `.env.example` to `.env`, then open `.env` in a text editor and replace `your_groq_api_key_here` with your own Groq API key. Preserve an existing key file. The filename must be `.env`, not `.end` or `.env.txt`. The key is required for live answers and grading.

Windows PowerShell:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Windows Command Prompt:

```bat
if not exist .env copy .env.example .env
```

macOS / Linux:

```bash
test -f .env || cp .env.example .env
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

## 4. Run the notebook and prepare resources

On Windows, launch JupyterLab without activating the environment:

```powershell
.venv\Scripts\python -m jupyterlab MAIN.ipynb
```

On macOS/Linux, use `.venv/bin/python` in place of `.venv\Scripts\python`. Select the Python kernel belonging to the project's `.venv` environment in JupyterLab. Launching JupyterLab with the command above uses that environment. If your editor does not list it, select `.venv/Scripts/python.exe` (Windows) or `.venv/bin/python` (macOS/Linux) as the interpreter.

The notebook is organized into three parts:

| Part | Purpose | When to run |
| --- | --- | --- |
| **A. Setup** | Section 0 imports; setup parameters; section 1 validates/prepares shared data and the search index. | First run, after restarting the kernel, or when resources need preparation. |
| **B. Individual tests** | Section 2 selects a scenario/custom patient and controls; sections 3-6 inspect rules, retrieval, generated evidence answers and the complete patient report. | For each case you want to inspect. |
| **C. Evaluation checks accuracy** | Its own parameters and section 7 run a predefined batch and compare final outputs with expected answers. | When you want batch results, independently of the case selected in B. |

Run A first, then B or C. To switch individual cases, rerun section 2 and the relevant sections 3-6; data preparation need not run again just because the patient/question changed. Restart the kernel after changing imported Python modules.

Setup uses the existing preparation functions: it validates the cascade file, reuses the local nomenclator or restores the bundled snapshot (downloading it only if neither is available), downloads sections for missing catalogue medicines, and creates/rebuilds the index when absent or inconsistent with local fragments. First setup needs internet access for missing AEMPS/CIMA resources and the E5 embedding model. A partial download can leave missing coverage; inspect the setup output before testing.

The setup parameters have separate meanings:

- `check_updates_since=None` skips the online CIMA change-history check. A date such as `"27/11/2026"` reports recorded changes since that date; it does not refresh existing source sections.
- `rebuild_index=False` reuses a matching index, while still rebuilding automatically if missing or different. `True` forces regeneration of embeddings from the current local fragments, useful after changing the embedding settings; return it to `False` afterwards.

Setup needs no Groq calls. The current individual-test switches enable live generation, and part C defaults to live evaluation with grading. Review each part's parameter cell before Run All. A patient question in section 4 also makes a planning call. Missing/invalid keys and exhausted quota prevent live answers, even if retrieval works.

## 5. Run the local app

After notebook part A has prepared the data/index, start the app from the same project environment:

```powershell
.venv\Scripts\python -m streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). Leave that terminal running; press Ctrl+C to stop the server. With the environment activated, `streamlit run app.py` is equivalent.

Choose a synthetic patient or upload a patient JSON file. Leave the question blank for a standard review, enter a patient-specific question, or use the proposed-medicine tab. Standalone medicine questions are available in the app separately. Enable **Show evaluation patients** to access the E-series cases. See [interface and report documentation](docs/person_5_interface_reports.md) for the patient format.

Check the sidebar status before presenting: **AI configured** means the prerequisites/key are detected, not that quota has been verified. If live retrieval/model prerequisites are absent, the app may use historical stored interaction answers and available rules; this is labelled in the interface. A failed live call remains an incomplete check and does not silently become a cached success. Stored answers are not a substitute for live patient-question answering.

## 6. Individual checks and batch evaluation

Part B loads its 12 patient presets from `src/Evaluation/evaluation_cases.json`. In scenario mode, choose `scenario_id`; in custom mode, set `custom_patient_file`, `custom_doctor_question` and optional in-memory patient overrides. Section 2 includes scenario expectations and patient paths.

Section 3 runs the production rules for duplicates, ATC-family warnings and cascade hypotheses. Section 4 follows the selected case: a nonblank question is resolved to relevant medicines, including a proposed product; a blank question prepares directional interaction searches for the patient's medicine pairs. It combines retained evidence for section 5, which generates and verifies an evidence answer. The legacy standalone inputs still visible in section 2 are ignored by section 4. Section 6 independently calls the full production patient workflow and renders its report; it does not reuse section 5's generated result and can make additional model calls. A blank patient review produces rule/interaction findings rather than a separate review essay.

Part C uses one evaluator and catalogue: 24 standalone medicine questions and 12 patient workflows, split into 25 development and 11 reserved cases. These are medicine-information questions based on CIMA sheets, not regulatory-law questions. The batch is independent of the patient selected in B.

Its parameter cell contains `evaluation_scope` (`all`, `questions` or `patients`), `evaluation_split`, `EVALUATION_MODE`, `EVALUATION_GRADE_ANSWERS`, `evaluation_k`, `evaluation_generation_options`, `judge_options` and `case_index`. Evaluation retrieval/generation options are independent of part B's `k` and `generation_options`.

| Mode | What it executes |
| --- | --- |
| `live` | Production generation; `EVALUATION_GRADE_ANSWERS=True` adds separate LLM grading calls against references/rubrics. Patient cases may require several model calls before grading. |
| `stored` | Historical stored interactions for blank-question patient reviews, with no live generation or text grading. |
| `retrieval` | Standalone source retrieval only, with no model calls. Patient workflows are explicitly not run. |

The primary score checks the **final displayed answer or review** against the reference answer, every required point, forbidden claims and applicable structured labels. The separate LLM grader records point-by-point decisions and explanations. Execution errors, rejected outputs and grading failures cannot pass; inspect their reasons before interpreting a low pass rate as answer quality. No successful grading means answer quality was not measured successfully.

Each batch summary includes a per-case table of execution and grading reasons. A quota or rate-limit failure stops scheduling further live cases; remaining cases are marked `not_run` with the stop reason and are not counted as attempted answer grades. Calls already inside the current patient workflow may finish before the batch stops. Retry after the provider limit resets, preferably with one case before a full batch. Generation, verification, retries and separate grading can each consume quota. The current notebook defaults still enable live generation and grading.

Source Hit/Recall/MRR are separate retrieval diagnostics, not answer-accuracy scores. Only source-labelled cases enter those metrics. Use the final inspection cell and `case_index` to compare one expected answer with the actual result, structured checks and grading explanation.

The notebook also compares source/case hashes and labelled evidence with `benchmark_manifest.json`. Freshly downloaded data may differ from the recorded benchmark snapshot. A mismatch is a reproducibility warning; do not silently replace expected hashes to make it pass. Four development questions reuse other cases, reserved cases have already been inspected, and the draft references are not independently established clinical ground truth.

The same evaluator can be run from the terminal:

```powershell
# Offline patient replay; --split all includes the reserved E3 case.
.venv\Scripts\python -m src.Evaluation.evaluar --mode stored --scope patients --split all --only P-E3

# Live generation and automatic final-answer grading (makes model calls).
.venv\Scripts\python -m src.Evaluation.evaluar --mode live --scope all --split development
```

Use `--no-grade` to generate without grading, `--only D01` or `--only P-E3` to select a case, and `--output <path>` to save the complete results. No report file is written unless requested. The default CLI mode is retrieval only; `--help` lists the options. `docs/history/patient_baseline_2026_11_23.json` remains the historical patient-evaluation baseline.

Run regression tests with `.venv\Scripts\python -m pytest -q`. Passing tests checks exercised behavior; it does not establish live answer quality or clinical correctness. Clear notebook outputs before sharing patient experiments.

On Windows, if tests report `PermissionError` / `WinError 5` inside `Temp\pytest-of-...`, rerun with a fresh temporary directory:

```powershell
$pytestTemp = Join-Path ([System.IO.Path]::GetTempPath()) ("medreview-pytest-" + [guid]::NewGuid().ToString("N"))
.venv\Scripts\python -m pytest -q -p no:cacheprovider --basetemp "$pytestTemp"
```

Temporary-file tests exercise reports, data preservation and missing-resource handling without overwriting project data. Keep those tests. Catalogue validation is separate from reproducing the frozen benchmark: freshly downloaded sources can pass regression tests while still producing a benchmark warning. Inspect that warning before claiming reproducibility; do not replace recorded hashes just to clear it. After setup and tests, launch the local app as described in section 5; the hosted entry point and deployment checks are in section 7.

Generate missing stored interaction answers explicitly with `python -m src.Rag.guardar_interacciones`; this command can make live model calls. The single cache is `data/interacciones_guardadas.json`. Its `answers` list is used by the app; older differing records from the former root cache are retained under `historical_cache` for reference and do not count as current coverage.

## 7. Online presentation demo

The existing hosted entry point is `app_deploy/streamlit_app.py`. It runs the same root `app.py` and uses the root `requirements.txt`.

The hosted wrapper now prepares shared resources automatically before launching the app, using the same `prepare_notebook_data()` function as notebook part A. Shared data setup, used by both the notebook and hosted wrapper, restores `data/demo/prescriptions.json.gz` if the parsed nomenclator is missing; this is a compressed copy of the existing AEMPS-derived rules snapshot. This avoids the official ZIP download returning HTTP 403 on the deployed server. The normal data preparation validates the restored file, downloads missing CIMA sections, builds or reuses the index, and loads the E5 search model. Successful setup is cached across users and app reruns for the current server process. A server restart/cache clear runs the check again; fresh servers may need to download resources again.

Startup makes **no Groq calls**, but needs internet access to CIMA and the embedding-model host when resources are missing. The bundled rules snapshot avoids a fresh nomenclator download; existing parsed data is never overwritten. Existing local files are reused. If setup fails, the app stops with a setup error and a **Retry setup** button; inspect the hosting logs before retrying. If only some medicine sources are missing, it displays a coverage warning and opens the app with those limitations. Provisioning fresh sources does not reproduce the frozen benchmark snapshot automatically.

Include `data/demo/prescriptions.json.gz` in the deployment commit (about 1.7 MiB). There is no need to commit `.env`, the local virtual environment, the ignored processed-data folder, model cache or Chroma index for this automatic-startup route. First startup may take several minutes; actual hosted downloads and available server memory still need testing.

The bundled nomenclator is a fixed snapshot derived from the [AEMPS prescription nomenclator](https://www.aemps.gob.es/informa/notasinformativas/medicamentosusohumano-3/2014-muh/ni-muh_6-2014-nomenclator/), not a claim of current medicine data. Its uncompressed SHA256 is `4b79e96fb0f84a66783564cd4929262a90ed12a6d09e7022ba58397e30825678`. Notebook and hosted setup share this restoration path; existing parsed nomenclator files are reused.

### Streamlit Community Cloud

Deploy the automatic-startup entry point as follows:

1. Push the final notebook, README and application changes to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with access to the repository and choose **Create app**.
3. Select repository `guiluca/Medication-Review-AI`, the branch containing the final changes (normally `main`), and entry point `app_deploy/streamlit_app.py`.
4. In **Advanced settings**, select Python 3.13 to match the local environment and configure the root-level secret below. Do not upload `.env`.
5. Deploy and inspect the build/runtime logs. Open the generated `streamlit.app` URL and wait for the startup preparation message to finish. Dependency installation, source downloads and model loading can make startup take time. If setup fails, inspect the log error and use **Retry setup** after resolving it.

```toml
GROQ_API_KEY = "your_actual_key_here"
# Optional: GROQ_MODEL = "openai/gpt-oss-20b"
```

Community Cloud installs the repository dependencies and supports app secrets through its settings. Follow the official [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [file/dependency organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) and [secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

### Test the deployed URL

1. **Startup:** open the public URL and wait for preparation. Check for setup errors or missing-source warnings, then confirm the sidebar shows **Rules available** and **AI configured**. Configuration alone does not establish available Groq quota.
2. **Patient A, blank question:** run a review and expect one paracetamol duplicate naming both products. This is a useful rules check even when live generation quota is exhausted.
3. **Patient B, blank question:** with quota available, expect the warfarin/amoxicillin warning supported by registration `65222`, section `4.5`. A daily-limit failure means this live test is incomplete, not passed.
4. **Patient question:** select patient B and ask `Que interaccion se describe entre Aldocumar y amoxicilina/acido clavulanico?` Check that the answer addresses the selected medicines, has supporting source quotations, and does not invent patient facts or recommend treatment changes.
5. **Reports and reruns:** download the report, change the selected patient and confirm no stale answer remains. Refresh the page: successful setup should be reused rather than downloading/rebuilding again.

To smoke-test the hosted entry point locally before pushing:

```powershell
.venv\Scripts\python -m streamlit run app_deploy/streamlit_app.py
```

This uses existing local resources when available, so it does not prove that a fresh cloud server can download everything. Hosted and local use of the same Groq key share provider quota. Keep the working local app available as a presentation fallback; label any historical stored-answer demonstration accordingly.

A hosted deployment and clean first-install run have not been verified in the current session. These instructions describe the deployment requirements, not a claim that a live URL is already ready.

## Libraries

The shared requirements include Streamlit, Pydantic, Groq/OpenAI clients, requests/Beautiful Soup, sentence-transformers, ChromaDB, ReportLab, pytest and Jupyter tooling. Installing sentence-transformers also installs PyTorch, so the first installation may take time.

## Scope and safeguards

Use synthetic patients only. Keep absent evidence, failed checks and documented negative findings distinct: `not_found` never establishes safety. Cascade matches are hypotheses based on co-occurrence; the rules do not establish prescribing sequence, causality or dose-dependent risk. Automatic citation checks verify quotation presence and identifiers, not whether a quotation supports the answer. The prototype still needs manual review, live evaluation and tuning.

## Known limitations of CIMA data

Some mathematical symbols appear as `?` in the supplied CIMA sections. Long sections can exceed E5's input limit: the index keeps the complete source text, but its embedding represents only the supported input length. The interaction mention filter can miss class names and synonyms. Selected benchmark passages have been checked against official sheets; the entire local corpus has not been verified sentence by sentence.

## Shared data

Large raw/generated data and local indexes are not in Git. The earlier shared CIMA snapshot, `fragmentos_cima_2026-11-10_v3.json`, contains 18 registrations and 99 sections; the current recorded local benchmark contains 23 registrations and 128 sections. Place the supplied corpus at `data/processed/fragmentos_cima.json` and use the preparation scripts for missing coverage. Obtain the parsed nomenclator through shared data or preparation. Check supplied SHA256 values with `Get-FileHash <file> -Algorithm SHA256`. If preparation changes the sources, recheck affected labels and the benchmark manifest; the older shared file does not reproduce the current snapshot by itself.


## Documentation and verification

The contribution records cover [data](docs/person_1_data.md), [rules](docs/person_2_rules.md), [RAG](docs/person_3_rag.md), [shared components](docs/person_4_shared_components.md) and [interface/reports](docs/person_5_interface_reports.md). See [design decisions](docs/decisions.md) and [validation status](docs/validation.md) for integration choices and recorded evidence. Contributions are traced to Git commits and the repository tree.

The latest teammate-recorded follow-up reports **361 automated tests passed and one benchmark hash check failed**; see [validation](docs/validation.md). These results were not rerun during the notebook/README reorganization. Current live answer quality has not been established: quota exhaustion prevented successful completion of the automatic answer evaluation. Historical audit, patient-baseline and validation JSON files are preserved separately and are not current answer-accuracy results. See [verification and evaluation status](docs/validation.md).
