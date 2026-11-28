# Design Decisions

This document records the goal of the project, the rules it must follow, the
technical decisions taken so far and the reasons behind them. Each decision
explains **what** was chosen, **how** it is used and **why** it was chosen.

---

## 1. Project goal

A decision-support tool for polymedicated older adults.

Given a patient's medication list coming from several prescribers, the tool:

1. Shows the medications **grouped by prescriber**.
2. Detects **duplicate medications**.
3. Detects **possible drug interactions**, using retrieval-augmented generation
   (RAG) over official drug information.
4. Flags **possible prescribing cascades** as *hypotheses to review*, never as
   conclusions.

The tool supports a professional's review. It does not replace it.

---

## 2. Hard rules

These rules are not negotiable and apply to every part of the system.

| Rule | Why |
|------|-----|
| The system **never recommends stopping, changing or starting** a medicine. | Treatment decisions belong to the prescriber. The tool only surfaces information for review. |
| The system **never diagnoses**. | Diagnosis is a clinical act outside the scope of a decision-support tool. |
| Patient data is **synthetic only**. | No real health data may enter the project, which avoids privacy and legal risks. |
| **No secrets** in the repository. | API keys and credentials live in a local `.env` file (see `.env.example`), never in version control. |
| Code, comments and docstrings are **in English**. | Keeps the codebase consistent and readable for any contributor. |

---

## 3. Technical decisions

### 3.1 LLM: Groq API

- **What:** The language model is accessed through the Groq API (free tier).
- **How:** Using the official `groq` Python package. The API key is read from
  the environment, never hard-coded.
- **Why:** It is free, fast, and needs no local hardware to run the model.

### 3.2 Embeddings: `intfloat/multilingual-e5-small`

- **What:** Text embeddings are produced by `intfloat/multilingual-e5-small`.
- **How:** Run locally with `sentence-transformers`. Following the model's
  usage convention:
  - Passages (drug-information chunks) are prefixed with `"passage: "`.
  - Queries are prefixed with `"query: "`.
- **Why:** It is multilingual (the source documents are in Spanish), small, and
  runs comfortably on a laptop CPU.

### 3.3 Vector database: ChromaDB

- **What:** Embeddings are stored and searched in ChromaDB.
- **How:** Used locally, persisted on disk.
- **Why:** It installs with `pip` and needs no separate server.

### 3.4 Interface: Streamlit

- **What:** The user interface is a Streamlit app.
- **How:** The entry point is `app.py`.
- **Why:** It gives a web interface written in pure Python, with no frontend
  stack to maintain.

### 3.5 Data validation: Pydantic

- **What:** Data structures (patients, medications, findings, citations, etc.)
  are validated with Pydantic.
- **How:** Models are defined alongside their owning components: report inputs in `src/Reports/informe.py`, source fragments and citations in `src/Rag/verificacion.py`, cascade tables in `src/Cascades/reglas.py`, and LLM responses in `src/llm.py`.
- **Why:** Explicit, validated data models catch malformed input early and
  document the shape of the data in code.

### 3.6 Chunking: one chunk per section

- **What:** Drug information is split into one chunk per section of the
  official document. The sections used are:
  - 4.2 Posology and method of administration
  - 4.3 Contraindications
  - 4.4 Special warnings and precautions for use
  - 4.5 Interaction with other medicinal products
  - 4.8 Undesirable effects
- **How:** Each chunk keeps metadata identifying the medicine and the section
  number.
- **Why:** Every citation then points to one specific, identifiable section,
  which makes citations precise and easy to check.

### 3.7 Citation verification in code

- **What:** Every quotation produced by the LLM must exist literally in the
  section it cites.
- **How:** Checked programmatically after generation, by comparing the quoted
  text against the stored section text. Citations that fail the check are
  rejected.
- **Why:** This is the main defence against hallucinated citations. The model's
  output is not trusted unless the source confirms it.

### 3.8 Rules before AI

- **What:** Parts of the analysis that can be solved deterministically do not
  use AI:
  - **Duplicates** are detected using ATC codes.
  - **Prescribing cascades** are detected using a hand-curated table.
- **How:** Plain Python logic over structured data.
- **Why:** Deterministic results are reproducible, easier to test and easier to
  defend. AI is reserved for the task that needs it: reading free-text drug
  information to find possible interactions.

### 3.9 No fine-tuning

- **What:** The models are not fine-tuned.
- **How:** Quality is improved by tuning other parts of the pipeline instead:
  - chunk size,
  - number of retrieved chunks,
  - prompts,
  - deterministic rules.
- **Why:** Fine-tuning needs GPUs and thousands of labelled examples, which the
  project does not have.

---

## 4. Data sources

### 4.1 AEMPS prescription nomenclator

- **What:** The official list of medicines available for prescription in Spain.
- **Where:** <http://listadomedicamentos.aemps.gob.es/prescripcion.zip>
- **How:** Downloaded by `src/Data/download_nomenclator.py`.
- **Why:** It is the authoritative source of medicines, codes (including ATC)
  and identifiers needed to build synthetic patients and detect duplicates. to be verified after download

### 4.2 CIMA REST API

- **What:** The AEMPS medicines information centre, which provides the official
  drug information (summary of product characteristics) by section.
- **Where:** <https://cima.aemps.es/cima/rest>
- **How:** Queried to download sections 4.2, 4.3, 4.4, 4.5 and 4.8 for the
  medicines used by the synthetic patients.
- **Why:** It is the official source for the text indexed in the RAG pipeline.

> **Note:** The CIMA field names used in the code are **to be verified against
> real responses**. They must not be assumed correct until checked.

---

## 5. Current status

- Repository cloned.
- Virtual environment created.
- Dependencies installed.
- `groq` added to `requirements.txt`.
- `src/Data/download_nomenclator.py` written, but **not yet run successfully**.

---

## 6. Next steps (in order)

1. Run the nomenclator download and inspect the downloaded files.
2. Write the nomenclator parser.
3. Create three synthetic patients, using only medicines present in the
   nomenclator.
4. Download the drug sections for those medicines from CIMA.
5. Build the vector index.

---

## 7. Integración con la API de CIMA (verificado)

This section records what has been checked against real CIMA responses. Raw
responses are saved, unmodified, in `data/raw/cima/`.

### 7.1 Verified endpoints

All endpoints are relative to <https://cima.aemps.es/cima/rest>.

| Endpoint | Returns |
|----------|---------|
| `medicamentos?nombre=` | A paginated search result (`totalFilas`, `pagina`, `tamanioPagina`, `resultados`). |
| `medicamento?nregistro=` | The full record of one medicine, including `docs` with links to its technical sheet. |
| `docSegmentado/secciones/1?nregistro=` | The list of sections in the technical sheet (`seccion`, `titulo`, `orden`), without their text. |
| `docSegmentado/contenido/1?nregistro=&seccion=` | The text of the requested section and its subsections. |

- **Where the section endpoints come from:** the official manual
  `CIMA_REST_API.pdf` v1.23
  (<https://cima.aemps.es/cima/resources/docs/CIMA_REST_API.pdf>).
- **Why not Swagger:** the Swagger page
  (<https://cima.aemps.es/cima/publico/swagger.html>) returns HTTP 404.
- **How to call them:** with the header `Accept: application/json`. The `1` in
  the path means technical sheet (`2` would be the patient leaflet).

### 7.2 Response structure of `contenido`

- **What:** The response is a **list**, not an object. Each element has:
  - `seccion`: the section number, for example `4.5` or `4.6.1`;
  - `titulo`: the section title;
  - `orden`: the display order (it restarts for each main section, so it is not
    a unique identifier);
  - `contenido`: the section text, in HTML.
- **Why it matters:** asking for one section can return several elements, one
  for the section and one for each of its subsections.

### 7.3 Chunking rule

- **What:** One chunk per element **that has text**, labelled with its exact
  number (`4.2`, `4.2.2`, `4.6.1`, ...). Elements with empty content are
  discarded. Citations point to the exact subsection.
- **How we found it:** the content is not placed consistently:
  - in 66337, section `4.6` is empty and the text is in `4.6.1` and `4.6.2`;
  - in 66337, section `4.2` has its own text, and `4.2.2` has separate text that
    is not repeated in `4.2`.
- **Why:** this rule covers both cases. Each citation points to the element
  where the text really is, which keeps citation verification (3.7) exact.
- This refines decision 3.6: the unit is the element returned by CIMA, not only
  the main section.

### 7.4 Checked with two technical sheets

| nregistro | Medicine | Structure |
|-----------|----------|-----------|
| 66337 | Amoxicillin with clavulanic acid | 36 sections, with subsections (4.2.2, 4.6.1, 4.6.2, 5.2.x) |
| 77758 | Paracetamol | 28 sections, no subsections |

Section 4.5 has the same shape in both: a list with one element containing
`seccion`, `titulo`, `orden` and `contenido`.

### 7.5 Pending, not confirmed

- **Gaps in numbering:** the `orden` values in the section lists skip numbers
  (for example 3→6 or 9→11). We do not yet know what these gaps correspond to.
- **HTML cleaning:** stripping the HTML must keep the breaks between paragraphs.
  A naive clean-up joins headings and paragraphs (for example "Anticoagulantes
  orales Los anticoagulantes..."), which could make citation checks fail.

Text check (step 6): three CIMA fragments were compared sentence by sentence with the official leaflet: 64014 (section 4.5, PPI), 59718 (section 4.5, warfarin) and 74483 (section 4.5). All sentences matched. Checked against the earlier file version; text is unchanged in v2 (99 fragments).

Medicine replacement (10/11/2026): 77758 (Paracetamol Abamed 1 g) was revoked in CIMA (comerc: false), replaced by 68339 (Paracetamol Kern Pharma 1 g tablets, comerc: true, same active ingredient code 350). 66337 (Amoxicillin/clavulanate SALA 500/50 mg, intravenous, suspended in CIMA) was replaced by 65222 (Amoxicillin/clavulanate Tevagen 500/125 mg tablets, comerc: true, active ingredient codes 161 and 5419). Development patients A and B updated accordingly; fragmentos_cima.json regenerated (v3, 99 fragments, 18 nregistros).

---

## 8. Subsequent decisions - integration and evaluation (28 November 2026)

The original sections above are preserved as the project's historical decision record. Their setup status, pending work and initial defaults describe earlier stages. The decisions below record subsequent implementation and supersede earlier statements only where explicitly noted.

### 8.1 One production implementation and organised modules

**Decision:** Keep implementation in responsibility-based packages: `src/Data`, `src/Cascades`, `src/Rag`, `src/Reports` and `src/Evaluation`. The website, notebook and evaluators import the same functions rather than maintaining separate versions.

**Why:** Tests and experiments should inspect the behavior used by the website, while reducing duplicated logic and conflicting paths. The root requirements serve both local use and the hosted wrapper.

### 8.2 Distinguish ingredient duplicates, ATC families and cascades

**Decision:** Ingredient duplicates are detected through shared active-ingredient codes. Different ingredients sharing the five-character ATC chemical subgroup produce a family warning; duplicate pairs do not also receive that warning. This refines the earlier statement in 3.8 that duplicates use ATC codes.

The cascade catalogue now contains C01-C13 with shared bibliography references. Its models validate structure, unique IDs and references. A match remains a hypothesis: co-occurrence alone does not establish prescribing sequence or causality.

**Why:** These are different findings and need reproducible, separately explainable rules.

### 8.3 Retrieval and generation defaults

**Decision:** Use `k=5` and default Groq model `openai/gpt-oss-20b`, with temperature 0 and medium GPT-OSS reasoning. `GROQ_MODEL` and explicit notebook arguments can override applicable settings. Embedding/indexing conventions remain shared.

Pair-relevance checks, supported ATC/ingredient-class mappings, request-size controls and bounded corrective retries supplement vector retrieval. They do not guarantee complete synonym coverage or clinical interpretation.

**Why:** The integrated pipeline needs relevant evidence, manageable requests and consistent settings. Vector distance alone does not measure the quality of the final answer.

### 8.4 Separate evidence, interaction classification and failures

**Decision:** `found` means usable evidence, while an interaction alert additionally requires `interaction_detected=True`. Explicit documented negative findings remain information under the source's conditions. Missing evidence, rejected responses and failed checks remain separate outcomes; none establishes global safety.

Repeated directional searches can reuse results. Identical single-ingredient duplicate products retain a duplicate warning without a redundant interaction alert; partially overlapping combination products still need applicable checks.

**Why:** Finding a source is not the same as finding an interaction, and an unsuccessful check must not appear as a reassuring result.

### 8.5 Patient questions use the actual workflow

**Decision:** A blank question runs the standard review. A nonempty question invokes catalogue-based planning, relevant review or proposed-medicine checks, and a grounded final answer. Unknown or ambiguous medicines require clarification rather than guessing a product.

A proposed-medicine report focuses on findings involving that medicine. A standard review combines rules and LLM interaction findings; it does not generate a separate review essay.

**Why:** Questions should be answered from the patient sheet and available evidence while keeping the scope of the requested check clear.

### 8.6 Notebook as an inspection interface

**Decision:** `MAIN.ipynb` exposes inputs, preparation, rules, retrieved fragments, prompts, generation, patient reports and evaluation through production functions. Scenario mode uses its scenario ID; custom mode uses its explicit patient file/question. Input overrides apply in memory.

Section 6 reviews the selected patient. Section 7 runs its independently selected benchmark scope/split. Experimental settings do not rewrite project defaults.

**Why:** Each stage should be inspectable without duplicating the application or confusing a patient experiment with batch evaluation.

### 8.7 Evaluate the final answer, with retrieval as a diagnostic

**Decision:** Consolidate question and patient evaluation into `src/Evaluation/evaluar.py`, with one `evaluation_cases.json` catalogue: 24 standalone questions and 12 patient workflows. Patient entries also supply notebook presets.

An optional separate LLM call compares the final displayed answer/review against `reference_answer`, `must_include` and `must_not_include`. The primary pass also requires supplied structured labels. Per-point decisions and explanations are retained. Source Hit/Recall/MRR remain supporting diagnostics and do not determine the answer grade. No manual-rating entry is required.

Execution errors, rejected answers and grading failures cannot pass a requested answer grade. Missing labels remain unscored. Live mode generates and can grade; stored mode replays blank patient reviews without live calls or text grading; retrieval mode only inspects standalone sources. Unsupported cases are marked not run.

**Why:** The main evaluation question is whether the final output answers the labelled case correctly, rather than whether a nearby source was retrieved. Automatic grading remains a model-based estimate against draft labels, not independent clinical validation.

### 8.8 Source snapshots and label provenance

**Decision:** Preserve original patient files, reference labels and historical results. Check corpus/case hashes and labelled evidence through `benchmark_manifest.json`, reporting drift rather than silently changing labels.

The recorded local snapshot expanded from 99 fragments/18 registrations to 128/23. E6's former missing-source wording referred to the earlier snapshot; its migrated rubric now requires honest reporting of actual coverage, while medicine/grouping labels remain unchanged. Four development variants reuse existing cases; the reserved cases were already inspected.

The website can fetch missing CIMA 4.1 indications evidence in memory. Notebook/evaluation calls remain local unless source fetching is explicitly enabled; this website fetch does not rewrite the corpus or index.

**Why:** Results must remain tied to their source snapshot, and missing local coverage should not prevent a supported website question from consulting the official source.

### 8.9 Shared screening, readable answers and progressive detail

**Decision:** Centralise bilingual content screening in `src/safety.py`, with separate handling of generated narrative and literal source quotations. Screen generated report content again and flag withheld text. Quotation verification remains necessary but does not prove claim support.

Reject bare answer text such as `not_found` in favour of an explanation. Display a screened answer/summary first, with collapsed full-review, source and download sections; incomplete-check warnings stay visible. Theme settings use a light main area and dark sidebar.

**Why:** The interface should be readable without hiding evidence, coverage failures or withheld content.

### 8.10 API operation and one stored-answer cache

**Decision:** Keep `data/interacciones_guardadas.json` as the sole active interaction cache. Preserved older differing records under `historical_cache` do not contribute to active coverage. `python -m src.Rag.guardar_interacciones` explicitly generates missing stored answers and can make live calls.

Model configuration indicates prerequisites, not a successful request or available quota. Distinguish rate limits, daily quota exhaustion, rejected access and temporary service errors. Generation and grading share the configured Groq credentials; another provider's key is not a drop-in replacement for the Groq client.

**Why:** Cache provenance and service failures must remain visible rather than being mistaken for current successful checks.

### 8.11 Documentation and validation records

**Decision:** Use `person_<number>_<topic>.md` for contribution documents, supported by commit/file evidence. Keep the [root README](../README.md) as the setup/usage overview and link to the component documents from there.

Consolidate overlapping audit/validation narratives into [validation.md](validation.md). Preserve original audit, validation and patient-baseline results under `history/`, with their original scope and dates. Personal reviewer assignments in audit metadata are anonymised; results and expected answers remain unchanged. Remove the unused end-to-end, ethics/limitations and technical-memo placeholders.

**Why:** Current instructions should be easy to find without presenting old scores as results of the new evaluator. The most recent local suite was 305 passed and 1 skipped; the full current live grading benchmark remains unverified because quota prevented testing.
