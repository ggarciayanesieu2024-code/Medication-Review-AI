# Person 3 - RAG, notebook and integration

Contributor: Guilherme (Gui) Lucarelli (`guiluca`). Updated 28 November 2026; current paths checked at `6293c1c`.

## Contributions established by Git

| Commits | Contribution |
| --- | --- |
| `8a1341a`, `a3aa638`, [`6b276e5`](https://github.com/guiluca/Medication-Review-AI/commit/6b276e5) | Vector indexing, search and initial connected RAG pipeline |
| `7915509`, `7d024e8`, `a71aee8` | Cascade/schema alignment and integration of Harut's shared components |
| `c27fb2d`, `1bc567b`, `4b1cb89` | Test adaptation, repository organisation and labelled RAG evaluation |
| [`5007b59`](https://github.com/guiluca/Medication-Review-AI/commit/5007b59), `30e84bd`, `a40d808` | Root notebook, app integration and scenario controls |
| [`6293c1c`](https://github.com/guiluca/Medication-Review-AI/commit/6293c1c) | Cleanup, question/source handling, summary/detail presentation and unified final-answer evaluation |

Changes on the integration branch, such as `3fbfc89` and `9088510`, document patient evaluation and report/search reuse work. Current behavior also incorporates Harut's `44112a9` / `8c4213a` improvements and Gabriela's coordinator/interface; it is not exclusively Person 3's implementation.

## Indexing and retrieval

`src/Rag/indice.py` embeds CIMA fragments with `intfloat/multilingual-e5-small`, the `passage: ` prefix, normalised vectors and cosine distance. `busqueda.py` uses the same model/settings and the `query: ` prefix. The local Chroma collection and model cache are reused within a process.

A fragment represents an exact section/subsection. Optional medicine and section filters constrain retrieval; section 4.5 also admits 4.5.x but not 4.50. Defaults are `k=5` and CPU embeddings. Full source text remains stored even when it exceeds the embedding model's input length.

Interaction retrieval searches directional 4.5 evidence. Pair relevance checks and supported ingredient-class mappings supplement literal matching; they do not cover every synonym or class relationship. Retrieval distance ranks evidence candidates rather than measuring answer correctness.

## Generation paths

| Function/path | Responsibility |
| --- | --- |
| `answer_question()` | Standalone question, with optional medicine/section filters |
| `review_interaction()` | One sheet searched for another ingredient, with an explicit interaction classification |
| `prepare_general_search()` / `prepare_interaction_search()` | Retrieve and construct model messages without generation |
| `run_prepared_request()` | Generate, validate, verify quotations and apply content checks |
| `review_request()` in `src/main.py` | Blank review, patient question, proposed-medicine routing or clarification |

Patient questions use a planning call, relevant checks and a grounded final-answer call. Unknown or ambiguous medicine identities require clarification. A blank review does not generate a separate essay: its report combines rules and verified LLM interaction findings.

For focused indications questions, the website can fetch missing CIMA 4.1 evidence in memory through `allow_source_fetch=True`. Notebook/evaluation paths stay local by default. Answers follow the question's language while quotations retain the source wording.

Unsupported citations, blocked wording, malformed outputs and service errors remain distinct from missing evidence. Bare responses such as `not_found` are rejected as answer text and can trigger the bounded corrective retry. Shared request-size controls and provider-error reasons make failures visible.

## Notebook and evaluation

`MAIN.ipynb` imports production functions. Sections 1-2 choose inputs and prepare resources; sections 3-6 inspect rules, retrieved evidence, prompts, verified generation and the patient report. Scenario mode and custom mode use their separate explicit inputs. Notebook options do not rewrite shared defaults.

Section 7 uses one runner, `src/Evaluation/evaluar.py`, and one catalogue, `evaluation_cases.json`: 24 standalone questions plus 12 patient workflows. The patient entries also supply section 1A presets. Batch scope/split is independent of the patient selected for section 6.

Live mode runs the production functions and optionally grades the final displayed output against the reference and required/forbidden points. Structured labels also contribute to the final pass; source Hit/Recall/MRR do not. Execution failures, rejected outputs and grading errors cannot pass. Per-case output records the answer, expected content, decisions, explanation and run settings.

Stored mode replays blank patient reviews without live calls or text grading. Retrieval mode only inspects standalone evidence. Unsupported cases are marked not run. There is no manual-rating entry. Grading is an LLM estimate against draft labels; related development variants and already-inspected reserved cases are not independent clinical validation. See [validation](validation.md).
