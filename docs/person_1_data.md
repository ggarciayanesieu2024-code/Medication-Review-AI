# Person 1 - Data and patient cases

Contributor: Lucía Bartolomé Gómez (`lbartolomeieu2024-ux`). Updated 28 November 2026; current paths checked at `6293c1c`.

## Contributions established by Git

| Commits | Contribution |
| --- | --- |
| [`05bd220`](https://github.com/guiluca/Medication-Review-AI/commit/05bd220), `492b438`, `cc17645` | Nomenclator download/inspection/parsing, CIMA section parser and initial decisions |
| `a27a624`, `7cd86e3` | Development patients A-C and evaluation patients E1-E5, with expected results |
| `2028344`, `be76ef4`, `e4a2a33`, `651bf91` | Source-text checks, data caveats and replacement medicines for patients A/B |
| `2bb1539` / `6b36370` | Initial five-cascade catalogue, including the recorded revert/reapplication |
| [`fedfb80`](https://github.com/guiluca/Medication-Review-AI/commit/fedfb80), `529965a` | Original stored-answer patient evaluator, baseline results and percentage reporting |
| `87fd9e3` | Catalogue sheet-availability flags and readable medicine names |

Later contributors expanded the cascade catalogue, integrated these data interfaces and consolidated evaluation. Those changes are not attributed solely to the original data implementation.

## Current data flow

`src/Data/download_nomenclator.py` downloads the AEMPS prescription nomenclator; `inspect_nomenclator.py` inspects its structure; `parse_nomenclator.py` produces medicine/package records in `data/processed/prescriptions.json`. Ingredient codes and ATC codes supply deterministic rule matching.

`src/Data/parse_cima.py` reads official CIMA technical-sheet sections. Each nonempty section/subsection returned by CIMA becomes a fragment with its exact section number, registration number, title and cleaned text. Subsections remain distinct; a main section can have text alongside its children. The normal corpus sections are 4.2, 4.3, 4.4, 4.5 and 4.8.

`src/Data/ingesta.py` is the integrated notebook preparation layer. It reuses available files, downloads missing medicine coverage and rebuilds a mismatched index. An optional update check reports source changes without silently refreshing all existing sections. The website can separately fetch missing 4.1 indications evidence in memory; that does not rewrite the corpus.

Raw responses, processed source data, embeddings and the vector index are local resources excluded from Git. `data/catalogo_medicamentos.json` is the smaller supported UI catalogue; it is not the complete nomenclator.

## Patient and label handling

Patient files in `data/pacientes/` preserve synthetic medicine lists and original expectations. E6 is the later normalised version of Harut's grouping case, not one of Lucía's original E1-E5 cases. `Patient` accepts optional clinical context, and notebook overrides apply in memory.

The original patient evaluator has been absorbed into `src/Evaluation/evaluar.py`. Its [historical baseline](history/patient_baseline_2026_11_23.json) is preserved. Current executable cases live in `src/Evaluation/evaluation_cases.json`, including both question references and migrated patient-review criteria.

Labels are not rewritten to fit observed model output. Source-availability assumptions must match their stated snapshot: E6's former missing-sheet wording described the earlier corpus; the current 128-fragment snapshot includes 4.5 sections for its five medicines. Its medicine/grouping expectations are unchanged.

Lucía's November 10 record documents replacement of 77758 with 68339 and 66337 with 65222 in development patients. This is historical data provenance, not a fresh check of current market status.
