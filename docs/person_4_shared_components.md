# Person 4 - Shared components and verification

Contributor: Harutyun (Harut) Yeranyan (`hyeranyanieu2024-png`). Updated 28 November 2026; current paths checked at `6293c1c`.

## Contributions established by Git

| Commits | Contribution |
| --- | --- |
| [`0657e71`](https://github.com/guiluca/Medication-Review-AI/commit/0657e71), `b502a49` | Shared configuration/contracts, citation verification, Groq client and response-validation tests |
| `211253b`, `55c0cb1` | Additional evaluation patient and original shared-component documentation |
| [`44112a9`](https://github.com/guiluca/Medication-Review-AI/commit/44112a9) | RAG/retrieval improvements, clinical dashboard changes and report safety |
| `7cb4640`, [`8c4213a`](https://github.com/guiluca/Medication-Review-AI/commit/8c4213a) | Team integration, expanded coverage, stored-answer validation and shared safety screening |

The original grouping patient was later normalised to E6. Gui's later consolidation adds grading through the shared client and changes component locations; the interface/report also retain Gabriela's work.

## Shared settings and contracts

`src/config.py` resolves paths from the repository root and loads the local `.env`. Current defaults are `openai/gpt-oss-20b`, temperature 0, `top_p=1`, 4,096 completion tokens, medium GPT-OSS reasoning, 60-second request timeout and up to two SDK retries. `GROQ_MODEL` can override the default model. Retrieval uses `k=5`; embeddings use multilingual E5 on CPU.

Models live with their owning code: patient/medicine/finding/report inputs in `src/Reports/informe.py`, fragments/citations in `src/Rag/verificacion.py`, cascades in `src/Cascades/reglas.py`, and answer/planning contracts in `src/llm.py`. Consumers reuse these definitions.

`StructuredOutputRAG` separates evidence availability from interaction classification. `found` requires citations; `not_found` has none. A found interaction check also needs a strict `interaction_detected` boolean. A documented negative statement is different from missing evidence. Patient-answer contracts track citations and supporting finding IDs.

## Groq calls and verification

`generate_json()` in `src/llm.py` is the shared JSON-generation client. It reads `GROQ_API_KEY`, requests JSON, checks empty/truncated output and validates the requested Pydantic model. Planning, evidence answers and evaluation grading share this client; grading's `AnswerGrade` contract lives in the evaluator.

Pydantic validation checks shape and constraints locally; it does not independently verify medical truth. SDK retries handle eligible request failures; bounded corrective retries in the generation/evaluation layers address invalid outputs.

`verificar_cita()` checks medicine and exact section identifiers, a minimum six-word quotation and normalised literal presence in the supplied fragment. The integrated RAG pipeline uses it after generation. Correct quotation presence does not establish that every generated claim follows from that quotation.

`src/safety.py` centralises bilingual screening. Generated treatment-change instructions are screened in RAG and again during report composition. Literal source quotations have separate handling so reporting official text is not automatically treated as a prescribing instruction. Withheld generated content remains flagged.

## Current verification status

The old ten-test component result and pending-integration notes described November 11, not today's project. The latest local suite completed with 305 passed and 1 skipped before this documentation refresh. Historical integration/audit measurements are preserved separately; they do not evaluate the current automatic grader. See [validation](validation.md) for scope and outstanding live checks.
