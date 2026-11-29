# Verification and evaluation status

Updated 28 November 2026. Source state: `6293c1c`. This note consolidates the former project audit and final-validation narratives; it does not claim that the prototype is clinically validated.

## Current evidence

The most recent local regression run in this session, before the documentation refresh, completed with **305 passed and 1 skipped**. It covered the unified evaluator, notebook wiring, app submission/detail controls, rules, contracts, reports and verification behavior. Documentation-only edits did not change application or evaluation code.

The evaluator checks include a wrong final answer with a correct retrieved source failing, correct content not being gated by source-hit metrics, grading failures staying separate from generation failures, failed generations not passing, and clarification being distinguished from planner failure. Offline stored replay is tested not to fall back to live generation when its cache is missing.

Notebook code syntax and the current benchmark manifest were checked during the evaluator change. All 20 originally tracked standalone cases retained their original fields; four related development variants and twelve migrated patient cases complete the 36-case catalogue. Patient rubrics remain draft checklist-derived labels. The full current automatic-grading benchmark has not been run live.

## Live behavior and remaining checks

Earlier Streamlit app-testing runs used real backend calls. Some standalone answers and patient/new-medicine workflows completed; other attempts were rejected by Groq's daily token quota. Browser access was unavailable, so those checks do not constitute full visual browser verification. Later failure messages and collapsed-detail behavior were checked locally with stand-ins.

No new live generation or grading calls were made for this documentation update. A fresh full benchmark still requires available quota. Generation and grading use the same configured credentials, and patient workflows may need multiple model calls before grading. A second key does not necessarily supply independent quota.

Actual current cloud deployment has not been verified. The hosted entry point runs the same root app, but a local hosted-mode simulation does not prove the deployed service has the right sources, index, credentials or quota.

## Historical evaluation records

| Record | Producing change | What it establishes |
| --- | --- | --- |
| [Patient baseline](history/patient_baseline_2026_11_23.json) | Lucía, `fedfb80` | Original patient-check results before subsequent integration fixes |
| [Project audit](history/project_audit_2026_11_28.json) | Harut, `7cb4640` | Older 15-development/5-reserved question results, integration observations and source hashes |
| [Validation results](history/validation_2026_11_28.json) | Harut, `8c4213a` | Recorded 266-test run, stored coverage/quotation checks, patient evaluation and local notebook/deployment simulation |

The historical validation file records 414/435 completed stored searches, 27 checked quotations and 5/6 patients passing that version's checks. These are dated results under the older evaluator. They are not a current final-answer accuracy, current live-cache refresh or guarantee that all medicine pairs were checked. The original JSON content was not modified when moved. A subsequent comment cleanup anonymised reviewer-assignment wording in the audit metadata; recorded results and expected answers remain unchanged.

The earlier audit's unresolved safety-example failures were superseded by later screening work; its counts must not be copied into a current status table. The historical benchmark used a different case set and source snapshot. Its results cannot be pooled with the current unified evaluation.

## Interpreting a new run

Use the main answer/review pass rate and its case denominator, then inspect required/forbidden point decisions and the grader explanation. Keep execution errors, rejected outputs, unrun cases and grading errors visible. Compare like-for-like scope, split, generation/grader settings and source snapshot.

Read retrieval coverage and ranking as diagnostics. Literal quotation checks do not establish that a quotation supports every claim. Stored replay is not fresh generation. The small, partly related, already-inspected case sets and model-based grading do not establish clinical accuracy.

For run commands and evaluation controls, use the [root README](../README.md). Save a new evaluator result explicitly with `--output <path>` when a new live run becomes available; do not overwrite historical evidence with a different measurement.


## Live validation follow-up - 29 November 2026

Base revision: 127255a. Follow-up branch: live-validation-fixes.

### Regression results

- 341 automated tests passed; one benchmark snapshot check failed.
- 36 additional regression test cases were introduced.
- All 11 original notebook code cells executed in an actual Jupyter kernel.
- The Streamlit application was tested interactively in a local browser.
- Patient A duplicate detection, Patient B interaction detection and Patient C
  standard medication review completed successfully in the browser.
- Standalone medicine questions and ambiguous-question clarification worked.
- Proposed-medicine questions completed, but answer quality remains variable.

### Improvements

- One corrective retry for rejected treatment wording.
- Stronger Spanish and English treatment-instruction screening.
- Clarification plans accept a null search question.
- Context space reserved for corrective generation attempts.
- More focused patient-answer and quotation instructions.
- Narrow deterministic numerical range-consistency screening.
- More accurate schema-error classification.
- Longer Streamlit automated-test startup timeout.

### Remaining limitations

The local CIMA snapshot contains 128 fragments across 23 registrations.
All 26 labelled evidence checks matched, but the complete fragment-file hash
differs from the benchmark manifest. The expected hash was not changed.

Patient-specific renal-function questions exposed incorrect numerical reasoning
and unsupported treatment recommendations. The latest full P-CONTEXT run
was rejected by safety screening. The added numerical check covers only
certain explicit range-membership statements.

Proposed-medicine answers can contain claims that are not fully supported
by their literal quotations. Response-language consistency is also imperfect.

The full current live benchmark with answer grading was not completed.
Structured-label agreement is not equivalent to clinical accuracy.
The system remains an academic prototype using synthetic patients.
It is not clinically validated or suitable for autonomous treatment decisions.

The actual hosted cloud deployment was not verified in this session.


## Semantic verification follow-up - 29 November 2026

Base revision: 0be67cf. Branch: final-answer-validation.

### Improvements

- Added second-pass semantic verification for patient-specific and
  standalone medicine answers.
- Checks evidence support, patient facts, numerical consistency,
  treatment safety and response language.
- Rejects unverified answers and permits one corrective generation attempt.
- Provides verified source excerpts when patient-answer generation is
  rejected, without presenting them as a successful clinical conclusion.
- Background medicine-pair searches retain existing verification to
  limit additional API consumption.

### Validation results

- 361 automated tests passed; one existing benchmark hash check failed.
- 20 additional regression tests introduced.
- Six out of six live adversarial verification decisions matched expectations.
- The verifier accepted the supported answer and rejected deliberately
  incorrect numerical reasoning, unsupported conclusions, invented patient
  facts, unsafe treatment instructions and incorrect response language.
- Report integration tests confirmed that rejected conclusions are withheld
  and source excerpts remain available in the generated report.

### Remaining limitations

The verifier incorrectly classified language in two rejected English
examples, although both overall rejection decisions were correct.

The latest live P-CONTEXT answer was blocked by the original safety
screening before semantic verification. The subsequent P-NEW request
could not complete because of the provider rate limit.

Standalone semantic verification and the evidence-only fallback passed
automated tests but have not yet been retested with live generation.

The original CIMA snapshot could not be recovered from local copies or
alternative JSON serializations. Its expected benchmark hash remains unchanged.

Semantic verification reduces risk but does not guarantee clinical accuracy.
The additional model call increases token consumption and latency.
Independent clinical validation and hosted deployment verification
remain outstanding.
