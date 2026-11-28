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
