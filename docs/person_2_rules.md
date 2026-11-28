# Person 2 - Deterministic rules

Contributor recorded by Git: `alemarrou`. Updated 28 November 2026; current paths checked at `6293c1c`.

## Contributions established by Git

| Commits | Contribution |
| --- | --- |
| [`35336ab`](https://github.com/guiluca/Medication-Review-AI/commit/35336ab), `a057a4a`, `cfff239` | Expanded and revised the bibliography-backed prescribing-cascade catalogue |
| `b504f06`, [`2785737`](https://github.com/guiluca/Medication-Review-AI/commit/2785737) | Deterministic duplicate, drug-family and cascade rules |
| [`629de9c`](https://github.com/guiluca/Medication-Review-AI/commit/629de9c) | Tests for deterministic rule behavior |

Lucía supplied the earlier cascade examples. Gui later aligned the catalogue/model interfaces and moved the rules into `src/Cascades/`; shared integration and safety changes involved other contributors.

## Current implementation

`src/Cascades/reglas.py` performs three separate checks:

| Check | Logic | Meaning of a finding |
| --- | --- | --- |
| Ingredient duplicate | Intersection of active-ingredient codes for a medicine pair | Products share an ingredient, including overlapping combination products |
| Same drug family | Shared first five characters of an ATC code, excluding ingredient duplicates | Different ingredients belong to the same chemical subgroup |
| Prescribing cascade | Match triggering and treatment ATC prefixes against the catalogue, respecting exclusions | The medicine combination fits a hypothesis worth discussing |

Duplicates are determined by ingredient codes, not by ATC alone. Family warnings are suppressed for pairs already reported as ingredient duplicates. Missing codes remain visible as incomplete checks rather than being treated as a clean result.

`load_drug_info()` merges nomenclator package rows into medicine-level ingredient and ATC information. The coordinator can also construct rule inputs from the supported catalogue when processed nomenclator data is unavailable.

`data/cascadas.json` contains C01-C13 and a shared bibliography. `CascadeCase` / `CascadeTable` validate structure, unique IDs and bibliography references. Structural validation does not verify clinical causality.

## Integration and evaluation

`src/main.py` adapts structured rule findings to the common report models. `review_patient()` covers existing medicines; `check_new_medicine()` restricts findings to combinations involving the proposed medicine. Cascade wording distinguishes a proposed medicine that would complete a pattern from one that would initiate it.

The rule engine does not call the LLM. A matched cascade does not establish prescribing order, adverse-effect causality or inappropriate treatment. Reports present hypotheses and questions for the professional.

`tests/test_reglas.py` exercises code matching, duplicate/family distinctions, cascade patterns and validation. The unified evaluator checks supplied finding-count labels and grades the displayed review against its case rubric. A passing source-retrieval metric is not a test of these deterministic rules.
