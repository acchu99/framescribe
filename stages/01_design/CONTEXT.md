# 01_design - architecture, config, ledger, template

One job: fix the design decisions the later stages implement: module layout, configuration schema, ledger schema and the Markdown note template.

## Inputs
- Working (this run): `../../_shared/plan.md`
- Reference (every run): `../../_shared/ground-rules.md`
- Reference (every run): `../../_shared/acceptance-criteria.md`

Do NOT load: other stages' contracts or outputs.

## Process
1. If an input is missing or empty, stop and say which.
2. Write the design summary: module map, config sections and precedence, ledger tables and stage names, note template, extension points.
3. Keep every value generic: no personal data, no hardware-specific constants.

## Outputs
- `design.md` -> `output/`
- `check.md` -> `output/` (first line `pass` or `fail: <why>`)

## Check
A person reads `output/design.md` against the plan and the ground rules and confirms every plan stage has a home and no value is machine-specific. Then write `pass` or `fail: <why>` as the first line of `output/check.md`.
