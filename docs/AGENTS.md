---
orphan: true
---

# Documentation Guidance

## Purpose

`docs/` owns the Sphinx/MyST documentation. Maintained material lives in
`user/`, `developer/`, `reference/`, and the maintained top-level topic pages.
Dated design records, plans, and benchmark or qualification reports are not
part of this tree; keep them outside the repository.

Package and contributor entry points link here; executable documentation
contracts remain under `symmetrix/test/`. Generated-code ownership belongs to
`tools/AGENTS.md`.

## Working here

- Use MyST Markdown and validated `{doc}` references. Follow the existing
  toctree, hidden-toctree, or explicit orphan-frontmatter convention when
  adding a maintained page; do not attach scratch plans or archival records to
  current documentation navigation.
- Keep implementation, public contracts, and documentation synchronized. The
  generated {doc}`/reference/execution_support_matrix` is the release-facing
  execution-support source of truth.
- Do not edit the generated block in `reference/execution_support_matrix.md`.
  Regenerate it with `tools/generate_execution_support_matrix.py` and preserve
  its generated markers.
- Keep raw benchmark results, private qualification reports, scratch notes, and
  machine-specific output outside maintained documentation.
- `conf.py` participates in the release-version lock named in the root
  `AGENTS.md`. Update it with the other release sources, not independently.

## Local rules

- Before changing navigation or orphan handling, establish the current Sphinx
  baseline and distinguish pre-existing warnings from new ones. Compare warning
  paths, not only their count. The current navigation baseline is nonzero, so do
  not claim a clean
  `-W` build until that baseline is separately fixed. Do not hide warnings by
  changing `conf.py` as part of an unrelated edit.
- Orphan frontmatter suppresses only the not-in-toctree warning; Sphinx still
  writes the page as HTML. Do not treat it as exclusion from publication.
- Documentation wording pinned by tests is an executable contract. Relevant
  tests include `test_publication_documentation.py`,
  `test_dispersion_documentation.py`, `test_developer_documentation.py`, and
  `test_execution_support_matrix.py`.
- Update README backlinks or contributor pointers when moving a documented
  workflow; do not leave two documents prescribing different installation or
  qualification routes.

## Verification

For affected documentation contracts, run:

```bash
pytest symmetrix/test/test_publication_documentation.py \
  symmetrix/test/test_dispersion_documentation.py \
  symmetrix/test/test_developer_documentation.py \
  symmetrix/test/test_execution_support_matrix.py
make -C docs html
```

If the project environment lacks `sphinx-build`, use the equivalent isolated
runner without changing that environment:

```bash
make -C docs html \
  SPHINXBUILD="uvx --from sphinx --with myst-parser --with furo sphinx-build"
```

The Makefile already uses `-W --keep-going`. Require no new warning paths and
no warnings introduced by the edited documents; report the pre-existing
baseline separately from regressions. Run `make -C docs linkcheck` for
external-link changes when network access permits.
