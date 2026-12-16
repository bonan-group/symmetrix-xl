# Python Test Guidance

## Purpose

`symmetrix/test/` owns Python/native correctness tests, numerical fixtures,
backend qualification manifests, and documentation contract tests. Universal
skip, numerical assertion, full-file, and pre-commit policy remains in
[the root guidance](../../AGENTS.md).

## Working here

- The default development selection is `pytest -m "not extended"
  symmetrix/test`, run in parallel with `pytest-xdist` as described in
  [the build and test guide](../../docs/developer/build_and_test.md); run
  `pytest -m extended symmetrix/test` separately for matrix-expanded coverage.
- Marker vocabulary is registered in `symmetrix/pyproject.toml`. Collection,
  backend auto-skip, default `extended` marking, and required-manifest
  accounting live in `symmetrix/test/conftest.py`.
- `performance`-marked tests also follow
  [`benchmarks/AGENTS.md`](../../benchmarks/AGENTS.md). Documentation contract
  tests follow [`docs/AGENTS.md`](../../docs/AGENTS.md).
- Release and deployment qualification must select the backend manifest required
  by [the build and test guide](../../docs/developer/build_and_test.md).

## Local rules

- Keep the four required manifests explicit and current:
  `cuda_runtime_required_tests.json`, `cuda_compiler_required_tests.json`,
  `hip_required_tests.json`, and `hip_compiler_required_tests.json`.
  Use `SYMMETRIX_REQUIRED_TEST_MANIFEST` for mandatory qualification.
- A new required-manifest filename must also be allowed by the JSON rules in
  the repository `.gitignore`; otherwise the manifest can remain untracked.
- Required nodes must collect and pass their `call` phase. A missing node,
  failed capability, xfail, or setup-only pass is not qualification evidence.
- Reuse the established model downloads, compact-R1 helpers, and execution
  contract fixtures instead of duplicating generated models or oracle data.
- Make source-override and corruption injectors renderer-aware. Host and device
  renderers may use different symbols; patch every generated entry that can
  execute, including factored duplicates, and use a single-site replacement
  only after proving the marker is unique. Assert that injection landed, guard
  device writes with `blockIdx`/`threadIdx` where required, and assert fields
  the selected stage actually mutates.
- For focused native-helper tests, first build
  `symmetrix_stage_bundle_prepare` using the manual dual-target command in
  [`pair_symmetrix/AGENTS.md`](../../pair_symmetrix/AGENTS.md), then set
  `SYMMETRIX_STAGE_PREPARE_EXECUTABLE="$build/libsymmetrix/symmetrix-stage-bundle-prepare"`
  to the just-built executable. Do not rely on repository-wide discovery or
  assume that relinking `lmp` rebuilt this separate target.

## Verification

Run the full affected file for shared native, cache, loader, manifest, or
collection changes, on CPU and every selected backend. Use the matching
required-test manifest for release qualification rather than treating a
default-profile skip as backend coverage. For documentation edits, run the
focused contract tests named in [`docs/AGENTS.md`](../../docs/AGENTS.md).
