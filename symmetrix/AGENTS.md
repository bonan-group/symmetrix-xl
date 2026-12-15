# Python Distribution Guidance

## Purpose

`symmetrix/` owns the `symmetrix-xl` distribution metadata, scikit-build/CMake
configuration, build backend, package README, and development build location.
The import namespace remains `symmetrix`. Python and binding implementation
rules live in [`source/AGENTS.md`](source/AGENTS.md); test rules live in
[`test/AGENTS.md`](test/AGENTS.md).

## Working here

- Use Python 3.12 for development and qualification; the published package
  supports CPython 3.10 through 3.14 as declared in `pyproject.toml`.
- Use the editable worktree route for ordinary development and the maintained
  frontend in a fresh environment for qualification. The executable commands
  have one owner: [the build and test guide](../docs/developer/build_and_test.md).
- Keep the shared `symmetrix/build/` directory CPU-only. Use separate task
  build roots for CUDA, HIP, and release qualification.
- Treat [the package README](README.md) as the human-facing package guide and
  this file as contributor enforcement plus pointers.

## Local rules

- Keep distribution name, import namespace, entry points, extras, and native
  module wiring synchronized across `pyproject.toml`, `CMakeLists.txt`,
  `build_backend.py`, and the package sources.
- Register new binding translation units in `symmetrix/CMakeLists.txt` and
  preserve its native source-list relationship with `libsymmetrix/`.
- Do not reconfigure an existing build root for another backend or repair a
  cache after toolchain, Python, architecture, or incompatible option changes.
- Runtime package code must not import repository tooling from `tools/`.
- A version bump changes `pyproject.toml`, `CMakeLists.txt`, and
  `source/symmetrix/__init__.py` together with the other release sources named
  in [the root guidance](../AGENTS.md).

## Verification

For packaging or build-backend changes, run
`pytest symmetrix/test/test_build_tool.py`. For version changes, run
`python tools/check_release_metadata.py`. After rebuilding, perform the
fresh-process import, backend, and provenance checks in
[`tools/AGENTS.md`](../tools/AGENTS.md); an existing `.venv` directory alone is
not evidence of a complete installation.
