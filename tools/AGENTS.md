# Build and Release Tooling Guidance

## Purpose

`tools/` owns source-checkout build, release, audit, code-generation, and
reference-generation tooling. It is not a runtime dependency of the installed
`symmetrix` package. The public command surface is documented in
[the build frontend reference](../docs/reference/build_frontend.md); executable
worktree and qualification routes live in
[the build and test guide](../docs/developer/build_and_test.md).

## Working here

- Invoke the maintained entry point as `python tools/symmetrix_build.py` from
  the repository root. Its command help is authoritative for options.
- In a fresh environment, install the matching CPU frontend before a CUDA or
  HIP add-on. An architecture-qualified backend is not a standalone frontend
  installation.
- Keep CPU, CUDA, HIP, LAMMPS, architecture, and incompatible toolchain build
  roots separate. CPU and architecture-qualified accelerator distributions may
  share one task environment, but never one native build root.
- Discard a build root when compiler, Python, backend, architecture, SpheriCart
  policy, incompatible CMake options, or cache validity changes; do not repair
  a mixed cache in place.
- Extend the source-fingerprint input set whenever a new input can change
  generated code, native binaries, package identity, or runtime provenance.

## Local rules

- `--prebuilt-operator-artifacts` defaults to `r0` for normal development and
  release builds. Use `off` for minimal/debug native iteration and `full` only
  for explicit deployment qualification.
- Produce staged MH0/MH1 packages only with post-build
  `python tools/symmetrix_build.py stage-package`, never as a CMake configure or
  build dependency.
- Prefer the frontend over direct CMake. A diagnostic direct configure needs a
  fresh directory and both `Python_EXECUTABLE` and `PYTHON_EXECUTABLE` pinned.
- Use a fresh backend build for every GPU architecture; NVRTC does not make an
  extension built for another architecture valid.
- `tools/check_release_metadata.py` owns the release-version consistency check.
  `tools/generate_execution_support_matrix.py` owns the generated support-matrix
  block; do not hand-edit that block.

## Rebuild and runtime provenance

After edits or commits affecting packaged Python, code generation, C++,
headers, CMake, or packaging:

1. Stop processes that loaded the old extension.
2. Recompute and record the source fingerprint immediately before rebuilding.
   A post-build packaged-Python edit or commit invalidates
   `source_content_sha256` even when `native_source_content_sha256` still
   matches.
3. Rerun the same install command and build root unless the toolchain or cache
   conditions above require a fresh root.
4. In a fresh process, print `sys.executable`, package and extension paths,
   extension SHA-256, selected backend, Kokkos execution space, and
   `_backend_build_info()`. Its content hash must match the fingerprint. For
   the standard CPU/OpenMP build, expect execution space `OpenMP`, not `Serial`.
5. Set one task/backend-specific `SYMMETRIX_JIT_CACHE` before importing or
   preparing artifacts. Use `SYMMETRIX_JIT_POLICY=required` for direct-mode
   qualification and assert the requested algorithm, zero fallbacks, and
   matching source hash in the JIT manifest or artifact name.
6. For drivers supporting explicit loading, set `SYMMETRIX_SOURCE_ROOT` and
   `SYMMETRIX_EXTENSION` from the verified build. These are driver inputs, not
   backend-loader overrides and do not make the source tree importable. Do not
   use `PYTHONPATH=symmetrix/source` to select an installed extension: it
   shadows the installed package. Warm compilation and module loading before
   timing.

`python tools/symmetrix_build.py verify` is the rebuild-check entry point: it
compares the imported package's recorded source and native content hashes, and
its install URL, against the worktree, and exits non-zero when the environment
is stale or belongs to another checkout. Run it instead of hand-comparing
hashes, record its output beside the source fingerprint for every result
series, and treat a `develop` result and an `install` result as different
evidence.

Initialize only one Kokkos backend per process and release native owners before
finalization; teardown errors may be secondary to an earlier exception.

## Verification

For frontend changes, run the focused tests covering the modified module,
normally `pytest symmetrix/test/test_build_tool.py` or
`pytest symmetrix/test/test_develop_build.py`. After an architecture-qualified
build, run `symmetrix version --probe --json` with the task interpreter and
require `probe_status: "ok"`, source commit and dirty-state fields, and
non-unknown matching source/native hashes in both the backend descriptor and
`_backend_build_info()`. `symmetrix doctor --json` is a different report whose
backend fields are nested under `backend`; do not read `execution_space` or
`probe_status` from its top level.

For portable or redistributable builds, verify BLAS/OpenMP dependencies with
the doctor output, `ldd`, the build manifest, and the applicable wheel audit as
described by [the installation guide](../docs/user/installation.md) and
[build frontend reference](../docs/reference/build_frontend.md). A successful
doctor run alone is not a dependency audit.

Run `python tools/check_release_metadata.py` for release-version changes and
the support-matrix generator's `--check` mode for generated documentation
drift.
