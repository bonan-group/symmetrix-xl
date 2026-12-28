# Release runbook

This is the operational procedure for cutting a `symmetrix-xl` release. The
machinery lives in three dispatch workflows (published in order: base CPU
wheels first, then CPU backend add-ons, then CUDA add-ons):

| Workflow | Artifacts | Publication index |
| --- | --- | --- |
| `release-cpu-wheels.yaml` | `symmetrix-xl` sdist + manylinux `x86-64-v3` wheels (CPython 3.10–3.14; OpenBLAS + `full` operators + MH0 AOT stage package via `MH0_AOT_MODEL`) | PyPI + TestPyPI |
| `release-backend-wheels.yaml` | `symmetrix-xl-cpu-avx512` add-on wheel (`r0` default; optional stage-package inputs) | PyPI |
| `release-cuda-wheels.yaml` | `symmetrix-xl-cuda<MAJOR>-<TARGET>` add-on wheels (`full` + MH0 stage package on `cuda13-sm120`; `r0` on other targets) | PyPI + TestPyPI |

All three open with the same `release-metadata` gate
(`.github/actions/release-metadata`): version agreement across
`symmetrix/pyproject.toml`, `symmetrix/source/symmetrix/__init__.py`,
`symmetrix/CMakeLists.txt` and `docs/conf.py`, plus a dated CHANGELOG heading.
Dry runs (no publish input) only require the version sources to agree;
publication additionally requires a dated heading, no `Unreleased` section,
and dispatch **from the matching tag** (`v<version>`).

## One-time repository setup

* Trusted Publisher on PyPI for `symmetrix-xl` scoped to this repository,
  `release-cpu-wheels.yaml`, and the `pypi` environment, plus the same for
  `testpypi` if the rehearsal is used.
* Trusted Publisher on PyPI for `symmetrix-xl-cpu-avx512` scoped to
  `release-backend-wheels.yaml` and the `pypi` environment.
* Trusted Publisher on each CUDA add-on project (`symmetrix-xl-cuda12-*`,
  `symmetrix-xl-cuda13-*`) scoped to `release-cuda-wheels.yaml` and its
  environment: `pypi-cuda<MAJOR>-<TARGET>` for PyPI (for example
  `pypi-cuda13-sm120`) and `testpypi-cuda<MAJOR>-<TARGET>` for the TestPyPI
  rehearsal. The publishing jobs request these environment names in their
  OIDC claims; a publisher scoped to plain `pypi` is rejected.
* GitHub environments `pypi`, `testpypi`, and the per-target CUDA names
  above, with any required approvers.
* Self-hosted qualification runners registered with labels
  `self-hosted,linux,x64,cuda` (`cuda-qualification.yaml`) and
  `self-hosted,linux,x64,hip,gfx1151` (`hip-qualification.yaml`).

## Cutting a release

1. **Close the changelog.** Replace `## X.Y.Z - Unreleased` with
   `## X.Y.Z - YYYY-MM-DD`. The date must not predate the latest prior
   release. No `Unreleased` section may remain anywhere in the file.
2. **Verify the version sources agree** locally:
   `python tools/check_release_metadata.py`.
3. **Run accelerator qualification** (manual gate, before publishing):
   start the self-hosted CUDA and HIP runners, dispatch
   `cuda-qualification.yaml` and `hip-qualification.yaml` on the release
   commit, confirm green, and stop the runners.
4. **Tag**: `git tag -a vX.Y.Z <commit> && git push origin vX.Y.Z`.
5. **TestPyPI rehearsal** (CPU and CUDA workflows): dispatch each workflow
   **on the tag ref** with `publish_testpypi=true`. Inspect the uploaded
   wheels from the TestPyPI project page.
6. **Publish**: dispatch the three workflows on the tag ref with
   `publish_pypi=true` (`release-cpu-wheels.yaml` first, then
   `release-backend-wheels.yaml`, then `release-cuda-wheels.yaml`). Publication
   jobs use Trusted Publishing (OIDC); no tokens are stored in the repository.
7. **Open the next section**: add `## X.Y.Z+1 - Unreleased` to the changelog.

### Optional DCU wheels for GitHub Releases

PR CI runs without DTK. Build and audit the wheels from the release tag on
a DTK host using {doc}`dcu_wheels`. For RCCL parity, run
`symmetrix/test/test_distributed_ase.py` with `SYMMETRIX_TEST_DCU_COUNT`
set to the number of allocated devices.

Once the matching GitHub Release exists, attach the Sugon frontend, three
DCU add-ons and their checksums manually. From the tagged checkout on a
connected host, use the same `STAGE` directory as the build guide.

```bash
set -eo pipefail
tag=$(git describe --tags --exact-match HEAD)
test "$(git rev-parse HEAD)" = "$(cat "$STAGE/COMMIT")"
python tools/check_release_metadata.py --require-tag --ref-type tag --ref-name "$tag"
cd "$STAGE/wheels"
sha256sum -c SHA256SUMS
suffix="${tag#v}-cp312-cp312-linux_x86_64.whl"
wheels=(symmetrix_xl-"$suffix" symmetrix_xl_dtk26_gfx{906,928,936}-"$suffix")
sha256sum "${wheels[@]}" > SHA256SUMS-dtk26-cp312
gh release upload "$tag" --repo bonan-group/symmetrix-xl "${wheels[@]}" SHA256SUMS-dtk26-cp312
```

List the Python, glibc, compiler, OpenBLAS and DTK requirements in the
release notes. The offline dependency wheels stay in the local kit.

### Self-hosted qualification runners

Repo-level qualification runners are kept **disabled and stopped by default**
and started only for manually dispatched qualification workflows:

```bash
# Start the runner service on the qualification host, then dispatch:
gh workflow run cuda-qualification.yaml --ref <branch-or-tag>
gh workflow run hip-qualification.yaml --ref <branch-or-tag>
gh run watch
# Stop the runner service after qualification finishes.
```

Never point `self-hosted` labels at workflows that run fork pull requests.

## Notes and known friction

* Pushing any change under `.github/workflows/` requires a credential with
  the `workflow` scope (`gh auth refresh -h github.com -s workflow`), or ask
  a maintainer to push the branch.
* Wheel audits bind the prebuilt-operator catalog to the deterministic plan
  from `symmetrix/source/symmetrix/foundation_operator_manifest.json`
  (`python tools/symmetrix_build.py plan-artifacts --mode r0|full --backend
  host|cuda --target ...` prints the expected artifact set). For `cuda13-sm120`
  release wheels, `tools/audit_cuda_release_wheel.py` validates
  `--prebuilt-mode full --require-mh0-aot` plus the bundled MH0 stage package;
  for portable CPU wheels, `tools/check_wheel_contents.py` validates
  `--require-cpu-runtime --require-stage-package <stage-dir>` against the
  source-free directory produced during the build. Never hardcode artifact
  counts; a contract test rejects bare integer comparisons.
* CUDA and HIP qualification steps are manifest-driven: they run from
  `symmetrix` and pass the `required_nodes` of
  `symmetrix/test/*_required_tests.json` directly to pytest.
* **Vendored gpulite / NVRTC symbol lookup**: the SpheriCart CUDA
  runtime-compile path resolves NVRTC by prefix-matching loaded modules
  against `libnvrtc`, which can match `libnvrtc-builtins.so` if builtins is
  mapped first (`Failed to load function: nvrtcCreateProgram`). The Python
  frontend (`symmetrix/source/symmetrix/jit.py`) automatically preloads
  `libnvrtc` before `libnvrtc-builtins` for packaged wheels; in raw
  C++/non-wheel environments where builtins is mapped first, preload the
  toolkit's real `libnvrtc` library via
  `LD_PRELOAD=/path/to/cuda/lib64/libnvrtc.so.<major>`.
