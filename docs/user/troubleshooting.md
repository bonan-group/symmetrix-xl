# Troubleshooting

Start every diagnosis in the exact Python environment used for evaluation:

```bash
symmetrix backend list
symmetrix backend show --probe
symmetrix doctor --json
```

On CPU/OpenMP, `doctor --json` must report one loaded OpenMP runtime and an
active worker team. On CUDA/HIP, it verifies the visible device and launches a
sentinel kernel (which does not replace a model-specific numerical test).

## Common issues and fixes

| Symptom | What to check | Fix |
|---|---|---|
| Multiple OpenMP runtimes or nested-team error on CPU | `symmetrix doctor --json` (`runtime.host_blas` and OpenMP checks) | Set `OMP_MAX_ACTIVE_LEVELS=1` and avoid mixing Intel/LLVM and GNU OpenMP runtimes; see {doc}`installation`. |
| Slow CPU throughput with OpenBLAS pthread warning | `symmetrix backend show --probe` | Link or build an OpenMP-threaded OpenBLAS (`USE_OPENMP=1`); see {doc}`installation`. |
| Staged execution refuses to load | Read the exception raised during construction. Check admission with `symmetrix prepare MODEL --stages --backend BACKEND --precision PRECISION --dry-run`. | Check the family, precision, and target in {doc}`/reference/execution_support_matrix`. A refused staged request raises before a calculator is returned. |
| JIT cache permission error (`writable by other users` or foreign owner) | `ls -ld "${SYMMETRIX_JIT_CACHE:-$HOME/.cache/symmetrix/execution-jit}"` | Restrict cache permissions (`chmod 700`) or set `SYMMETRIX_JIT_CACHE` to a private directory; sharing another user's cache explicitly requires `SYMMETRIX_JIT_TRUST_SHARED_CACHE=1`. |
| JIT publish error on Lustre / parallel filesystem (`EXDEV` or unsupported `renameat2`) | Error mentions atomic publish / `RENAME_NOREPLACE` | Set `SYMMETRIX_JIT_PUBLISH=lock-fallback` (see {doc}`execution`). |
| Missing cuFFT for `FourierD3Correction` or Polar PME | `symmetrix doctor --json` FFT probe | Reinstall the CUDA wheel with default dependencies (`nvidia-cufft` / `nvidia-cufft-cu12`) or set `SYMMETRIX_CUFFT_LIBRARY=/abs/path/to/libcufft.so.<11\|12>`. |
| Legacy format-1 or format-2 JSON rejected | Error names `symmetrix_format_version` | Format-1 files must be re-exported from the checkpoint with `symmetrix_extract_mace`. Format-2 compact files can be migrated in place with `symmetrix_recompose_mace_json --input old.json --output new.json`. |
| Source checkout edits not taking effect | `python tools/symmetrix_build.py verify` | Reinstall or run `develop` if `source_content_sha256` or `native_source_content_sha256` mismatches the worktree. |

On a successfully constructed calculator, `calc.staged_selection_reason`
describes the selected recipe. For a failed bundle load on an existing
native MH-0 evaluator, inspect
`evaluator.foundation_pipeline_report["rejection_reason"]`.

## Reporting execution or numerical issues

For direct or staged execution failures, collect:

- the output of `symmetrix backend list`, `symmetrix version --probe`, and `symmetrix doctor --json`,
- `SYMMETRIX_BACKEND`, `SYMMETRIX_JIT_CACHE`, and compiler/toolkit versions,
- the execution-plan or staged report, model hash, precision, atom and directed-edge counts, cutoff, and skin.

To compare energies, forces, and stress against the `mace-torch` reference
implementation:

```python
from mace.calculators import MACECalculator

reference = MACECalculator(model_paths="srtio3-mace.model", device="cpu")
```

See {doc}`/reference/execution_support_matrix` for the public support boundary
and {doc}`/streamed_edge_execution` for architecture and diagnostics.

## First-call performance and repeated species sets

When reviewing staged CUDA FP32 MH0 startup time, save
`calc.autotune_report()` and `calc.r1_schedule_report()` along with
`calc.jit_status`. A tuning status of `measured` indicates a new decision;
`hit` indicates reuse of a cached decision; `pending` indicates that the
stage has yet to see a nonempty launch. `memory_only` indicates that the
measured decision is available in the loaded module but could not be
persisted. The report includes the cache path and the measured workload.

For screening or composition changes, save `calc.radial_table_cache_report()`
to inspect pair and assembled-table hits, misses, evictions, and retained
bytes. The table caches belong to the current evaluator and can be bounded
with `calc.set_radial_table_cache_limits(...)`. Compare cold and
steady-state evaluations separately, using the same calculator for a
repeated-species measurement. See {doc}`/user/execution` for the staged
tuning and table reuse workflow.
