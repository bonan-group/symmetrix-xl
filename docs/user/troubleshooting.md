# Troubleshooting

Use `symmetrix backend list` to identify installed backends and `symmetrix
doctor` to inspect the selected runtime. Run both commands in the exact Python
environment used for evaluation.

```bash
symmetrix backend list
symmetrix backend show
symmetrix doctor --json
```

On CPU/OpenMP, `doctor --json` must report one expected loaded OpenMP runtime
and an actual worker team. CUDA/HIP checks verify the visible device and launch
a sentinel kernel; they do not replace a model-specific numerical test.

For direct execution failures, preserve the execution-plan report, model hash,
backend information, precision, atom and directed-edge counts, cutoff, and
skin. See {doc}`/reference/execution_support_matrix` for the public support
boundary and {doc}`/streamed_edge_execution` for architecture and diagnostics.

For an unsupported or failed direct artifact, retain the error and reproduce
the reference energy, forces, and stress with mace-torch:

```python
from mace.calculators import mace_mp

reference = mace_mp(model="srtio3-mace.model")
```

Also record `SYMMETRIX_BACKEND`, `SYMMETRIX_JIT_CACHE`, compiler/toolkit
version, and the output of `backend list`. Symmetrix serves only the prepared
direct route; mace-torch is the reference implementation.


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
