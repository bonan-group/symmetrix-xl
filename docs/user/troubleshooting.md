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
