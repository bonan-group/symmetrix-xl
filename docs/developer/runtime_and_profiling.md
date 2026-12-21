# Runtime and Profiling

Record the imported Python package, extension path and hash, Kokkos execution
space, model hash, precision, graph dimensions, cutoff, and skin before
qualifying performance. Use a task-specific JIT cache and warm all artifacts
before steady-state measurements.

## GPU timeline and kernel profiling

Use Nsight Systems first on CUDA to identify timeline and transfer bottlenecks
before collecting narrowly filtered Nsight Compute kernel metrics (Nsight
Compute replays kernels and must never be used for end-to-end timing):

```bash
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --force-overwrite=true -o "$HOME/tmp/symmetrix-profile/system" \
  /path/to/warmed-command
nsys stats "$HOME/tmp/symmetrix-profile/system.nsys-rep"
```

On AMD HIP, warm hipRTC first and profile with `rocprofv3`:

```bash
rocprofv3 --kernel-trace --stats -- /path/to/warmed-command
```

On CPU, bind the process before Python imports BLAS or Kokkos, pin BLAS to one
thread when OpenMP supplies outer parallelism, and treat the one-physical-core
result as the primary optimization metric.

## CUDA memory measurement

Measure allocated bytes via CUPTI rather than polling `nvidia-smi`:

```bash
nsys profile --trace=cuda --cuda-memory-usage=true \
  -o "$HOME/tmp/symmetrix-profile/mem" /path/to/warmed-command
nsys stats --report cuda_gpu_mem_size_sum "$HOME/tmp/symmetrix-profile/mem.nsys-rep"
```

For exact peak live bytes, export the report to SQLite and replay
`CUDA_GPU_MEMORY_USAGE_EVENTS` (add `bytes` on `ALLOCATION`, subtract on
`DEALLOCATION`, keyed by `address`). Do not use `nvidia-smi` `used_memory`
(includes 0.5–0.6 GiB CUDA context/driver overhead and 20–35 ms polling),
Python sampler threads (blocked by the GIL during native walks), `LD_PRELOAD`
allocation interposers (incompatible with static cudart), or native reserved
capacity counters alone as live-memory measurements.

## LAMMPS communication attribution

`compute symmetrix/timing` is the production-level attribution for the
blocking hidden-state exchange inside Symmetrix pair evaluation. Its local
counters use the LAMMPS steady wall clock. On Kokkos paths the communication
timer starts after the existing pre-communication fence and stops after the
existing post-communication fence; do not add a fence to refine this timer.
The compute separately enables fences around the full Kokkos pair call. These
are required so the percentage denominator contains completed accelerator work,
and they are absent unless the compute is defined. Measure their effect with
alternating warmed runs before treating the summary as non-perturbing.

The compute selects the rank with maximum measured Symmetrix pair time before
forming `SxH1CommPct`, `SxPair`, `SxNonComm`, `SxH1Comm`, `SxH1Fwd`, and
`SxH1Rev`. Do not form a compute-only estimate by subtracting independently
reduced maxima. Rank min/mean/max percentages and max/mean communication
imbalance are secondary load-balance diagnostics. MPI wait caused by uneven
rank work is intentionally included, so call the measurement blocking
communication-path time rather than network latency.

Query the compute once after a warmed measurement block. A query performs an
`MPI_Allgather` and must not be placed in every measured timestep. Cross-check
host-staged and device-direct results with Nsight Systems or `rocprofv3`, and
report LAMMPS `Pair`, ordinary `Comm`, `SxNonComm`, and `SxH1Comm` separately
in `us/atom/pair-evaluation`, together with the required workload and binary
provenance.
