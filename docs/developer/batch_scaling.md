# Batch scaling for small periodic crystals

Use this reference to choose a batch size for repeated evaluations, independent
single points or short relaxations. The sweep increases the number of systems
in one call and measures end-to-end time per atom. It uses the public
workflows in {doc}`/user/batch_relaxation` and a persistent evaluator for
comparison.

## Workload and timing

The driver `benchmarks/mh0_batch_scaling.py` takes a deterministic prefix of
strained, displaced SrTiO₃ crystals from `mh0_applications.py`. Each group of
three contains 5, 10 and 20 atoms in 1×1×1, 1×1×2 and 2×2×1 cells. The
one-system row uses only the five-atom cell. Compare rows from three systems
onward for a constant size distribution.

All timings use the staged MH0 foundation cursor with the MACE-OMAT-0 medium
model, FP32, a 6 Å cutoff and a 0.5 Å neighbor skin. Each row runs in a fresh
process. The numbers are medians of five wall-clock samples after warmup.
Lower values mean higher throughput.

- **Joined** requests energy, forces and stress. The same
  `JoinedBatchEvaluator` keeps one `Source` per crystal. The first atom moves
  back and forth by 0.001 Å between evaluations, inside the skin. Three
  warmup calls cover initial graph construction and the first reuse. At
  one system the driver calls `calculate()` directly.
- **Single point** calls `singlepoint_batch` for energy, forces and stress.
  Each call includes fresh neighbor state, copying structures and attaching
  ASE results.
- **Fixed FIRE** and **cell FIRE** call `relax_batch` for five optimizer
  updates, including the initial and final evaluations. Fixed cells request
  energy and forces. Variable cells also request stress and use the
  Fréchet cell filter.
- **TorchSim** runs variable-cell FIRE via `symmetrix.torchsim.relax` with
  all systems active, the host bridge and FP64 optimizer state on CUDA.
  The timer includes device synchronization.

The public workflows each have one warmup call. Relaxations use
`fmax=1e-8` to keep the group full. The driver checks every system completed
five updates and divides elapsed time by five times the total atom count.
These are fixed-length timings. Convergence and changing group membership
can change throughput. Validation and model loading take place outside the
timed interval.

## Device neighbor construction

For staged two-layer MACE, the CUDA builder now constructs one segmented
neighbor graph for the batch. It keeps the edge indices and image shifts on
the GPU. The host supplies positions, cells and periodic axes and reads
receiver counts for scheduling. For small batches the builder splits each
receiver's search across threads and scans the counts in image order.

The following RTX 5090 comparison uses the same model and timing protocol
as the scaling sweep below. Both arms use source fingerprint
`c8884df1e94bb197`. Each pair gives the host builder followed by the Kokkos
builder, in µs/atom for evaluations and µs/atom/step for relaxation.

| Systems | Atoms | Joined | Single point | Fixed FIRE | Cell FIRE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 140 | 3.49 / 3.47 | 23.13 / 20.92 | 13.37 / 12.93 | 38.22 / 36.46 |
| 96 | 1120 | 1.86 / 1.78 | 19.43 / 5.80 | 11.45 / 7.60 | 33.16 / 29.11 |
| 192 | 2240 | 1.72 / 1.61 | 18.58 / 4.76 | 10.27 / 7.19 | 33.11 / 28.69 |

At 96 systems the public single-point call is 3.35× faster. A warm joined
call already reuses its graph. A five-update relaxation builds the graph
once and can reuse it for the remaining evaluations. Those workflows spend
less of their time constructing neighbors.

To repeat the comparison, use the CUDA setup below and run each arm in a
fresh process. Check `neighbor` in each record for `host` or `kokkos`.

```bash
for backend in host automatic; do
    for n in 12 96 192; do
        SYMMETRIX_NEIGHBOR_BACKEND="$backend" timeout -k 1 56 taskset -c "$core" \
            python benchmarks/mh0_batch_scaling.py model.json --count "$n" \
            --out "$out/compare-$backend-$n.json" || break
    done
done
```

## Reference measurements with host neighbor construction

The CPU used one physical core of an AMD Ryzen 9 9950X3D2. The GPU used
an NVIDIA GeForce RTX 5090 (32 GB, driver 610.43.02, CUDA 13.3) with the
same host affinity. Both used Python 3.12.13, ASE 3.30.0 and matscipy 1.3.1.
The GPU run used PyTorch 2.13.0+cu130 and torch-sim-atomistic 0.7.0. With
automatic neighbor selection the multi-system runs used the host path.
The GPU singleton used Kokkos.

### RTX 5090

All values are in µs/atom for evaluations and µs/atom/step for relaxation.

| Systems | Atoms | Joined | Single point | Fixed FIRE | Cell FIRE | TorchSim |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 75.31 | 70.74 | 107.79 | 1100.95 | 1891.27 |
| 3 | 35 | 10.46 | 34.58 | 23.33 | 53.15 | 163.77 |
| 6 | 70 | 5.69 | 26.86 | 16.79 | 43.37 | 99.51 |
| 12 | 140 | 3.48 | 22.76 | 13.20 | 38.24 | 67.09 |
| 24 | 280 | 2.52 | 20.51 | 11.70 | 35.43 | 50.85 |
| 48 | 560 | 2.06 | 19.60 | 10.68 | 33.77 | 42.72 |
| 96 | 1120 | 1.85 | 18.79 | 10.28 | 32.92 | 38.81 |
| 192 | 2240 | 1.70 | 18.74 | 10.00 | 32.63 | 36.62 |
| 384 | 4480 | 1.56 | 23.03 | 11.34 | 32.52 | 36.42 |

### Single CPU core

All values are in µs/atom for evaluations and µs/atom/step for relaxation.

| Systems | Atoms | Joined | Single point | Fixed FIRE | Cell FIRE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 141.67 | 133.72 | 176.86 | 259.92 |
| 3 | 35 | 100.37 | 122.83 | 129.49 | 160.98 |
| 6 | 70 | 96.59 | 117.75 | 124.69 | 154.08 |
| 12 | 140 | 95.25 | 113.67 | 121.50 | 147.11 |
| 24 | 280 | 95.22 | 113.19 | 120.95 | 145.78 |
| 48 | 560 | 94.55 | 113.46 | 120.28 | 144.77 |
| 96 | 1120 | 93.74 | 111.97 | 119.16 | 143.08 |
| 192 | 2240 | 97.72 | 114.86 | 123.20 | 146.80 |

## Choosing a batch size with host neighbor construction

For repeated evaluations on the GPU, going from 3 to 96 systems raises
throughput from about 96,000 to 541,000 atoms/s. At 384 systems it reaches
641,000 atoms/s. The single-core CPU already takes about 95 µs/atom at
12 systems and stays within 4% of that value through 192 systems.

For independent GPU single points, 96 and 192 systems both deliver about
53,000 atoms/s. The five samples at 384 range from 18.49 to 34.27 µs/atom.
The persistent evaluator reuses the candidate graph, while each public call
starts with new structures and neighbor state. The gap includes all work
between the two entry points, including result packaging.

For GPU relaxation, doubling the group from 96 to 192 improves fixed-cell
FIRE throughput by about 3% and variable-cell ASE FIRE by about 1%.
TorchSim gains about 6% over the same interval. At 192 systems, variable-cell
ASE FIRE takes about 73 ms per update for the entire group. These timings
describe small periodic crystals with this model and hardware.

## Reproduce the sweep

Use a verified environment from {doc}`build_and_test` with the target backend
installed. Export the MACE-OMAT-0 medium checkpoint with
`symmetrix_extract_mace --model mace-omat-0-medium.model --output model.json`.
The reference uses the released MH0 export identified in
`benchmarks/pipeline_lockstep.py` with SHA-256
`efe09f4461ff3f10ec6b1280ad24671c345a0c0481d0262cf8bb53507436d90b`.
The measured source fingerprint starts with `96b4ecf298dda857`.

Run from the repository root. Choose a free physical core and leave its
SMT sibling idle. Set `core` to the corresponding logical CPU. The CUDA run
requires CUDA-enabled PyTorch and TorchSim for the optional last column.

```bash
export OMP_NUM_THREADS=1 KOKKOS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_PROC_BIND=false SYMMETRIX_JIT_POLICY=required
export SYMMETRIX_NEIGHBOR_BACKEND=automatic
core=4
out=benchmarks/.artifacts/batch-scaling
export SYMMETRIX_BACKEND=cuda13-sm120
python tools/symmetrix_build.py verify --backend "$SYMMETRIX_BACKEND"
# For the historical sweep, use the source fingerprint listed above.
# Keep automatic selection on that revision to reproduce the GPU singleton.
for n in 1 3 6 12 24 48 96 192 384; do
    timeout -k 1 56 taskset -c "$core" python benchmarks/mh0_batch_scaling.py \
        model.json --count "$n" --torchsim --out "$out/cuda-$n.json" || break
done

export SYMMETRIX_BACKEND=cpu
python tools/symmetrix_build.py verify --backend cpu
for n in 1 3 6 12 24 48 96 192; do
    timeout -k 1 56 taskset -c "$core" python benchmarks/mh0_batch_scaling.py \
        model.json --count "$n" --out "$out/cpu-$n.json" || break
done
```

Check each JSON record for the requested sizes, properties, cutoff, skin and
directed edge counts at both radii. Each entry under `records` includes the
raw wall times in `seconds` and the normalized median in `us_per_atom_step`.
For single points one evaluation counts as one atom-step. Multiply the
median by the atom count to get microseconds per call or optimizer update.
Divide one million by the median to get atoms or atom-steps per second.
