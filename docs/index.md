# Symmetrix-XL Documentation

Symmetrix-XL runs MACE atomistic foundation models at large scale and low
latency through Python, ASE, Kokkos CPU/GPU backends, Apple Metal, and LAMMPS
pair styles. Supported model families include standard MACE (MH-0), MACE-MH-1
(`MACE_Nonlinear`), MACEField, MACELES, and MACE-POLAR-1 (`MACE_Polar`), along
with native DFT-D2, DFT-D3, and FourierD3 dispersion corrections,
multi-structure batching, alchemical message mixing, and staged fine-tuning.

**Where to start:**

- New users: {doc}`user/getting_started` and {doc}`user/installation`
- Common usage guides:
  - {doc}`user/ase_md` (NVE, NVT, NPT, and `tile-v4` large cells in Python)
  - {doc}`user/lammps_md` (single-rank and multi-rank MPI LAMMPS MD)
  - {doc}`user/batch_md` and {doc}`user/batch_relaxation` (batched small-cell MD and high-throughput geometry optimization via TorchSim and AtomBatch)
- Models, export, and properties: {doc}`user/models`, {doc}`mace_les`, and {doc}`user/dispersion_corrections`
- Whole-module vs. staged execution, tiling, and fine-tuning: {doc}`user/execution`
- LAMMPS build & pair-style reference: {doc}`user/lammps`
- Exact capabilities and public APIs: {doc}`reference/execution_support_matrix` and {doc}`reference/python_api`

```{toctree}
:maxdepth: 2
:caption: User Guide

user/index
```

```{toctree}
:maxdepth: 2
:caption: Developer Guide

developer/index
```

```{toctree}
:maxdepth: 2
:caption: Reference

reference/index
```
