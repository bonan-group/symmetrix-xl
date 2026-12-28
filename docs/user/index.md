# User Guide

These pages cover installation, model conversion, common simulation workflows
(ASE MD, LAMMPS MD and multi-rank MPI, and batched small-cell MD and
high-throughput geometry optimization via TorchSim and AtomBatch), dispersion
corrections, backend selection, and troubleshooting.

- **Setup**: {doc}`overview`, {doc}`getting_started`, {doc}`installation`, {doc}`backends`, {doc}`dcu`, {doc}`metal`
- **Common usage**: {doc}`ase_md`, {doc}`lammps_md`, {doc}`batch_md`, {doc}`batch_relaxation`, {doc}`batch_evaluation`
- **Models & chemistry**: {doc}`models` (including {ref}`metatrain-export` and {ref}`model-committees`), {doc}`/mace_les`, {doc}`dispersion_corrections`
- **Execution & integrations**: {doc}`execution`, {doc}`lammps`, {doc}`troubleshooting`, {doc}`source_guides`

```{toctree}
:maxdepth: 1
:caption: Setup

overview
getting_started
installation
backends
dcu
metal
```

```{toctree}
:maxdepth: 1
:caption: Common Usage

ase_md
lammps_md
batch_md
batch_relaxation
batch_evaluation
```

```{toctree}
:maxdepth: 1
:caption: Models and Execution

models
/mace_les
dispersion_corrections
execution
lammps
troubleshooting
source_guides
```
