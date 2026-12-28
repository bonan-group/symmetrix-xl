"""Single-node ASE decomposition and persistent worker protocol."""

import os
from collections import Counter
from itertools import product
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pytest
from ase import Atoms
from ase.neighborlist import neighbor_list
from symmetrix import DistributedSymmetrix, distributed


@pytest.mark.parametrize("grid", [(2, 2, 1), (1, 1, 1), (2, 1, 1), (8, 1, 1)])
def test_domain_edges_match_ase(grid, accelerator_capabilities):
    # Exercise the same receiver filter on CPU CI and HIP, including empty ranks.
    from symmetrix import load_backend

    native = load_backend()
    atoms = Atoms(
        "HOHOH",
        scaled_positions=[
            [1.1, 0.04, 0.07],
            [0.6, 0.1, 0.09],
            [0.2, 0.7, 0.3],
            [0.8, 0.6, 0.2],
            [0.3, 0.8, 0.2],
        ],
        cell=[[2, 0, 0], [0.5, 2, 0], [0.2, 0.1, 4]],
        pbc=True,
    )
    for pbc in product((False, True), repeat=3):
        sample = atoms.copy()
        sample.pbc = pbc
        sample.cell = atoms.cell.uncomplete(pbc)
        positions, cell = distributed._domain_geometry(sample, 2.51)
        inverse = np.linalg.inv(cell)
        bins = np.floor((positions @ inverse % 1) * grid).astype(int)
        owner = np.ravel_multi_index(bins.T, grid)
        actual = Counter()
        for rank in range(np.prod(grid)):
            graph = native._kokkos_periodic_neighbor_graph(
                positions, cell, inverse, 2.51, rank, grid
            )
            receivers = np.repeat(np.arange(len(sample)), graph["num_neigh"])
            assert np.all(owner[receivers] == rank)
            actual.update(zip(receivers, graph["sources"], map(tuple, graph["shifts"])))
        i, j, shifts = neighbor_list("ijS", sample, 2.51)
        assert actual == Counter(zip(i, j, map(tuple, shifts))), pbc


def _fixture_worker(pipe, rank, devices, model_file, overlap):
    # Exercise real spawn, shared memory and the parent's result reduction.
    pipe.send((True, (str(rank), ((1, 8), 2.0), b"key")))
    assert pipe.recv() == b"key"
    pipe.send((True, None))
    memory = None
    while True:
        command, payload = pipe.recv()
        if command in ("release", "stop"):
            if memory is not None:
                memory.close()
                memory = None
            if command == "stop":
                return
        elif command == "domain":
            (name, layout), _, inverse, _, grid = payload
            shared = SharedMemory(name=name)
            inputs = distributed._map(shared.buf, layout)
            np.testing.assert_array_equal(inputs["types"], [0, 1])
            # Both atoms in this fixture are neighbors, even after migration.
            bins = np.floor((inputs["positions"] @ inverse) % 1 * grid).astype(int)
            owned = np.ravel_multi_index(bins.T, grid) == rank
            local = np.argsort(~owned) if owned.any() else np.empty(0, dtype=int)
            del inputs
            shared.close()
            pipe.send((True, (owned.sum(), owned.sum(), local)))
            continue
        elif command == "attach":
            name, layout = payload
            memory = SharedMemory(name=name)
            data = distributed._map(memory.buf, layout)
        elif command == "evaluate":
            n = len(data["energies"])
            data["energies"][:] = data["positions"][:n, 0]
            data["forces"][:] = rank + 1
            pipe.send((True, np.arange(9).reshape(3, 3) * (rank + 1)))
            continue
        pipe.send((True, None))


def test_worker_reuse_migration_and_cleanup(monkeypatch):
    monkeypatch.setattr(distributed, "_worker", _fixture_worker)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3,5")
    atoms = Atoms(
        "HO",
        positions=[[2.1, 0, 0], [1.95, 0, 0]],
        cell=[4] * 3,
        pbc=True,
    )
    with DistributedSymmetrix(__file__, devices=[0, 1]) as calc:
        atoms.calc = calc
        np.testing.assert_array_equal(atoms.get_forces(), np.full((2, 3), 3))
        np.testing.assert_array_equal(atoms.get_stress(), [0, 12, 24, 18, 12, 6])
        np.testing.assert_array_equal(atoms.get_potential_energies(), [2.1, 1.95])
        names = [block.name for block, _, _ in calc._buffers]
        atoms.positions[1, 0] += 0.1
        assert atoms.get_potential_energy() == pytest.approx(4.15)
        assert calc.rebuilds == 1
        assert calc.neighbor_graph_backend == "kokkos"
        assert calc.domain_edges == (1, 1)
        atoms.positions[1, 0] += 0.3
        np.testing.assert_array_equal(atoms.get_forces(), np.full((2, 3), 2))
        assert calc.rebuilds == 2
        assert calc.domain_edges == (0, 2)
        names.extend(block.name for block, _, _ in calc._buffers)
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)
    with pytest.raises(RuntimeError, match="closed"):
        atoms.get_forces()


@pytest.mark.hip
@pytest.mark.parametrize("overlap", [False, True])
def test_hip_distributed_parity(tmp_path, overlap):
    from symmetrix import Symmetrix
    from test_staged_distributed_native import (
        _lattice_atoms,
        _two_layer_signal_model,
        _write_model,
    )

    count = int(os.environ.get("SYMMETRIX_TEST_DCU_COUNT", "0"))
    if not count:
        pytest.skip(
            "set SYMMETRIX_TEST_DCU_COUNT to the allocated HIP device count with RCCL"
        )
    model = _write_model(tmp_path, "distributed", _two_layer_signal_model())
    atoms = _lattice_atoms().repeat((3, 2, 1))
    reference = Symmetrix(
        str(model),
        dtype="float32",
        execution_pipeline="staged",
        execution_staged={"state_policy": "full-retention-v1", "tile_mode": "untiled"},
    )

    def check(calc):
        properties = ["energy", "energies", "forces"]
        if atoms.cell.rank == 3:
            properties.append("stress")
        for name in properties:
            np.testing.assert_allclose(
                calc.get_property(name, atoms),
                reference.get_property(name, atoms),
                rtol=3e-5,
                atol=1e-7,
                err_msg=name,
            )

    with DistributedSymmetrix(model, devices=range(count), overlap=overlap) as calc:
        for displacement in (0.0, 0.05, 0.3):
            atoms.positions[0, 0] += displacement
            check(calc)
        assert calc.rebuilds == 2
        assert calc.neighbor_graph_backend == "kokkos"
        assert all(
            set(data) == {"positions", "forces", "energies", "local"}
            for _, data, _ in calc._buffers
        )
        assert sum(calc.domain_edges) == len(
            neighbor_list("i", atoms, calc.cutoff + calc.skin)
        )
        # Exercise empty domains and recovery with a tilted cell.
        original = atoms.cell.copy()
        atoms.translate([0.5, 0.5, 0.5])
        atoms.set_cell(original * 4)
        for cell in (
            atoms.cell.copy(),
            original + [[0, 0, 0], [0.1, 0, 0], [0, 0, 0]],
        ):
            atoms.set_cell(cell)
            check(calc)
            if np.array_equal(cell, original * 4) and count > 1:
                assert (
                    sum(len(data["energies"]) == 0 for _, data, _ in calc._buffers)
                    == count - 1
                )

        # Keep the physical volume for slab stress, then remove the cell.
        atoms.pbc = [True, True, False]
        check(calc)
        atoms.pbc = [False, True, False]
        atoms.set_cell(atoms.cell.uncomplete(atoms.pbc))
        check(calc)
        atoms.pbc = False
        atoms.set_cell([0, 0, 0])
        check(calc)
        builds = calc.rebuilds
        atoms.positions[0, 1] -= 0.1
        check(calc)
        assert calc.rebuilds == builds


def _failed_worker(pipe, rank, devices, model_file, overlap):
    if rank:
        pipe.send((False, "failed to load model"))
    else:
        pipe.recv()


def test_startup_failure_stops_blocked_peer(monkeypatch):
    monkeypatch.setattr(distributed, "_worker", _failed_worker)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1")
    calc = DistributedSymmetrix(__file__, devices=[0, 1], timeout=10)
    with pytest.raises(
        RuntimeError, match="DCU worker 1 failed.*\nfailed to load model"
    ):
        calc.get_potential_energy(Atoms("H", cell=[4] * 3, pbc=True))
    assert not calc._workers
    calc.close()


def test_rebuild_inputs_and_device_visibility(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "5,3")
    with pytest.raises(ValueError, match="visible"):
        DistributedSymmetrix(__file__, devices=[2])
    with pytest.raises(ValueError, match="distinct"):
        DistributedSymmetrix(__file__, devices=[1, 1])
    with DistributedSymmetrix(__file__, devices=[1, 0]) as calc:
        assert calc._devices == ("3", "5")
        ref = Atoms("HO", positions=[[0, 0, 0], [1, 1, 1]], cell=[4] * 3, pbc=True)
        calc._reference = ref
        assert not calc._rebuild_needed(ref.copy())
        assert calc._rebuild_needed(ref[::-1])
        for attr, value in (("pbc", False), ("cell", [4, 4, 5])):
            changed = ref.copy()
            setattr(changed, attr, value)
            assert calc._rebuild_needed(changed)
        for delta in (calc.skin / 2, 4.0):
            changed = ref.copy()
            changed.positions[0, 0] += delta
            assert calc._rebuild_needed(changed)


def test_invalid_cell_rejected_before_spawn(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    with DistributedSymmetrix(__file__, devices=[0]) as calc:
        with pytest.raises(ValueError, match="independent cell vectors"):
            calc.get_potential_energy(Atoms("H", cell=[5, 5, 0], pbc=True))
        with pytest.raises(ValueError, match="nonzero volume"):
            calc.get_stress(Atoms("H"))
        assert not calc._workers


def test_explicit_host_neighbors_rejected(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "host")
    with pytest.raises(ValueError, match="requires Kokkos"):
        DistributedSymmetrix(__file__, devices=[0])
