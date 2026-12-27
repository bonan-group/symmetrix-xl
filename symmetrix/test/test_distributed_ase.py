"""Single-node ASE decomposition and persistent worker protocol."""

import os
from collections import Counter
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pytest
from ase import Atoms
from ase.neighborlist import neighbor_list
from symmetrix import DistributedSymmetrix, distributed


def _partitions(atoms, grid, cutoff, species, device=False):
    from symmetrix import load_backend

    plan, parts, sources, shifts = distributed._partition_graph(
        load_backend(), atoms, grid, cutoff, species, device
    )
    result = []
    for rank, (part, edges) in enumerate(parts):
        layout, size = distributed._layout(part, edges)
        views = distributed._map(bytearray(size), layout)
        distributed._write_partition(plan, rank, part, sources, shifts, views)
        result.append(views)
    return result


@pytest.mark.parametrize("grid", [(1, 1, 1), (2, 1, 1), (2, 2, 1), (8, 1, 1)])
@pytest.mark.parametrize("device", [False, True])
def test_image_edges_and_peer_order(grid, device, accelerator_capabilities):
    atoms = Atoms(
        "HOHOH",
        scaled_positions=[
            [1.1, 0, 0],
            [0.6, 0.1, 0],
            [0.2, 0.7, 0.3],
            [0.8, 0.6, 0.2],
            [0.3, 0.8, 0.2],
        ],
        cell=[[2, 0, 0], [0.5, 2, 0], [0.2, 0.1, 4]],
        pbc=[True, True, device],
    )
    plans = _partitions(atoms, grid, 2.51, (8, 1), device)
    i, j, shifts = neighbor_list("ijS", atoms, 2.51)
    expected = Counter(zip(i, j, map(tuple, shifts)))
    actual = Counter()
    owners = []
    for rank, plan in enumerate(plans):
        ids = plan["local"]
        n = len(plan["counts"])
        owners.extend(ids[:n])
        assert len(set(ids)) == len(ids)
        np.testing.assert_array_equal(plan["types"], atoms.numbers[ids] == 1)
        np.testing.assert_array_equal(
            plan["receivers"], np.repeat(np.arange(n), plan["counts"])
        )
        actual.update(
            zip(
                ids[plan["receivers"]], ids[plan["sources"]], map(tuple, plan["shifts"])
            )
        )
        ghosts = np.split(ids[n:], np.cumsum(plan["incoming"])[:-1])
        for peer, remote in enumerate(plans):
            blocks = np.split(remote["supply"], np.cumsum(remote["outgoing"])[:-1])
            assert np.all(blocks[rank] < len(remote["counts"]))
            np.testing.assert_array_equal(ghosts[peer], remote["local"][blocks[rank]])
    assert sorted(owners) == list(range(len(atoms)))
    assert actual == expected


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
        elif command == "build":
            from symmetrix import load_backend

            distributed._build_partitions(pipe, load_backend(), (1, 8), payload)
        elif command == "prepare":
            (name, layout), _ = payload
            memory = SharedMemory(name=name)
            data = distributed._map(memory.buf, layout)
        elif command == "evaluate":
            n = len(data["counts"])
            data["energies"][:] = data["positions"][:n, 0]
            data["forces"][:] = rank + 1
            pipe.send((True, np.arange(9).reshape(3, 3) * (rank + 1)))
            continue
        pipe.send((True, None))


@pytest.mark.parametrize("backend,periodic", [("host", True), ("automatic", False)])
def test_worker_reuse_migration_and_cleanup(monkeypatch, backend, periodic):
    monkeypatch.setattr(distributed, "_worker", _fixture_worker)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3,5")
    atoms = Atoms(
        "HO",
        positions=[[2.1, 0, 0], [1.95, 0, 0]],
        cell=[4] * 3,
        pbc=[True, True, periodic],
    )
    with DistributedSymmetrix(
        __file__, devices=[0, 1], neighbor_backend=backend
    ) as calc:
        atoms.calc = calc
        np.testing.assert_array_equal(atoms.get_forces(), np.full((2, 3), 3))
        np.testing.assert_array_equal(atoms.get_stress(), [0, 12, 24, 18, 12, 6])
        np.testing.assert_array_equal(atoms.get_potential_energies(), [2.1, 1.95])
        names = [block.name for block, _, _ in calc._buffers]
        atoms.positions[1, 0] += 0.1
        assert atoms.get_potential_energy() == pytest.approx(4.15)
        assert calc.rebuilds == 1
        assert calc.neighbor_graph_backend == "host"
        atoms.positions[1, 0] += 0.3
        np.testing.assert_array_equal(atoms.get_forces(), np.full((2, 3), 2))
        assert calc.rebuilds == 2
        names.extend(block.name for block, _, _ in calc._buffers)
    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)
    with pytest.raises(RuntimeError, match="closed"):
        atoms.get_forces()


@pytest.mark.hip
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("decomposition", ["cpu", "device"])
def test_hip_distributed_parity(tmp_path, overlap, decomposition):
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
    with DistributedSymmetrix(
        model,
        devices=range(count),
        overlap=overlap,
        neighbor_backend="automatic",
        decomposition=decomposition,
    ) as calc:
        for displacement in (0.0, 0.05, 0.3):
            atoms.positions[0, 0] += displacement
            for name in ("energy", "energies", "forces", "stress"):
                np.testing.assert_allclose(
                    calc.get_property(name, atoms),
                    reference.get_property(name, atoms),
                    rtol=3e-5,
                    atol=1e-7,
                    err_msg=name,
                )
        assert calc.rebuilds == 2
        assert calc.neighbor_graph_backend == "kokkos"
        if decomposition == "device":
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
                for name in ("energy", "energies", "forces", "stress"):
                    np.testing.assert_allclose(
                        calc.get_property(name, atoms),
                        reference.get_property(name, atoms),
                        rtol=3e-5,
                        atol=1e-7,
                        err_msg=name,
                    )
                if np.array_equal(cell, original * 4) and count > 1:
                    assert (
                        sum(len(data["energies"]) == 0 for _, data, _ in calc._buffers)
                        == count - 1
                    )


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
        calc.get_potential_energy(Atoms("H"))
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


@pytest.mark.host
@pytest.mark.parametrize("grid", [(2, 1, 1), (2, 2, 1)])
def test_native_partition_parity(tmp_path, grid):
    """Replay the actual peer blocks on CPU through the native phase seams."""
    from ase.stress import full_3x3_to_voigt_6_stress
    from symmetrix import Symmetrix
    from symmetrix import symmetrix as native
    from test_staged_distributed_native import (
        _lattice_atoms,
        _two_layer_signal_model,
        _write_model,
    )

    path = _write_model(tmp_path, "distributed", _two_layer_signal_model())

    def calculator():
        return Symmetrix(
            str(path),
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={
                "state_policy": "full-retention-v1",
                "tile_mode": "untiled",
            },
        )

    atoms = _lattice_atoms().repeat((3, 2, 1))
    reference = calculator()
    plans = _partitions(
        atoms, grid, reference.evaluator.r_cut + 0.5, reference.evaluator.atomic_numbers
    )
    calculators = [calculator() for _ in plans]
    models = [calc.evaluator for calc in calculators]

    class HostHalo:
        def prepare(self, model, owned, supply, outgoing, incoming, targets, shifts):
            x = atoms.positions[plan["local"]]
            vectors = x[plan["sources"]] - x[targets] + shifts
            native.begin_foundation_distributed_evaluation_for_testing(
                model, vectors.ravel(), np.linalg.norm(vectors, axis=1), 0
            )

    for plan, model in zip(plans, models):
        distributed._prepare(model, HostHalo(), plan, atoms.cell.array)

    rows = [native.foundation_pipeline_node_to_row_for_testing(m) for m in models]
    h1 = [native.foundation_pipeline_h1_view_for_testing(m) for m in models]
    links = []
    for rank, (plan, model) in enumerate(zip(plans, models)):
        buffer = np.full_like(h1[rank], np.nan)
        start = len(plan["counts"])
        for peer, remote in enumerate(plans):
            first = sum(remote["outgoing"][:rank])
            count = plan["incoming"][peer]
            for offset, index in enumerate(remote["supply"][first : first + count]):
                source = rows[peer][index]
                buffer[start + offset] = h1[peer][source]
                links.append((rank, rows[rank][start + offset], peer, source))
            start += count
        native.continue_foundation_distributed_evaluation_for_testing(model, buffer)
    for rank, ghost, peer, owner in links:
        values = native.pack_foundation_h1_adj_for_testing(models[rank], ghost)
        native.add_foundation_h1_adj_for_testing(models[peer], owner, values)

    energies = np.empty(len(atoms))
    forces = np.zeros_like(atoms.positions)
    stress = np.zeros(9)
    for plan, model in zip(plans, models):
        result = native.finish_foundation_distributed_evaluation_for_testing(
            model, atoms.get_volume()
        )
        n = len(plan["counts"])
        local = plan["local"]
        energies[local[:n]] = result["node_energies"][:n]
        forces[local] += result["atom_forces"].reshape(-1, 3)[: len(local)]
        stress += result["stress"]
    for name, value in (
        ("energy", energies.sum()),
        ("energies", energies),
        ("forces", forces),
        ("stress", full_3x3_to_voigt_6_stress(stress.reshape(3, 3))),
    ):
        np.testing.assert_allclose(
            value,
            reference.get_property(name, atoms),
            rtol=3e-5,
            atol=1e-7,
            err_msg=name,
        )


def test_neighbor_backend_selection(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SYMMETRIX_NEIGHBOR_BACKEND", "kokkos")
    with (
        DistributedSymmetrix(__file__, devices=[0]) as calc,
        pytest.raises(ValueError, match="full periodicity"),
    ):
        calc._prepare(Atoms("H", cell=[5] * 3, pbc=[True, True, False]))
    with pytest.raises(ValueError, match="neighbor_backend"):
        DistributedSymmetrix(__file__, devices=[0], neighbor_backend="invalid")


def test_cpu_plan_directed_rows_and_peer_order():
    """Interleaved owners, one empty rank and two images of the same ghost."""
    from symmetrix import load_backend

    native = load_backend()
    owners = np.array([1, 0, 2, 1, 0], dtype=np.int32)
    offsets = np.array([0, 0, 4, 5, 6, 6], dtype=np.int32)
    sources = np.array([3, 2, 3, 0, 3, 1], dtype=np.int32)
    shifts = np.arange(18, dtype=np.int32).reshape(-1, 3)
    plan = native._CpuDomainPlan(4, owners, offsets, sources)
    expected = [
        ([1, 4, 0, 3, 2], [0, 2, 1, 0], [0, 1, 0, 0], [0], [3, 4, 3, 2]),
        ([0, 3, 1], [1, 0, 0, 0], [2, 0, 1, 0], [0, 1, 1], [2]),
        ([2, 3], [0, 1, 0, 0], [1, 0, 0, 0], [0], [1]),
        ([], [0] * 4, [0] * 4, [], []),
    ]
    for rank, (local, incoming, outgoing, supply, indices) in enumerate(expected):
        owned, edges, part = plan.metadata(rank)
        assert owned == np.count_nonzero(owners == rank)
        assert edges == len(indices)
        np.testing.assert_array_equal(part["local"], local)
        np.testing.assert_array_equal(part["incoming"], incoming)
        np.testing.assert_array_equal(part["outgoing"], outgoing)
        np.testing.assert_array_equal(part["supply"], supply)
        receivers = np.empty(edges, dtype=np.int32)
        src = np.empty_like(receivers)
        images = np.empty((edges, 3), dtype=np.int32)
        plan.write_edges(rank, sources, shifts, receivers, src, images)
        np.testing.assert_array_equal(src, indices)
        np.testing.assert_array_equal(
            receivers, np.repeat(np.arange(owned), np.diff(offsets)[owners == rank])
        )
        np.testing.assert_array_equal(
            images, shifts[np.repeat(owners, np.diff(offsets)) == rank]
        )


def test_cpu_plan_rejects_invalid_indices_and_buffers():
    from symmetrix import load_backend

    native = load_backend()
    owners = np.array([0, 1], dtype=np.int32)
    offsets = np.array([0, 1, 1], dtype=np.int32)
    sources = np.array([1], dtype=np.int32)
    with pytest.raises(ValueError, match="offsets"):
        native._CpuDomainPlan(2, owners, offsets[::-1].copy(), sources)
    with pytest.raises(ValueError, match="owner"):
        native._CpuDomainPlan(1, owners, offsets, sources)
    with pytest.raises(ValueError, match="neighbor index"):
        native._CpuDomainPlan(2, owners, offsets, -sources)
    plan = native._CpuDomainPlan(2, owners, offsets, sources)
    shifts = np.zeros((1, 3), dtype=np.int32)
    out = np.full(1, -7, dtype=np.int32)
    with pytest.raises(ValueError, match="buffers"):
        plan.write_edges(0, sources, shifts, out, out.copy(), shifts[:0])
    assert out[0] == -7
    with pytest.raises(TypeError):
        plan.write_edges(
            0, sources, shifts, out.astype(np.int64), out.copy(), shifts.copy()
        )
    with pytest.raises(ValueError, match="Source missing"):
        plan.write_edges(0, -sources, shifts, out, out.copy(), shifts.copy())


def test_device_decomposition_requires_periodic_kokkos(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="decomposition"):
        DistributedSymmetrix(__file__, devices=[0], decomposition="invalid")
    with pytest.raises(ValueError, match="requires Kokkos"):
        DistributedSymmetrix(
            __file__, devices=[0], decomposition="device", neighbor_backend="host"
        )
    with DistributedSymmetrix(
        __file__, devices=[0], decomposition="device", neighbor_backend="automatic"
    ) as calc:
        with pytest.raises(ValueError, match="full periodicity"):
            calc._prepare(Atoms("H", cell=[4] * 3, pbc=[True, True, False]))
