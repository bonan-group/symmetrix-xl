"""Single-node ASE calculator for staged two-interaction MACE on HIP."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
import traceback
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from operator import index
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list
from ase.stress import full_3x3_to_voigt_6_stress


def _model_types(numbers, species):
    species = np.asarray(species, dtype=int)
    order = np.argsort(species)
    index_by_atom = np.searchsorted(species, numbers, sorter=order)
    types = order[index_by_atom.clip(max=len(order) - 1)].astype(np.int32)
    unknown = species[types] != numbers
    if unknown.any():
        raise ValueError(f"Model lacks atomic number {numbers[unknown][0]}")
    return types


def _partition_graph(native, atoms, grid, cutoff, species, use_device):
    from .neighbor_graph import validate_graph_cardinality

    # Fractional bins handle tilted cells. Nonperiodic axes use the occupied span.
    scaled = atoms.get_scaled_positions(wrap=True)
    for axis in np.flatnonzero(~atoms.pbc):
        x = scaled[:, axis]
        x -= x.min()
        x /= x.max() or 1.0
    bins = np.clip(np.floor(scaled * grid).astype(int), 0, np.array(grid) - 1)
    owner = np.ravel_multi_index(bins.T, grid).astype(np.int32)
    size = math.prod(grid)
    types = _model_types(atoms.numbers, species)

    if use_device:
        cell = atoms.cell.array
        graph = native._kokkos_periodic_neighbor_graph(
            atoms.positions, cell, np.linalg.inv(cell), cutoff, topology_only=True
        )
        offsets, counts = graph["receiver_offsets"], graph["num_neigh"]
        sources, shifts = graph["sources"], graph["shifts"]
    else:
        i, j, images = neighbor_list("ijS", atoms, cutoff)
        validate_graph_cardinality(len(atoms), len(j))
        counts = np.bincount(i, minlength=len(atoms)).astype(np.int32)
        offsets = np.empty(len(atoms) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        sources = np.ascontiguousarray(j, dtype=np.int32)
        shifts = np.ascontiguousarray(images, dtype=np.int32)

    plan = native._CpuDomainPlan(size, owner, offsets, sources)
    parts = []
    for rank in range(size):
        owned, edges, part = plan.metadata(rank)
        local = part["local"]
        part["types"] = types[local]
        part["counts"] = counts[local[:owned]]
        parts.append((part, edges))
    return plan, parts, sources, shifts


def _map(buffer, layout):
    return {
        key: np.ndarray(shape, dtype, buffer, offset)
        for key, (shape, dtype, offset) in layout.items()
    }


def _layout(part, edges):
    # Size the shared buffers without allocating temporary edge arrays.
    n = len(part["local"])
    fields = {key: (a.shape, a.dtype) for key, a in part.items()}
    fields.update(
        receivers=((edges,), np.int32),
        sources=((edges,), np.int32),
        shifts=((edges, 3), np.int32),
        positions=((n, 3), np.float64),
        forces=((n, 3), np.float64),
        energies=((len(part["counts"]),), np.float64),
    )
    return _buffer_layout(fields)


def _buffer_layout(fields):
    layout = {}
    offset = 0
    for key, (shape, dtype) in fields.items():
        layout[key] = (shape, np.dtype(dtype), offset)
        offset += (math.prod(shape) * np.dtype(dtype).itemsize + 7) & ~7
    # Empty domains still need a valid mapping for the worker protocol.
    return layout, max(8, offset)


def _allocate(layout, size):
    memory = SharedMemory(create=True, size=size)
    try:
        # Linux shm_open only truncates. Reserve the pages now so a full
        # tmpfs raises ENOSPC instead of killing the ASE process with SIGBUS.
        with open(Path("/dev/shm") / memory.name, "r+b") as backing:
            os.posix_fallocate(backing.fileno(), 0, size)
        views = _map(memory.buf, layout)
        return memory, views, (memory.name, layout)
    except BaseException:
        memory.unlink()
        memory.close()
        raise


def _write_partition(plan, rank, part, sources, shifts, views):
    for key, array in part.items():
        views[key][:] = array
    plan.write_edges(
        rank, sources, shifts, views["receivers"], views["sources"], views["shifts"]
    )


def _build_partitions(pipe, native, species, payload):
    positions, numbers, cell, pbc, grid, cutoff, use_device = payload
    atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc)
    plan, parts, sources, shifts = _partition_graph(
        native, atoms, grid, cutoff, species, use_device
    )
    # The driver owns and unlinks all allocations even on a worker failure.
    pipe.send((True, [_layout(part, edges) for part, edges in parts]))
    for rank, ((name, layout), (part, _)) in enumerate(
        zip(pipe.recv(), parts, strict=True)
    ):
        memory = SharedMemory(name=name)
        try:
            _write_partition(
                plan, rank, part, sources, shifts, _map(memory.buf, layout)
            )
        finally:
            memory.close()


def _prepare(model, halo, data, cell):
    n = len(data["counts"])
    if not n:
        return
    types = data["types"]
    sources = data["sources"]
    model._prepare_factorized_graph(
        len(types),
        types[:n],
        data["counts"],
        sources,
        types[sources],
        num_receivers=n,
        receiver_feature_indices=np.arange(n, dtype=np.int32),
        feature_types=types,
    )
    halo.prepare(
        model,
        n,
        data["supply"],
        data["outgoing"],
        data["incoming"],
        data["receivers"],
        data["shifts"] @ cell,
    )


def _evaluate(model, halo, data, volume):
    n = len(data["energies"])
    if not n:
        return np.zeros((3, 3))
    positions = data["positions"]
    result = halo.evaluate(model, positions, volume)
    data["energies"][:] = result["node_energies"][:n]
    data["forces"][:] = result["atom_forces"][: 3 * len(positions)].reshape(-1, 3)
    return result["stress"].reshape(3, 3) if volume else None


def _worker(pipe, rank, devices, model_file, overlap):
    memory = None
    try:
        os.environ["HIP_VISIBLE_DEVICES"] = devices[rank]
        from . import load_backend, selected_backend

        if selected_backend() is not None:
            raise RuntimeError("Move native Symmetrix imports inside the main guard")
        native = load_backend()
        if selected_backend()["backend"] != "hip":
            raise RuntimeError("DistributedSymmetrix requires a HIP backend")
        from .calculator import Symmetrix

        calculator = Symmetrix(
            model_file,
            dtype="float32",
            execution_pipeline="staged",
            execution_staged={
                "state_policy": "full-retention-v1",
                "tile_mode": "untiled",
            },
        )
        model = calculator.evaluator
        if (
            calculator.model_type != "MACE"
            or model.single_layer_readout
            or model.has_field_coupling
            or calculator._mh0_staged_pipeline is None
        ):
            raise ValueError(
                "Expected a staged two-interaction MACE model without fields"
            )
        metadata = (tuple(model.atomic_numbers), float(model.r_cut))
        key = native._local_rccl_id() if rank == 0 else None
        pipe.send((True, (native._local_hip_bus_id(), metadata, key)))
        key = pipe.recv()
        halo = native._LocalFoundationHalo(key, rank, len(devices), overlap)
        pipe.send((True, None))
        while True:
            command, payload = pipe.recv()
            if command == "stop":
                break
            if command == "release":
                data = None
                memory.close()
                memory = None
                pipe.send((True, None))
            elif command == "domain":
                (name, layout), cell, inverse, cutoff, grid = payload
                shared = SharedMemory(name=name)
                try:
                    inputs = _map(shared.buf, layout)
                    domain = halo.prepare_domain(
                        model,
                        inputs["positions"],
                        inputs["types"],
                        cell,
                        inverse,
                        cutoff,
                        grid,
                    )
                    del inputs
                finally:
                    shared.close()
                pipe.send((True, domain))
            elif command == "attach":
                name, layout = payload
                memory = SharedMemory(name=name)
                data = _map(memory.buf, layout)
                pipe.send((True, None))
            elif command == "build":
                _build_partitions(pipe, native, metadata[0], payload)
                pipe.send((True, None))
            elif command == "prepare":
                (name, layout), cell = payload
                memory = SharedMemory(name=name)
                data = _map(memory.buf, layout)
                _prepare(model, halo, data, cell)
                pipe.send((True, None))
            elif command == "evaluate":
                pipe.send((True, _evaluate(model, halo, data, payload)))
            else:
                raise RuntimeError(f"Unknown worker command {command}")
    except EOFError:
        return
    except BaseException:  # noqa: BLE001 - relay worker failures to the driver
        pipe.send((False, traceback.format_exc()))
    finally:
        if memory is not None:
            memory.close()
        pipe.close()


class DistributedSymmetrix(Calculator):
    """Evaluate one ASE structure on local HIP devices with direct RCCL halos.

    Use as a context manager inside a guarded main function. Device indices
    refer to the inherited HIP visibility list. With device decomposition each worker builds
    its own periodic domain. The ASE driver never needs to load a native backend.
    """

    implemented_properties = ("energy", "free_energy", "energies", "forces", "stress")

    def __init__(
        self,
        model_file,
        *,
        devices,
        domain_grid=None,
        neighbor_skin=0.5,
        neighbor_backend=None,
        decomposition="cpu",
        overlap=True,
        timeout=300.0,
    ):
        super().__init__()
        ids = tuple(index(device) for device in devices)
        if not ids or len(set(ids)) != len(ids) or min(ids) < 0:
            raise ValueError("Expected distinct nonnegative device indices")
        visible = os.environ.get(
            "HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        if visible is not None:
            allowed = [entry.strip() for entry in visible.split(",") if entry.strip()]
            if max(ids) >= len(allowed) or "-1" in allowed:
                raise ValueError("Requested DCU outside the visible allocation")
            self._devices = tuple(allowed[i] for i in ids)
        else:
            self._devices = tuple(map(str, ids))
        if domain_grid is None:
            domain_grid = (2, 2, 1) if len(ids) == 4 else (len(ids), 1, 1)
        self.grid = tuple(map(index, domain_grid))
        if (
            len(self.grid) != 3
            or min(self.grid) < 1
            or math.prod(self.grid) != len(ids)
        ):
            raise ValueError(
                "domain_grid must have three positive factors of the device count"
            )
        from .neighbor_graph import NEIGHBOR_BACKENDS, neighbor_backend_request

        if neighbor_backend is None:
            neighbor_backend = neighbor_backend_request()
        if neighbor_backend not in NEIGHBOR_BACKENDS:
            raise ValueError("neighbor_backend must be automatic, host or kokkos")
        if decomposition not in ("cpu", "device"):
            raise ValueError("decomposition must be cpu or device")
        if decomposition == "device" and neighbor_backend == "host":
            raise ValueError("Device decomposition requires Kokkos neighbors")
        self.decomposition = decomposition
        self.domain_edges = ()
        self._neighbor_backend = neighbor_backend
        self.neighbor_graph_backend = None
        self.skin = float(neighbor_skin)
        self.timeout = float(timeout)
        if not math.isfinite(self.skin) or self.skin < 0:
            raise ValueError("neighbor_skin must be finite and nonnegative")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self._model = str(Path(model_file).resolve(strict=True))
        self._overlap = bool(overlap)
        self._workers = []
        self._buffers = []
        self._reference = None
        self._closed = False
        self.rebuilds = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _receive(self, *, leader_only=False):
        deadline = time.monotonic() + self.timeout
        workers = self._workers[:1] if leader_only else self._workers
        pending = {pipe: rank for rank, (_, pipe) in enumerate(workers)}
        responses = [None] * len(pending)
        while pending:
            ready = wait(list(pending), timeout=max(0, deadline - time.monotonic()))
            if not ready:
                raise TimeoutError(
                    f"Timed out waiting for ranks {list(pending.values())}"
                )
            for pipe in ready:
                rank = pending.pop(pipe)
                try:
                    ok, payload = pipe.recv()
                except EOFError as error:
                    raise RuntimeError(
                        f"DCU worker {rank} exited unexpectedly"
                    ) from error
                if not ok:
                    raise RuntimeError(f"DCU worker {rank} failed\n{payload}")
                responses[rank] = payload
        return responses

    def _start(self):
        context = mp.get_context("spawn")
        for rank in range(len(self._devices)):
            parent, child = context.Pipe()
            process = context.Process(
                target=_worker,
                daemon=True,
                args=(child, rank, self._devices, self._model, self._overlap),
            )
            try:
                process.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self._workers.append((process, parent))
        reports = self._receive()
        if len({bus for bus, _, _ in reports}) != len(reports):
            raise RuntimeError("Several workers selected the same HIP device")
        if any(report[1] != reports[0][1] for report in reports):
            raise RuntimeError("Workers disagree on model species or cutoff")
        self._species, self.cutoff = reports[0][1]
        for _, pipe in self._workers:
            pipe.send(reports[0][2])
        self._receive()

    def _release_buffers(self):
        while self._buffers:
            memory, _, _layout = self._buffers.pop()
            memory.unlink()
            memory.close()

    def close(self, *, abort=False):
        """Release the worker pool. A closed calculator cannot be restarted."""
        self._closed = True
        for process, pipe in self._workers:
            if abort:
                process.kill()
            else:
                try:
                    pipe.send(("stop", None))
                except OSError:
                    pass
            pipe.close()
        for process, _ in self._workers:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        self._workers.clear()
        self._release_buffers()
        self.reset()

    def _rebuild_needed(self, atoms):
        ref = self._reference
        if (
            ref is None
            or not self.skin
            or not np.array_equal(ref.numbers, atoms.numbers)
            or not np.array_equal(ref.cell, atoms.cell)
            or not np.array_equal(ref.pbc, atoms.pbc)
        ):
            return True
        # Use raw displacement. A wrap invalidates the stored image offsets.
        return (
            np.linalg.norm(atoms.positions - ref.positions, axis=1).max()
            >= self.skin / 2
        )

    def _prepare(self, atoms):
        use_device = self._neighbor_backend != "host" and atoms.pbc.all()
        if not use_device and (
            self._neighbor_backend == "kokkos" or self.decomposition == "device"
        ):
            raise ValueError("Kokkos neighbor construction requires full periodicity")
        cutoff = self.cutoff + self.skin
        if self._buffers:
            for _, pipe in self._workers:
                pipe.send(("release", None))
            self._receive()
            self._release_buffers()
        if self.decomposition == "device":
            self._prepare_domains(atoms, cutoff)
        else:
            self._prepare_cpu(atoms, cutoff, use_device)
            self.domain_edges = tuple(
                len(data["sources"]) for _, data, _ in self._buffers
            )
        self.neighbor_graph_backend = "kokkos" if use_device else "host"
        self._reference = atoms.copy()
        self.rebuilds += 1

    def _prepare_domains(self, atoms, cutoff):
        # Only O(N) ASE inputs and outputs cross the process boundary.
        n = len(atoms)
        cell = atoms.cell.array
        inverse = np.linalg.inv(cell)
        types = _model_types(atoms.numbers, self._species)
        layout = _buffer_layout(
            dict(positions=((n, 3), np.float64), types=((n,), np.int32))
        )
        memory, inputs, descriptor = _allocate(*layout)
        try:
            inputs["positions"][:] = atoms.positions
            inputs["types"][:] = types
            for _, pipe in self._workers:
                pipe.send(("domain", (descriptor, cell, inverse, cutoff, self.grid)))
            domains = self._receive()
        finally:
            memory.unlink()
            memory.close()
        self.domain_edges = tuple(edges for _, edges, _ in domains)
        for (_, pipe), (owned, _, local) in zip(self._workers, domains, strict=True):
            shape = (len(local), 3), np.float64
            layout = _buffer_layout(
                dict(
                    local=(local.shape, local.dtype),
                    positions=shape,
                    forces=shape,
                    energies=((owned,), np.float64),
                )
            )
            block = _allocate(*layout)
            self._buffers.append(block)
            block[1]["local"][:] = local
            pipe.send(("attach", block[2]))
        self._receive()

    def _prepare_cpu(self, atoms, cutoff, use_device):
        leader = self._workers[0][1]
        payload = (
            atoms.positions,
            atoms.numbers,
            atoms.cell.array,
            atoms.pbc,
            self.grid,
            cutoff,
            bool(use_device),
        )
        leader.send(("build", payload))
        (layouts,) = self._receive(leader_only=True)
        for layout, size in layouts:
            self._buffers.append(_allocate(layout, size))
        leader.send([block[2] for block in self._buffers])
        self._receive(leader_only=True)
        for (_, pipe), block in zip(self._workers, self._buffers, strict=True):
            pipe.send(("prepare", (block[2], atoms.cell.array)))
        self._receive()

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if self._closed:
            raise RuntimeError("DistributedSymmetrix is closed")
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        self.results = {}
        if not len(atoms):
            raise ValueError("An empty structure cannot be evaluated")
        cell = atoms.cell.array
        volume = abs(float(np.linalg.det(cell)))
        if not np.isfinite(volume) or not np.isfinite(atoms.positions).all():
            raise ValueError("Nonfinite cell or coordinates")
        if not volume and "stress" in properties:
            raise ValueError("Distributed stress requires a cell with nonzero volume")
        try:
            if not self._workers:
                self._start()
            if self._rebuild_needed(atoms):
                self._prepare(atoms)
            for (_, pipe), (_, data, _) in zip(self._workers, self._buffers):
                data["positions"][:] = atoms.positions[data["local"]]
                pipe.send(("evaluate", volume))
            stresses = self._receive()
            energies = np.empty(len(atoms))
            forces = np.zeros((len(atoms), 3))
            for _, data, _ in self._buffers:
                local = data["local"]
                energies[local[: len(data["energies"])]] = data["energies"]
                # Local IDs are unique within a rank. Ghost source forces
                # add to the receiver contributions produced on other ranks.
                forces[local] += data["forces"]
            energy = float(energies.sum())
            self.results = {
                "energy": energy,
                "free_energy": energy,
                "energies": energies,
                "forces": forces,
            }
            if volume:
                self.results["stress"] = full_3x3_to_voigt_6_stress(
                    np.sum(stresses, axis=0)
                )
        except BaseException:
            self.close(abort=True)
            raise
